"""prep_data.py — 数据预处理：R波对齐切段 → 缓存 npz（可复现）

产出（训练/验证按被试 80/20 划分，seed=42）：
  data/d6_d12.npz      六导(d6 肢体6导)→12导  + 单导(I)→12导；5拍/段，重采样 5000 点
  data/tzc_d12.npz     体脂秤6导→12导（34被试子集，500Hz→统一5000点）

关键设计：
  - d6/d12/体脂秤 为同一被试的“两次独立采集”，固定窗逐点不对齐 → 各自检测 R 波，
    按“每段 k 个心拍”切窗并重采样到统一长度，让模型学“这一拍稀疏导联 → 这一拍12导”。
  - 排除异常被试 HNU11067（官方异常数据说明标记“作废”）。
  - 所有信号统一 µV；体脂秤 ×1000 (mV→µV)、XML ×0.1575 (整数码→µV)。
"""
import os
import glob
import re
import csv
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, resample

# ---------------- 常量 ----------------
XML_NS = "{urn:hl7-org:v3}"
PH_PLACEHOLDER = 399.856934            # 体脂秤占位值
LEAD_ORDER_12 = ["MDC_ECG_LEAD_I", "MDC_ECG_LEAD_II", "MDC_ECG_LEAD_III",
                 "MDC_ECG_LEAD_AVR", "MDC_ECG_LEAD_AVL", "MDC_ECG_LEAD_AVF",
                 "MDC_ECG_LEAD_V1", "MDC_ECG_LEAD_V2", "MDC_ECG_LEAD_V3",
                 "MDC_ECG_LEAD_V4", "MDC_ECG_LEAD_V5", "MDC_ECG_LEAD_V6"]
LEAD_ORDER_6 = ["MDC_ECG_LEAD_I", "MDC_ECG_LEAD_II", "MDC_ECG_LEAD_III",
                "MDC_ECG_LEAD_AVR", "MDC_ECG_LEAD_AVL", "MDC_ECG_LEAD_AVF"]
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
EXCLUDE = {"HNU11067"}                 # 官方异常数据说明标记“作废”


# =======================================================================
# 读取
# =======================================================================
def parse_ecg_xml(path):
    """XML → (导联dict: {name: 整数码数组}, scale, fs)"""
    import xml.etree.ElementTree as ET
    tree = ET.parse(path)
    root = tree.getroot()
    leads = {}
    for seq in root.iter(XML_NS + "sequence"):
        code_el = seq.find(XML_NS + "code")
        digits_el = seq.find(".//" + XML_NS + "digits")
        if code_el is None or digits_el is None or not digits_el.text:
            continue
        name = code_el.get("code")
        if not name.startswith("MDC_ECG_LEAD_"):
            continue
        values = np.array([int(x) for x in digits_el.text.split()], dtype=float)
        if name not in leads or len(values) > len(leads[name]):
            leads[name] = values
    scale = 0.1575
    for slist in root.iter(XML_NS + "scale"):
        v = slist.get("value")
        if v:
            scale = float(v)
            break
    fs = 1000.0
    for glist in root.iter(XML_NS + "GLIST_TS"):
        inc = glist.get("increment")
        if inc:
            fs = 1.0 / float(inc)
            break
    return leads, scale, fs


def load_bodyscale_csv(path):
    """体脂秤 CSV → (N,6) µV 数组。有效通道 1,2,9,10,11,12；占位值→NaN；mV→µV"""
    fs = 500.0
    rows, header = [], None
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if header is None and first == "Index":
                header = row
                continue
            if header is not None:
                rows.append([float(x) for x in row])
            else:
                if "采样率" in first:
                    try:
                        fs = float(first.split(":")[-1].strip())
                    except ValueError:
                        pass
    if header is None:
        raise ValueError(f"CSV 找不到表头(Index): {path}")
    arr = np.array(rows)
    col_index = [header.index(c) for c in ["1", "2", "9", "10", "11", "12"]]
    data6 = arr[:, col_index].astype(float)
    data6 = np.where(np.abs(data6 - PH_PLACEHOLDER) < 1e-2, np.nan, data6)
    data6 = data6 * 1000.0                      # mV -> µV
    return data6, fs


# =======================================================================
# R 波检测
# =======================================================================
def _bandpass(x, fs, lo=0.5, hi=40.0):
    b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def _detect_r_waves(sig, fs, min_rr=0.40):
    """自适应阈值 R 波检测（带通 + find_peaks）。sig: 1-D 数组(µV)。"""
    f = _bandpass(np.nan_to_num(sig), fs)
    thr = np.percentile(np.abs(f), 95) * 0.5
    peaks, _ = find_peaks(f, height=thr, distance=int(min_rr * fs), prominence=thr * 0.5)
    return peaks


# =======================================================================
# 切段
# =======================================================================
def _write_leads_matrix(leads, lead_order, N):
    """导联dict → (n_leads, N) µV 矩阵；缺失导联填 NaN。"""
    out = np.full((len(lead_order), N), np.nan, dtype=np.float64)
    scale = 0.1575
    for i, ln in enumerate(lead_order):
        v = leads.get(ln)
        if v is not None:
            m = min(len(v), N)
            out[i, :m] = v[:m] * scale
    return out


def _xml_id(path):
    m = re.search(r"(HNU\d+)", os.path.basename(path))
    return m.group(1) if m else None


def _segments_from_r(r_in, r_out, beats_per_seg, pad_before, pad_after, L, min_len):
    """按心拍索引配对切窗，返回 [(s_in,e_in,s_out,e_out)]"""
    n = min(len(r_in), len(r_out)) - beats_per_seg
    segs = []
    for i in range(0, n, beats_per_seg):
        s_in = max(r_in[i] - pad_before, 0)
        e_in = min(r_in[i + beats_per_seg] + pad_after, L)
        s_out = max(r_out[i] - pad_before, 0)
        e_out = min(r_out[i + beats_per_seg] + pad_after, L)
        if e_in - s_in < min_len or e_out - s_out < min_len:
            continue
        segs.append((s_in, e_in, s_out, e_out))
    return segs


def build_d6_d12(d12_dirs, d6_dirs, beats_per_seg=5, out_len=5000,
                 pad_before=150, pad_after=200, min_len=2000):
    """d6(输入) + d12(标签) → (X6, X1, Y, sids)。全部 µV, 1000Hz 重采样到 out_len。
    d12_dirs, d6_dirs: 目录列表（支持batch1+batch2合并）。"""
    d12_files = {}
    for d in d12_dirs:
        d12_files.update({_xml_id(f): f for f in glob.glob(os.path.join(d, "*.xml"))})
    d6_files = {}
    for d in d6_dirs:
        d6_files.update({_xml_id(f): f for f in glob.glob(os.path.join(d, "*.xml"))})
    common = sorted(set(d12_files) & set(d6_files) - EXCLUDE)

    X6, X1, Y, SID = [], [], [], []
    for sid in common:
        leads6, _, _ = parse_ecg_xml(d6_files[sid])
        leads12, _, _ = parse_ecg_xml(d12_files[sid])
        m6 = _write_leads_matrix(leads6, LEAD_ORDER_6, 120000)
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)
        L = min(m6.shape[1], m12.shape[1])
        if L < min_len:
            continue
        r6 = _detect_r_waves(m6[0, :L], 1000.0)
        r12 = _detect_r_waves(m12[0, :L], 1000.0)
        for s6, e6, s12, e12 in _segments_from_r(r6, r12, beats_per_seg, pad_before, pad_after, L, min_len):
            X6.append(resample(m6[:, s6:e6], out_len, axis=1))
            X1.append(resample(m6[:1, s6:e6], out_len, axis=1))
            Y.append(resample(m12[:, s12:e12], out_len, axis=1))
            SID.append(sid)

    X6 = np.stack(X6).astype(np.float32)
    X1 = np.stack(X1).astype(np.float32)
    Y = np.stack(Y).astype(np.float32)
    return {"six2twelve": {"X": X6, "Y": Y}, "single2twelve": {"X": X1, "Y": Y},
            "sids": np.array(SID), "subjects": common}


def build_tzc_d12(d12_dirs, tzc_dirs, beats_per_seg=5, out_len=5000,
                  pad_before=100, pad_after=200, min_len=1500):
    """体脂秤6导(500Hz) + d12(1000Hz) → (X6, Y, sids)。均重采样到 out_len。
    d12_dirs, tzc_dirs: 目录列表（支持batch1+batch2合并，去重）。"""
    d12_files = {}
    for d in d12_dirs:
        d12_files.update({_xml_id(f): f for f in glob.glob(os.path.join(d, "*.xml"))})
    tzc_files = []
    seen_names = set()
    for d in tzc_dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.csv"))):
            name = os.path.basename(f)
            if name not in seen_names:
                seen_names.add(name)
                tzc_files.append(f)

    X6, Y, SID = [], [], []
    for tf in tzc_files:
        with open(tf, "r", encoding="utf-8-sig") as f:
            first = f.readline().strip()
        sid = first.split(":")[-1].strip() if first.startswith("被试ID") else None
        if sid is None or sid in EXCLUDE or sid not in d12_files:
            continue
        d6, fs_t = load_bodyscale_csv(tf)          # (N,6) µV, 500Hz
        leads12, _, _ = parse_ecg_xml(d12_files[sid])
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)
        L6, L12 = d6.shape[0], m12.shape[1]
        if L6 < min_len or L12 < min_len:
            continue
        # 体脂秤通道顺序 1,2,9,10,11,12 = I,II,III,aVR,aVL,aVF
        m6t = d6.T                                  # (6, N)
        # 逐导联处理 NaN（占位点）→ 线性插值
        for row in range(6):
            seg = m6t[row]
            nans = np.isnan(seg)
            if nans.all():
                m6t[row] = 0.0
            elif nans.any():
                idx = np.arange(len(seg))
                m6t[row] = np.interp(idx, idx[~nans], seg[~nans])
        r_t = _detect_r_waves(m6t[0], fs_t)        # I 导联, 500Hz
        r_d = _detect_r_waves(m12[0, :L12], 1000.0)   # 1000Hz
        for s_in, e_in, s_out, e_out in _segments_from_r(r_t, r_d, beats_per_seg,
                                                         pad_before, pad_after, L6, min_len):
            X6.append(resample(m6t[:, s_in:e_in], out_len, axis=1))
            Y.append(resample(m12[:, s_out:e_out], out_len, axis=1))
            SID.append(sid)

    if not X6:
        raise RuntimeError("体脂秤未配到任何段")
    X6 = np.stack(X6).astype(np.float32)
    Y = np.stack(Y).astype(np.float32)
    return {"six2twelve": {"X": X6, "Y": Y}, "sids": np.array(SID),
            "subjects": sorted(set(SID))}


def split_subjects(sids, val_frac=0.2, seed=42):
    """按被试划分训练/验证（同一被试的段不跨集）。返回 (train_mask, val_mask)。"""
    rng = np.random.RandomState(seed)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])
    return ~val_mask, val_mask


def main():
    RAW = os.path.join(os.path.dirname(__file__), "data", "raw")
    d12_dirs = [os.path.join(RAW, "d12", "batch1"), os.path.join(RAW, "d12", "batch2")]
    d6_dirs = [os.path.join(RAW, "d6", "batch1"), os.path.join(RAW, "d6", "batch2")]
    tzc_dirs = [os.path.join(RAW, "tzc", "batch1"), os.path.join(RAW, "tzc", "batch2")]
    outdir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(outdir, exist_ok=True)

    # 过滤不存在的目录
    d12_dirs = [d for d in d12_dirs if os.path.isdir(d)]
    d6_dirs = [d for d in d6_dirs if os.path.isdir(d)]
    tzc_dirs = [d for d in tzc_dirs if os.path.isdir(d)]
    print(f"d12目录: {d12_dirs}")
    print(f"d6目录: {d6_dirs}")
    print(f"tzc目录: {tzc_dirs}")

    print("\n=== d6 → d12 ===")
    ds = build_d6_d12(d12_dirs, d6_dirs)
    for task in ["six2twelve", "single2twelve"]:
        X, Y = ds[task]["X"], ds[task]["Y"]
        print(f"  {task}: X{X.shape} Y{Y.shape} 段数={len(X)} 被试={len(ds['subjects'])}")
    tr, va = split_subjects(ds["sids"])
    print(f"  训练段 {tr.sum()} / 验证段 {va.sum()} ({np.unique(ds['sids'][va]).size} 个验证被试)")
    np.savez_compressed(os.path.join(outdir, "d6_d12.npz"),
                        X6=ds["six2twelve"]["X"], X1=ds["single2twelve"]["X"],
                        Y=ds["six2twelve"]["Y"], sids=ds["sids"])

    print("\n=== 体脂秤 → d12 ===")
    tz = build_tzc_d12(d12_dirs, tzc_dirs)
    X, Y = tz["six2twelve"]["X"], tz["six2twelve"]["Y"]
    print(f"  X{X.shape} Y{Y.shape} 段数={len(X)} 被试={len(tz['subjects'])}")
    tr2, va2 = split_subjects(tz["sids"])
    print(f"  训练段 {tr2.sum()} / 验证段 {va2.sum()} ({np.unique(tz['sids'][va2]).size} 个验证被试)")
    np.savez_compressed(os.path.join(outdir, "tzc_d12.npz"),
                        X6=tz["six2twelve"]["X"], Y=tz["six2twelve"]["Y"],
                        sids=tz["sids"])

    print("\n完成。缓存于", outdir)


if __name__ == "__main__":
    main()
