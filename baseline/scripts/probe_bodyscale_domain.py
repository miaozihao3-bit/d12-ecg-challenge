"""probe_bodyscale_domain.py —— 体脂秤域对比探针（brainstorming 阶段③数据点）

问题：阶段③要不要把六导输入从 d6 换成体脂秤？
方法：同一模型（transformer_six2twelve，d6 训练）对体脂秤 34 被试，
     A=d6 输入形态 vs B=体脂秤输入形态（500Hz→1000Hz、去直流、µV），
     各自 R 波对齐切段喂模型，输出与 d12 标签算 CC，对比 A/B 掉分情况。

通道顺序：体脂秤 [1,2,9,10,11,12] = I,II,III,aVR,aVL,aVF = 模型输入顺序（已 Einthoven 验证）。
"""
import os, sys, csv, glob
import numpy as np
import torch
from scipy.signal import find_peaks, butter, filtfilt, resample

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import parse_ecg_xml, build_dataset_aligned, _detect_r_waves
from models import MiniTransformer

DATA = os.path.join("..", "..", "数据集", "华为官方数据")
OUT = os.path.join("..", "results")
LEAD6 = ["MDC_ECG_LEAD_I", "MDC_ECG_LEAD_II", "MDC_ECG_LEAD_III",
         "MDC_ECG_LEAD_AVR", "MDC_ECG_LEAD_AVL", "MDC_ECG_LEAD_AVF"]
BS_CH = [1, 2, 9, 10, 11, 12]
PH = 399.856934
BEATS, OUTLEN, PADB, PADA = 5, 5000, 150, 200


def load_bodyscale(subject_id):
    """返回该被试体脂秤 6 通道 µV 数组（去占位/去直流）。找不到返回 None"""
    for f in glob.glob(os.path.join(DATA, "t体脂秤", "Export", "*.csv")):
        with open(f, encoding="utf-8-sig") as fh:
            if subject_id in fh.readline():
                rows = []
                with open(f, encoding="utf-8-sig") as fh2:
                    r = csv.reader(fh2)
                    for row in r:
                        if row and row[0].strip().isdigit():
                            rows.append([float(x) for x in row[:13]])
                arr = np.array(rows)
                ch6 = []
                for c in BS_CH:
                    col = arr[:, c].astype(float)
                    bad = np.abs(col - PH) < 1e-2
                    col[bad] = np.nan
                    col = np.where(np.isnan(col), np.nanmedian(col), col)
                    ch6.append(col * 1000.0)          # mV -> uV
                m = np.stack(ch6)                     # (6, T500)
                m = m - np.median(m, axis=1, keepdims=True)   # 去直流偏移
                return resample(m, m.shape[1] * 2, axis=1)     # 500->1000Hz
    return None


def r_align_segments(sig, fs, beats=BEATS, outlen=OUTLEN):
    """按 R 波切 5 拍段，重采样到 outlen。sig: (6, T)。返回 (N,6,outlen)"""
    r = _detect_r_waves(sig[0], fs=fs)
    segs = []
    n = len(r) - beats
    for i in range(0, n, beats):
        s = max(r[i] - PADB, 0); e = min(r[i + beats] + PADA, sig.shape[1])
        if e - s < 2000:
            continue
        segs.append(resample(sig[:, s:e], outlen, axis=1))
    return np.stack(segs) if segs else None


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MiniTransformer(6)
    ckpt = os.path.join(OUT, "transformer_six2twelve_best.pt")
    model.load_state_dict(torch.load(ckpt, weights_only=True, map_location=device))
    model.to(device).eval()
    print(f"加载模型 {os.path.basename(ckpt)}  @ {device}\n")

    # 头几个体脂秤被试
    bs_ids = []
    for f in glob.glob(os.path.join(DATA, "t体脂秤", "Export", "*.csv")):
        with open(f, encoding="utf-8-sig") as fh:
            first = fh.readline().strip()
        if first.startswith("被试ID"):
            bs_ids.append(first.split(":")[-1].strip())
    bs_ids = sorted(set(bs_ids))
    print(f"体脂秤被试 {len(bs_ids)} 个，前 {min(5, len(bs_ids))} 个做探针: {bs_ids[:5]}")

    results = []
    for sid in bs_ids[:5]:
        # A 组：d6 输入
        f6 = [f for f in glob.glob(os.path.join(DATA, "d6", "*.xml")) if sid in f]
        f12 = [f for f in glob.glob(os.path.join(DATA, "d12", "*.xml")) if sid in f]
        if not f6 or not f12:
            continue
        l6, s6, _ = parse_ecg_xml(f6[0])
        l12, s12, _ = parse_ecg_xml(f12[0])
        m6 = np.stack([l6[ln] * s6 for ln in LEAD6])
        m12 = np.stack([l12[ln] * s12 for ln in LEAD6[:6] + ["MDC_ECG_LEAD_V1", "MDC_ECG_LEAD_V2",
                        "MDC_ECG_LEAD_V3", "MDC_ECG_LEAD_V4", "MDC_ECG_LEAD_V5", "MDC_ECG_LEAD_V6"]])
        segA = r_align_segments(m6, fs=1000)
        segY = r_align_segments(m12, fs=1000)
        if segA is None or segY is None:
            continue
        # B 组：体脂秤输入
        bs = load_bodyscale(sid)
        segB = r_align_segments(bs, fs=1000) if bs is not None else None
        n = min(len(segA), len(segY) if segY is not None else 0)
        segA, segY = segA[:n], segY[:n]
        segB = segB[:n] if segB is not None else None

        def infer(segs):
            ccs = []
            with torch.no_grad():
                for i in range(0, len(segs), 8):
                    xb = torch.from_numpy(segs[i:i + 8]).float().to(device)
                    yp = model(xb).cpu().numpy()
                    for j in range(len(yp)):
                        a = yp[j]; b = segY[i + j]
                        per = []
                        for k in range(12):
                            aa = a[k] - a[k].mean(); bb = b[k] - b[k].mean()
                            den = np.sqrt((aa**2).sum()) * np.sqrt((bb**2).sum())
                            per.append(float((aa * bb).sum() / (den + 1e-8)))
                        ccs.append(np.mean(per))
            return float(np.mean(ccs))

        ccA = infer(segA)
        ccB = infer(segB) if segB is not None else None
        results.append((sid, ccA, ccB, len(segA)))
        ccB_str = f"{ccB:.4f}" if ccB is not None else "N/A"
        print(f"  {sid}: 段数={len(segA)}  A(d6输入) CC={ccA:.4f}  B(体脂秤输入) CC={ccB_str}")

    print("\n=== 探针结论 ===")
    if results:
        a = np.mean([r[1] for r in results])
        bs_vals = [r[2] for r in results if r[2] is not None]
        b = np.mean(bs_vals) if bs_vals else None
        print(f"A(d6形态) 平均 CC = {a:.4f}")
        if b:
            print(f"B(体脂秤形态) 平均 CC = {b:.4f}   (差值 {b - a:+.4f})")
            print("→ B 明显低于 A: 域鸿沟存在，评测若用体脂秤需预处理适配")
            print("→ B ≈ A: 本质同源，风险低")
        else:
            print("B 组无有效数据")


if __name__ == "__main__":
    main()