"""
load_ecg.py
===========
统一的数据加载模块：把三类数据（手表/体脂秤/心电机器）读进来，
按"被试ID"配对，输出统一格式。

目的：
  赛题1训练要"同一被试的三类数据拼一起"：
    手表 I 导联（单导）   -> 输入（单导->12导任务）
    体脂秤 6 导联         -> 输入（六导->12导任务）
    心电机器 12 导联      -> 标签（真值）

用法：
  from load_ecg import load_subject_data
  data = load_subject_data(DATA_DIR)   # data[被试ID] = {"single":..., "six":..., "twelve":...}
"""

import os
import csv
import xml.etree.ElementTree as ET
import numpy as np

# ---------------- 常量 ----------------
XML_NAMESPACE = "{urn:hl7-org:v3}"     # 心电图 XML 的命名空间
VALID_SCALE_COLS = ["1", "2", "9", "10", "11", "12"]   # 体脂秤有效6通道
PH_PLACEHOLDER = 399.856934             # 体脂秤无效信号占位值


# =======================================================================
# 一、XML 读取（手表 / 心电机器）
# =======================================================================
def parse_ecg_xml(path):
    """
    读 ECG 的 AnnotatedECG XML，返回(leads字典, scale, fs)。

    leads: dict, 键是 'MDC_ECG_LEAD_I' 等导联名，值是 numpy数组(整数码)
    scale: 整数码 -> uV 的缩放因子 (0.1575)
    fs   : 采样率 (Hz)
    """
    tree = ET.parse(path)
    root = tree.getroot()

    leads = {}
    for seq in root.iter(XML_NAMESPACE + "sequence"):
        code_el = seq.find(XML_NAMESPACE + "code")
        digits_el = seq.find(".//" + XML_NAMESPACE + "digits")
        if code_el is None or digits_el is None or not digits_el.text:
            continue
        name = code_el.get("code")
        if not name.startswith("MDC_ECG_LEAD_"):
            continue
        values = np.array([int(x) for x in digits_el.text.split()], dtype=float)
        if name not in leads or len(values) > len(leads[name]):
            leads[name] = values

    # scale
    scale = 0.1575
    for slist in root.iter(XML_NAMESPACE + "scale"):
        v = slist.get("value")
        if v:
            scale = float(v)
            break
    # fs
    fs = 1000.0
    for glist in root.iter(XML_NAMESPACE + "GLIST_TS"):
        inc = glist.get("increment")
        if inc:
            fs = 1.0 / float(inc)
            break
    return leads, scale, fs


def load_xml_lead(path, scale_to="uV"):
    """
    读 XML，输出统一为 (N, 12) 数组（µV 或原始）。标准12导联顺序。

    返回 dict: {导联名: numpy数组(uV)}
    """
    leads, scale, fs = parse_ecg_xml(path)
    out = {}
    for name, raw in leads.items():
        if scale_to == "uV":
            out[name] = raw * scale
        else:
            out[name] = raw
    return out, fs


# =======================================================================
# 二、CSV 读取（体脂秤）
# =======================================================================
def load_bodyscale_csv(path):
    """
    读体脂秤 CSV，返回(6导联数组 shape=(N,6), 通道名列表, fs)。

    单位统一成 uV（×1000 from mV）。有效通道=1,2,9,10,11,12。
    """
    fs = 500.0
    rows = []
    header = None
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
                    fs = float(first.split(":")[-1].strip())
    if header is None:
        raise ValueError(f"CSV 找不到表头(Index): {path}")

    arr = np.array(rows)                      # (N, 13) Index + 12通道
    col_index = [header.index(c) for c in VALID_SCALE_COLS]
    data6 = arr[:, col_index].astype(float)   # (N, 6)

    # 占位值 -> NaN
    data6 = np.where(np.abs(data6 - PH_PLACEHOLDER) < 1e-2, np.nan, data6)
    # mV -> uV
    data6 = data6 * 1000.0
    return data6, VALID_SCALE_COLS, fs


# =======================================================================
# 三、被试ID 提取
# =======================================================================
def get_subject_id(single_path, six_path, twelve_path):
    """
    从三个文件分别提取被试ID。返回 (id_single, id_six, id_twelve)。
    """
    # 手表/心电机器 XML：被试ID 在 <trialSubject><id extension="..."> 里
    def xml_subject_id(path):
        if path is None:
            return None
        tree = ET.parse(path)
        root = tree.getroot()
        for ts in root.iter(XML_NAMESPACE + "trialSubject"):
            for id_el in ts.iter(XML_NAMESPACE + "id"):
                if id_el.get("extension"):
                    return id_el.get("extension")
        return None

    # 体脂秤 CSV：第一行"被试ID:xxx"
    def csv_subject_id(path):
        if path is None:
            return None
        with open(path, "r", encoding="utf-8-sig") as f:
            first = f.readline().strip()
        if first.startswith("被试ID"):
            return first.split(":")[-1].strip()
        return None

    return xml_subject_id(single_path), csv_subject_id(six_path), xml_subject_id(twelve_path)


# =======================================================================
# 四、统一入口：按被试ID配对
# =======================================================================
def load_subject_data(data_dir):
    """
    扫描数据目录，读取全部三类实例并各自标注被试ID。

    注意：样例里 体脂秤ID(HNU11069) 和 XML的ID(0083) 体系不同，
          真实训练集应提供关联。这里先全部读入并标ID，供核对/后续对接。

    返回: dict {
        "subjects": {id_s, id_x, id_t} 三个体系ID(按文件)
        "files": {single:{id: (I导,fs)}, six:{...}, twelve:{...}}
    }
    """
    single_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir)
                    if f.endswith(".xml") and "心电机器" not in f]
    twelve_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir)
                    if "心电机器" in f and f.endswith(".xml")]
    six_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".csv")]

    result = {"subjects": {}, "files": {"single": {}, "six": {}, "twelve": {}}}

    # 单导（手表XML）
    for sf in single_files:
        sid = get_subject_id(sf, None, None)[0]
        leads, fs = load_xml_lead(sf)
        result["files"]["single"][sid] = (leads, fs)
        result["subjects"].setdefault("single_lead", sid)

    # 体脂秤CSV
    for xf in six_files:
        xid = get_subject_id(None, xf, None)[1]
        six, names, fsx = load_bodyscale_csv(xf)
        result["files"]["six"][xid] = (six, fsx)
        result["subjects"].setdefault("six_lead", xid)

    # 心电机器XML
    for tf in twelve_files:
        tid = get_subject_id(None, None, tf)[2]
        ten, fst = load_xml_lead(tf)
        result["files"]["twelve"][tid] = (ten, fst)
        result["subjects"].setdefault("twelve_lead", tid)

    return result


# =======================================================================
# 五、真实训练集数据管线：批量配对 + 切片 + 产出 (X, Y)
# =======================================================================
LEAD_ORDER_12 = ["MDC_ECG_LEAD_I", "MDC_ECG_LEAD_II", "MDC_ECG_LEAD_III",
                 "MDC_ECG_LEAD_AVR", "MDC_ECG_LEAD_AVL", "MDC_ECG_LEAD_AVF",
                 "MDC_ECG_LEAD_V1", "MDC_ECG_LEAD_V2", "MDC_ECG_LEAD_V3",
                 "MDC_ECG_LEAD_V4", "MDC_ECG_LEAD_V5", "MDC_ECG_LEAD_V6"]
LEAD_ORDER_6 = ["MDC_ECG_LEAD_I", "MDC_ECG_LEAD_II", "MDC_ECG_LEAD_III",
                "MDC_ECG_LEAD_AVR", "MDC_ECG_LEAD_AVL", "MDC_ECG_LEAD_AVF"]

def _xml_id(path):
    """从 d12/d6 XML 文件名提取 HNU 编号"""
    import re
    m = re.search(r"(HNU\d+)", os.path.basename(path))
    return m.group(1) if m else None

def _write_leads_matrix(leads, lead_order, N):
    """把导联 dict 转成 (N_cut, n_leads) 前 N 点截取后的矩阵(uV)。缺失导联填NaN。"""
    # 先把导联按顺序取，取 min(各导联长度, N) 作为可截取长度
    cols = []
    for ln in lead_order:
        v = leads.get(ln)
        cols.append(v if v is not None else None)
    out = np.full((len(lead_order), N), np.nan, dtype=np.float64)
    scale = 0.1575
    for i, v in enumerate(cols):
        if v is not None:
            m = min(len(v), N)
            out[i, :m] = v[:m] * scale   # uV
    return out  # (n_leads, N)

def build_dataset(d12_dir, d6_dir, segment_len, step=None, subject_id=None):
    """
    真实训练集管线：d6(输入) + d12(标签)按 HNU 配对，切片成 (X,Y) 样本。

    d12_dir/d6_dir: d12(12导标签)、d6(肢体6导/单导输入) 的目录
    segment_len   : 每个段多少采样点(如 5000 = 5秒@1000Hz)
    step          : 切段步长, 默认=segment_len(不重叠)
    subject_id    : 若指定单个ID只处理该被试; 否则处理全部共同ID

    返回: dict {
        "six2twelve": {X: (N,6,seg), Y: (N,12,seg)},
        "single2twelve": {X: (N,1,seg), Y: (N,12,seg)},
        "subjects": [配到对 的被试ID]
    }
    """
    import glob, re
    d12_files = {_xml_id(f): f for f in glob.glob(os.path.join(d12_dir, "*.xml"))}
    d6_files = {_xml_id(f): f for f in glob.glob(os.path.join(d6_dir, "*.xml"))}
    common = sorted(set(d12_files) & set(d6_files))
    if subject_id:
        common = [s for s in common if s == subject_id]

    seg = int(segment_len)
    stp = step if step else seg

    # 存储每个任务的 X 段和 Y 段（先用list收集再concat）
    X6, Y, X1, SID = [], [], [], []
    for sid in common:
        leads6, _, _ = parse_ecg_xml(d6_files[sid])
        leads12, _, fs12 = parse_ecg_xml(d12_files[sid])

        # 6导输入矩阵(n_leads6, L6) 和 12导标签(n_leads12, L12)
        m6 = _write_leads_matrix(leads6, LEAD_ORDER_6, 120000)
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)
        L6 = m6.shape[1]; L12 = m12.shape[1]
        # 取公共长度，切段
        L = min(L6, L12)
        for start in range(0, L - seg + 1, stp):
            X6.append(m6[:, start:start+seg])      # (6, seg)
            Y.append(m12[:, start:start+seg])      # (12, seg)
            X1.append(m6[:1, start:start+seg])     # (1, seg) 仅 I 导联
            SID.append(sid)                        # (1,) 每段所属被试ID

    if not X6:
        return {"six2twelve": None, "single2twelve": None, "subjects": []}

    import numpy as np
    X6 = np.stack(X6)        # (Ns, 6, seg)
    X1 = np.stack(X1)        # (Ns, 1, seg)
    Y = np.stack(Y)          # (Ns, 12, seg)
    SID = np.array(SID)      # (Ns,)
    return {
        "six2twelve": {"X": X6, "Y": Y},
        "single2twelve": {"X": X1, "Y": Y},
        "subjects": common,
        "subject_ids": SID,
        "segment_len": seg, "step": stp,
    }


# =======================================================================
# 五b、R 波对齐数据管线（build_dataset_aligned）
# =======================================================================
# 背景：d6 与 d12 是同一被试两次独立采集（异步、心率略异），
#       固定 5000 点切段时两段心拍不齐 → 逐点 CC 天然≈0。
# 方案：各自检测 R 波，按"每段 k 个心拍"切窗，再重采样到统一 5000 点，
#       使输入输出段内心拍数量/节奏一致，模型学"这一拍 6导 → 这一拍 12导"。
def _bandpass(x, fs=1000.0, lo=0.5, hi=40.0):
    from scipy.signal import butter, filtfilt
    b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def _detect_r_waves(sig, fs=1000.0, min_rr=0.25):
    """I 导联 R 波检测：带通滤波 + 自适应阈值 find_peaks。返回峰位置数组。"""
    from scipy.signal import find_peaks
    f = _bandpass(sig, fs)
    thr = np.percentile(np.abs(f), 95) * 0.5
    peaks, _ = find_peaks(f, height=thr, distance=int(min_rr * fs), prominence=thr * 0.5)
    return peaks


def build_dataset_aligned(d12_dir, d6_dir, beats_per_seg=5, out_len=5000,
                          pad_before=150, pad_after=200, min_len=2000,
                          max_subjects=None, rng_seed=0):
    """
    R 波对齐切段：d6(输入) + d12(标签)按 HNU 配对，每段 k 个心拍重采样到 out_len。

    d12_dir/d6_dir : d12(12导标签)、d6(肢体6导/单导输入) 的目录
    beats_per_seg  : 每段包含几个心拍（5拍≈6秒，兼顾信息量与可学性）
    out_len        : 重采样后的统一长度（默认 5000 点）
    pad_before     : R 波前含 P 波的偏移(ms)
    pad_after      : 段尾含 T 波的偏移(ms)
    min_len        : 段过短(异常)则跳过
    max_subjects   : 调试用，只处理前 N 个被试

    返回同 build_dataset: {six2twelve/single2twelve: {X,Y}, subjects, subject_ids, ...}
    """
    import glob
    d12_files = {_xml_id(f): f for f in glob.glob(os.path.join(d12_dir, "*.xml"))}
    d6_files = {_xml_id(f): f for f in glob.glob(os.path.join(d6_dir, "*.xml"))}
    common = sorted(set(d12_files) & set(d6_files))
    if max_subjects:
        common = common[:max_subjects]

    X6, X1, Y, SID = [], [], [], []
    n_skip = 0
    for sid in common:
        leads6, _, _ = parse_ecg_xml(d6_files[sid])
        leads12, _, _ = parse_ecg_xml(d12_files[sid])
        m6 = _write_leads_matrix(leads6, LEAD_ORDER_6, 120000)   # (6, L)
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)  # (12, L)
        L6, L12 = m6.shape[1], m12.shape[1]
        L = min(L6, L12)
        if L < min_len:
            continue

        # 各自检测 R 波（用 I 导，µV）
        r6 = _detect_r_waves(m6[0, :L])
        r12 = _detect_r_waves(m12[0, :L])
        n = min(len(r6), len(r12)) - beats_per_seg
        if n <= 0:
            n_skip += 1
            continue

        from scipy.signal import resample
        for i in range(0, n, beats_per_seg):   # 不重叠，每 k 拍一段
            s6 = max(r6[i] - pad_before, 0);  e6 = min(r6[i + beats_per_seg] + pad_after, L)
            s12 = max(r12[i] - pad_before, 0); e12 = min(r12[i + beats_per_seg] + pad_after, L)
            if e6 - s6 < min_len or e12 - s12 < min_len:
                continue
            X6.append(resample(m6[:, s6:e6], out_len, axis=1))   # (6, out_len)
            X1.append(resample(m6[:1, s6:e6], out_len, axis=1))  # (1, out_len)
            Y.append(resample(m12[:, s12:e12], out_len, axis=1)) # (12, out_len)
            SID.append(sid)

    if not X6:
        return {"six2twelve": None, "single2twelve": None, "subjects": [], "skipped": n_skip}

    import numpy as np
    X6 = np.stack(X6); X1 = np.stack(X1); Y = np.stack(Y)
    SID = np.array(SID)
    return {
        "six2twelve": {"X": X6, "Y": Y},
        "single2twelve": {"X": X1, "Y": Y},
        "subjects": common,
        "subject_ids": SID,
        "beats_per_seg": beats_per_seg, "out_len": out_len,
        "skipped": n_skip,
    }


# =======================================================================
# 命令行演示
# =======================================================================
if __name__ == "__main__":
    # 真实训练集：d12(标签) + d6(输入) 按HNU配对，切5秒段
    DATA = os.path.join(os.path.dirname(__file__), "..", "..", "数据集", "华为官方数据")
    d12_dir = os.path.join(DATA, "d12")
    d6_dir = os.path.join(DATA, "d6")

    print("=" * 50)
    print("构建赛题一数据管线 (d6 -> d12)")
    print("=" * 50)
    result = build_dataset(d12_dir, d6_dir, segment_len=5000)   # 5秒@1000Hz
    subjects = result["subjects"]
    print(f"成功配对的被试数: {len(subjects)}")
    print(f"示例被试: {subjects[:5]}")

    s2t = result["six2twelve"]
    t2t = result["single2twelve"]
    if s2t is not None:
        print(f"\n六导->12导 任务:")
        print(f"  X(输入6导) shape: {s2t['X'].shape}  单位uV")
        print(f"  Y(标签12导) shape: {s2t['Y'].shape}")
        print(f"\n单导->12导 任务 (取d6的I导):")
        print(f"  X(输入1导) shape: {t2t['X'].shape}")
        print(f"  Y(标签12导) shape: {t2t['Y'].shape}")
        print(f"\n切段长度: {result['segment_len']}点 = {result['segment_len']/1000:.1f}秒 @1000Hz")
        # 检查第一段数据有效性
        import numpy as np
        chunk = t2t['X'][0, 0, :50]
        print(f"\n样例: 单导第1段前50点(uV) = {np.round(chunk,1)}")
        print(f"      段内非NaN比例 = {np.mean(~np.isnan(t2t['X'][0])):.3f}")
    else:
        print("未配对到数据，检查 d12/d6 路径")

