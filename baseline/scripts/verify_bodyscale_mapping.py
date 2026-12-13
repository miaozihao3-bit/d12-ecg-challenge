"""verify_bodyscale_mapping.py —— 判定体脂秤6通道是否直接=肢体6导（I,II,III,aVR,aVL,aVF）

方法：同一被试（HNU11069），体脂秤 CSV(500Hz, 通道1,2,9,10,11,12) vs d6 XML(1000Hz 肢体6导)。
    各自 R 波对齐分段（每段5拍，重采样到同长），算 6×6 对齐后 CC 矩阵。
    对角线显著高 → 通道顺序=导联顺序（直接映射）；否则需导联重建。
"""
import os, sys, glob, csv
import numpy as np
from scipy.signal import find_peaks, butter, filtfilt, resample
sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import parse_ecg_xml

DATA = os.path.join("..", "..", "数据集", "华为官方数据")
LEAD6 = ["MDC_ECG_LEAD_I", "MDC_ECG_LEAD_II", "MDC_ECG_LEAD_III",
         "MDC_ECG_LEAD_AVR", "MDC_ECG_LEAD_AVL", "MDC_ECG_LEAD_AVF"]
LNAME = ["I", "II", "III", "aVR", "aVL", "aVF"]
BS_CH = [1, 2, 9, 10, 11, 12]
PH = 399.856934


def bandpass(x, fs, lo=0.5, hi=40.0):
    b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def detect_r(sig, fs, min_rr=0.25):
    f = bandpass(sig, fs)
    thr = np.percentile(np.abs(f), 95) * 0.5
    peaks, _ = find_peaks(f, height=thr, distance=int(min_rr * fs), prominence=thr * 0.5)
    return peaks


def aligned_cc_matrix(sig_a, sig_b, fs_a, fs_b, beats=5, out_len=2000):
    """两信号各自R波对齐后，段内 CC 平均。sig_a/b: (n_ch, T)。返回 (n_a, n_b) CC矩阵"""
    # 用第一通道检测 R 波
    ra = detect_r(sig_a[0], fs_a)
    rb = detect_r(sig_b[0], fs_b)
    n = min(len(ra), len(rb)) - beats
    if n <= 0:
        return None
    mat = np.zeros((sig_a.shape[0], sig_b.shape[0]))
    cnt = 0
    for i in range(0, n, beats):
        s_a = max(ra[i] - 150, 0); e_a = min(ra[i + beats] + 200, sig_a.shape[1])
        s_b = max(rb[i] - 150, 0); e_b = min(rb[i + beats] + 200, sig_b.shape[1])
        if e_a - s_a < 2000 or e_b - s_b < 2000:
            continue
        a = resample(sig_a[:, s_a:e_a], out_len, axis=1)   # (na, out_len)
        b = resample(sig_b[:, s_b:e_b], out_len, axis=1)   # (nb, out_len)
        for x in range(a.shape[0]):
            for y in range(b.shape[0]):
                aa = a[x] - a[x].mean(); bb = b[y] - b[y].mean()
                den = np.sqrt((aa**2).sum()) * np.sqrt((bb**2).sum())
                mat[x, y] += float((aa * bb).sum() / (den + 1e-8))
        cnt += 1
    return mat / max(cnt, 1)


def main():
    # 找 HNU11069 的 d6 XML 与体脂秤 CSV
    f6 = [f for f in glob.glob(os.path.join(DATA, "d6", "*.xml")) if "HNU11069" in f]
    target_csv = None
    for f in glob.glob(os.path.join(DATA, "t体脂秤", "Export", "*.csv")):
        with open(f, encoding="utf-8-sig") as fh:
            if "HNU11069" in fh.readline():
                target_csv = f
                break
    if not f6 or not target_csv:
        print("缺数据"); return
    print(f"d6: {os.path.basename(f6[0])}  体脂秤: {os.path.basename(target_csv)}")

    # 读 d6 肢体6导（µV, 1000Hz）
    leads, scale, _ = parse_ecg_xml(f6[0])
    m6 = np.stack([leads[ln] * scale for ln in LEAD6])   # (6, L)

    # 读体脂秤6通道（mV→µV, 500Hz, 去占位）
    rows = []
    with open(target_csv, encoding="utf-8-sig") as fh:
        r = csv.reader(fh)
        for row in r:
            if row and row[0].strip().isdigit():
                rows.append([float(x) for x in row[:13]])
    arr = np.array(rows)
    bs = np.stack([np.where(np.abs(arr[:, c] - PH) < 1e-2, np.nan, arr[:, c]) * 1000.0 for c in BS_CH])
    for i in range(bs.shape[0]):  # NaN 填充
        nan = np.isnan(bs[i])
        if nan.any():
            bs[i, nan] = np.nanmedian(bs[i])

    # 对齐后 CC 矩阵：体脂秤6通道(行) vs d6肢体6导(列)
    mat = aligned_cc_matrix(bs, m6, 500, 1000)
    print("\n体脂秤6通道 → d6肢体6导 对齐后 CC 矩阵（行=通道1,2,9,10,11,12；列=I,II,III,aVR,aVL,aVF）:")
    print("        " + "  ".join(f"{n:>6}" for n in LNAME))
    for i, ch in enumerate(BS_CH):
        print(f" ch{ch:2d} " + "  ".join(f"{mat[i, j]:6.3f}" for j in range(6)))
    # 对角线 vs 非对角线
    diag = np.diag(mat)
    off = mat[~np.eye(6, dtype=bool)]
    print(f"\n对角线均值 {diag.mean():.3f}  vs 非对角线均值 {off.mean():.3f}")
    # 每通道最大对应
    for i, ch in enumerate(BS_CH):
        j = np.argmax(mat[i])
        print(f"  通道{ch} 最像 → {LNAME[j]} ({mat[i, j]:.3f})")


if __name__ == "__main__":
    main()