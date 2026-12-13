"""load_ptb_diagnostic.py —— PTB Diagnostic 数据集加载

PTB Diagnostic: 549 条 15 导(12标准+3Frank) 1000Hz 临床 ECG，WFDB 格式。
本模块提取前 12 导，下采样到 500Hz，切分成 10 秒段(5000点)，构造六导→12导样本。

用法:
    from load_ptb_diagnostic import build_ptb_diagnostic_dataset
    data = build_ptb_diagnostic_dataset(ptb_dir, max_records=None)
    # data['six2twelve'] = {'X': (N,6,5000), 'Y': (N,12,5000)}
"""
import os
import numpy as np

try:
    import wfdb
except ImportError:
    wfdb = None

LEAD_NAMES_12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def resample_1000_to_500(signal):
    """1000Hz → 500Hz 下采样（取偶数点，简单降采样）。
    signal: (..., 2N) → (..., N)
    """
    return signal[..., ::2].copy()


def segment_signal(signal, seg_len=5000, overlap=0):
    """将长信号切分成固定长度的段。
    signal: (12, L)
    返回: (N, 12, seg_len)
    """
    L = signal.shape[-1]
    if L < seg_len:
        # 补零
        pad = np.zeros((12, seg_len - L), dtype=np.float32)
        return np.concatenate([signal, pad], axis=-1)[np.newaxis, :]

    step = seg_len - overlap
    segments = []
    for start in range(0, L - seg_len + 1, step):
        segments.append(signal[:, start:start + seg_len])
    if not segments:
        segments.append(signal[:, :seg_len])
    return np.array(segments, dtype=np.float32)


def normalize_signal(signal):
    """按导联 z-score 归一化。
    signal: (N, 12, L) or (12, L)
    """
    if signal.ndim == 2:
        signal = signal[np.newaxis, :]
    for i in range(12):
        std = signal[:, i, :].std()
        if std > 1e-8:
            signal[:, i, :] = (signal[:, i, :] - signal[:, i, :].mean()) / std
    return signal


def load_record(record_path, target_fs=500, seg_len=5000):
    """加载单条 PTB Diagnostic 记录，切分成 10 秒段。
    record_path: 不含扩展名的记录路径（如 ptb_diagnostic/records/patient001/s0010_re）
    返回: (N, 12, seg_len) numpy array
    """
    if wfdb is None:
        raise ImportError("请先安装 wfdb: pip install wfdb")

    record = wfdb.rdrecord(record_path)
    # record.p_signal: (L, 15)，前 12 导是标准 12 导，后 3 导是 Frank 导
    sig = record.p_signal[:, :12].T.astype(np.float32)  # (12, L)

    # 处理 NaN
    sig = np.nan_to_num(sig, nan=0.0)

    # 下采样 1000Hz → 500Hz
    if record.fs == 1000:
        sig = resample_1000_to_500(sig)  # (12, L/2)

    # 切分成 10 秒段
    segments = segment_signal(sig, seg_len=seg_len, overlap=0)  # (N, 12, 5000)

    return segments


def build_ptb_diagnostic_dataset(ptb_dir, max_records=None, seg_len=5000, task="six2twelve"):
    """构建 PTB Diagnostic 数据集。

    Args:
        ptb_dir: PTB Diagnostic 根目录（解压后的目录，含 patient001/ 等子目录）
        max_records: 最多加载记录数（None=全部）
        seg_len: 每段长度（5000=10秒@500Hz）
        task: 'six2twelve' 或 'both'

    Returns:
        dict: 含 'six2twelve'，每个为 {'X': array, 'Y': array}
    """
    # 查找所有 .hea 文件
    hea_files = []
    for root, dirs, files in os.walk(ptb_dir):
        for f in files:
            if f.endswith('.hea'):
                hea_files.append(os.path.join(root, f))
    hea_files.sort()
    print(f"找到 {len(hea_files)} 条记录")

    if max_records:
        hea_files = hea_files[:max_records]
        print(f"限制加载: {len(hea_files)} 条")

    all_segments = []
    loaded = 0
    failed = 0

    for hea_path in hea_files:
        record_path = hea_path[:-4]  # 去掉 .hea
        try:
            segments = load_record(record_path, target_fs=500, seg_len=seg_len)
            all_segments.append(segments)
            loaded += 1
        except Exception as e:
            failed += 1
            continue

        if loaded % 50 == 0:
            print(f"  已加载 {loaded} 条记录...")

    if not all_segments:
        raise RuntimeError("没有成功加载任何记录，请检查数据路径和格式")

    all_segments = np.concatenate(all_segments, axis=0)  # (N, 12, 5000)
    print(f"加载完成: 成功 {loaded} 条, 失败 {failed}, 共 {len(all_segments)} 段")

    # 归一化
    all_segments = normalize_signal(all_segments)

    result = {}
    if task in ('six2twelve', 'both'):
        # 六导输入：I, II, III, aVR, aVL, aVF
        X = all_segments[:, :6, :].copy()
        Y = all_segments.copy()
        result['six2twelve'] = {'X': X.astype(np.float32), 'Y': Y.astype(np.float32)}
        print(f"六导→12导: {result['six2twelve']['X'].shape}")

    return result


if __name__ == "__main__":
    ptb_dir = r"D:\obsidian\obsidian\竞赛\ptb_diagnostic"
    if os.path.exists(ptb_dir):
        data = build_ptb_diagnostic_dataset(ptb_dir, max_records=10)
        print("测试加载成功！")
    else:
        print(f"PTB Diagnostic 目录不存在: {ptb_dir}")
