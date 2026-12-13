"""load_ptbxl.py —— PTB-XL 数据集加载（100Hz → 上采样500Hz）

PTB-XL: 21837 条 10 秒 12 导 ECG，100Hz/500Hz 两版。
本模块加载 100Hz 版本，上采样到 500Hz（5000点），构造六导→12导和单导→12导样本。

用法:
    from load_ptbxl import build_ptbxl_dataset
    data = build_ptbxl_dataset(ptbxl_dir, max_records=None)
    # data['six2twelve'] = {'X': (N,6,5000), 'Y': (N,12,5000)}
    # data['single2twelve'] = {'X': (N,4,5000), 'Y': (N,12,5000)}
"""
import os
import numpy as np

try:
    import wfdb
except ImportError:
    wfdb = None

LEAD_NAMES_12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_NAMES_6 = ["I", "II", "III", "aVR", "aVL", "aVF"]


def resample_100_to_500(signal):
    """将 100Hz 信号上采样到 500Hz（线性插值）。
    signal: (..., 1000) → (..., 5000)
    """
    from numpy import interp
    orig_len = signal.shape[-1]
    target_len = orig_len * 5
    x_orig = np.linspace(0, 1, orig_len)
    x_target = np.linspace(0, 1, target_len)
    resampled = np.zeros(signal.shape[:-1] + (target_len,), dtype=np.float32)
    # 逐导联插值
    flat = signal.reshape(-1, orig_len)
    flat_out = resampled.reshape(-1, target_len)
    for i in range(flat.shape[0]):
        flat_out[i] = interp(x_target, x_orig, flat[i])
    return resampled


def compute_derived_leads(I, II):
    """从 I, II 导计算 III, aVR, aVL, aVF。"""
    III = II - I
    aVR = -(I + II) / 2
    aVL = (I - III) / 2
    aVF = (II + III) / 2
    return III, aVR, aVL, aVF


def load_record(record_path, fs_target=500):
    """加载单条 PTB-XL 记录，返回 12 导信号 (12, 5000)。
    record_path: 不含扩展名的记录路径（如 ptb_xl/records100/00000/00001_lr）
    """
    if wfdb is None:
        raise ImportError("请先安装 wfdb: pip install wfdb")

    record = wfdb.rdrecord(record_path)
    # record.p_signal: (1000, 12)，12 导顺序和 LEAD_NAMES_12 一致
    sig = record.p_signal.T.astype(np.float32)  # (12, 1000)

    # 处理 NaN
    sig = np.nan_to_num(sig, nan=0.0)

    # 上采样到 500Hz
    if record.fs == 100:
        sig = resample_100_to_500(sig)  # (12, 5000)

    # 归一化（按导联 z-score，和华为数据处理一致）
    for i in range(12):
        std = sig[i].std()
        if std > 1e-8:
            sig[i] = (sig[i] - sig[i].mean()) / std

    return sig


def build_ptbxl_dataset(ptbxl_dir, max_records=None, out_len=5000, task="both"):
    """构建 PTB-XL 数据集（六导→12导 和/或 单导→12导）。

    Args:
        ptbxl_dir: PTB-XL 根目录（含 records100/ 和 ptbxl_database.csv）
        max_records: 最多加载记录数（None=全部）
        out_len: 输出序列长度（5000=10秒@500Hz）
        task: 'six2twelve' / 'single2twelve' / 'both'

    Returns:
        dict: 含 'six2twelve' 和/或 'single2twelve'，每个为 {'X': array, 'Y': array}
    """
    import pandas as pd

    records_dir = os.path.join(ptbxl_dir, "records100")
    csv_path = os.path.join(ptbxl_dir, "ptbxl_database.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"元数据 CSV 不存在: {csv_path}")
    if not os.path.exists(records_dir):
        raise FileNotFoundError(f"records100 目录不存在: {records_dir}")

    # 读取元数据
    df = pd.read_csv(csv_path)
    print(f"PTB-XL 元数据: {len(df)} 条记录")

    if max_records:
        df = df.head(max_records)
        print(f"限制加载: {len(df)} 条")

    X_six, Y_six = [], []
    X_single, Y_single = [], []

    loaded = 0
    failed = 0

    for _, row in df.iterrows():
        # 记录文件名（如 00001_lr）
        filename = row['filename_hr'] if 'filename_hr' in row else row.get('filename_lr', '')
        # filename_hr 是 500Hz 版本，filename_lr 是 100Hz 版本
        # 我们用 100Hz 版本，所以用 filename_lr
        if 'filename_lr' in row:
            filename = row['filename_lr']

        record_path = os.path.join(ptbxl_dir, filename)
        if not os.path.exists(record_path + '.dat'):
            failed += 1
            continue

        try:
            sig12 = load_record(record_path)  # (12, 5000)
        except Exception as e:
            failed += 1
            continue

        # 裁剪到 out_len
        if sig12.shape[-1] > out_len:
            sig12 = sig12[:, :out_len]
        elif sig12.shape[-1] < out_len:
            # 补零
            pad = np.zeros((12, out_len - sig12.shape[-1]), dtype=np.float32)
            sig12 = np.concatenate([sig12, pad], axis=-1)

        if task in ('six2twelve', 'both'):
            # 六导输入：I, II, III, aVR, aVL, aVF
            x_six = sig12[:6].copy()
            X_six.append(x_six)
            Y_six.append(sig12.copy())

        if task in ('single2twelve', 'both'):
            # 单导输入：I 导 + 派生通道（dI, d²I, 包络）
            I = sig12[0]
            dI = np.diff(I, prepend=I[:1])
            d2I = np.diff(dI, prepend=dI[:1])
            envelope = np.convolve(np.abs(I), np.ones(50)/50, mode='same')
            x_single = np.stack([I, dI, d2I, envelope], axis=0)
            X_single.append(x_single)
            Y_single.append(sig12.copy())

        loaded += 1
        if loaded % 1000 == 0:
            print(f"  已加载 {loaded} 条...")

    print(f"加载完成: 成功 {loaded}, 失败 {failed}")

    result = {}
    if task in ('six2twelve', 'both') and X_six:
        result['six2twelve'] = {
            'X': np.array(X_six, dtype=np.float32),
            'Y': np.array(Y_six, dtype=np.float32),
        }
        print(f"六导→12导: {result['six2twelve']['X'].shape}")
    if task in ('single2twelve', 'both') and X_single:
        result['single2twelve'] = {
            'X': np.array(X_single, dtype=np.float32),
            'Y': np.array(Y_single, dtype=np.float32),
        }
        print(f"单导→12导: {result['single2twelve']['X'].shape}")

    return result


if __name__ == "__main__":
    # 测试加载
    ptbxl_dir = r"D:\obsidian\obsidian\竞赛\ptb_xl"
    if os.path.exists(ptbxl_dir):
        data = build_ptbxl_dataset(ptbxl_dir, max_records=10)
        print("测试加载成功！")
    else:
        print(f"PTB-XL 目录不存在: {ptbxl_dir}")
