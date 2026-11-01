"""
手表单导联 ECG → d12 12导联 数据构建
- 手表: 500 Hz, 单导联, μV, JSONL 格式
- d12: 1000 Hz, 12导联, 整数码×0.1575=μV, XML
- d12 降采样到 500 Hz, 各自 R 波检测, 按心拍序号配对切段
"""
import sys, os, glob, json, re
import numpy as np
from scipy.signal import resample, find_peaks

sys.path.insert(0, r'D:\obsidian\obsidian\竞赛\submission')
from prep_data import (
    parse_ecg_xml, _bandpass, _detect_r_waves, _segments_from_r,
    _write_leads_matrix, _xml_id, LEAD_ORDER_12, EXCLUDE
)

WATCH_DIR = r'D:\obsidian\obsidian\竞赛\数据集\华为官方数据\手表ECG\extracted'
D12_DIR = r'D:\obsidian\obsidian\竞赛\数据集\华为官方数据\d12'
OUT_NPZ = r'D:\obsidian\obsidian\竞赛\submission\data\watch_d12.npz'

LEAD_ORDER_12 = ['MDC_ECG_LEAD_I','MDC_ECG_LEAD_II','MDC_ECG_LEAD_III',
                  'MDC_ECG_LEAD_AVR','MDC_ECG_LEAD_AVL','MDC_ECG_LEAD_AVF',
                  'MDC_ECG_LEAD_V1','MDC_ECG_LEAD_V2','MDC_ECG_LEAD_V3',
                  'MDC_ECG_LEAD_V4','MDC_ECG_LEAD_V5','MDC_ECG_LEAD_V6']


def load_watch_ecg(txt_path):
    """加载手表 ECG txt (JSONL) → (信号数组 μV, 采样率 500)"""
    vals = []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for v in row['voltage']:
                vals.append(float(v['value']))
    return np.array(vals, dtype=np.float32), 500.0


def downsample_1000_to_500(sig):
    """1000 Hz → 500 Hz，每隔一个点取一个（整数倍降采样）"""
    return sig[::2]


def build_watch_d12(beats_per_seg=5, out_len=5000,
                    pad_before=75, pad_after=100, min_len=1000):
    """
    手表(输入,500Hz) + d12(标签,1000Hz→500Hz) → (X, Y, sids)
    全部 μV, 重采样到 out_len。
    pad_before/pad_after 是 500Hz 下的点数（对应 1000Hz 下的一半）。
    """
    d12_files = {_xml_id(f): f for f in glob.glob(os.path.join(D12_DIR, "*.xml"))}
    
    # 收集手表文件: {sid: [txt_path, ...]}
    watch_files = {}
    for sid in os.listdir(WATCH_DIR):
        subj_dir = os.path.join(WATCH_DIR, sid)
        if not os.path.isdir(subj_dir) or sid == 'test':
            continue
        txts = sorted([f for f in os.listdir(subj_dir) if f.endswith('.txt')])
        if txts:
            watch_files[sid] = [os.path.join(subj_dir, t) for t in txts]
    
    common = sorted(set(d12_files) & set(watch_files) - set(EXCLUDE))
    print(f"共同被试: {len(common)}")
    print(f"手表文件总数: {sum(len(v) for v in watch_files.values())}")
    
    X, Y, SID = [], [], []
    n_skip = 0
    n_short = n_noisy = n_fewbeat = 0
    
    for sid in common:
        # 加载 d12
        leads12, scale12, fs12 = parse_ecg_xml(d12_files[sid])
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)  # → μV（内部已乘scale）
        # d12 降采样到 500 Hz
        m12_500 = np.stack([downsample_1000_to_500(m12[i]) for i in range(12)])
        
        # d12 的 R 波（用 I 导联）
        r12 = _detect_r_waves(m12_500[0], 500.0)
        if len(r12) < beats_per_seg + 2:
            n_skip += 1
            continue
        
        # 每个手表采集文件
        for txt_path in watch_files[sid]:
            watch_sig, fs_w = load_watch_ecg(txt_path)
            L = min(len(watch_sig), m12_500.shape[1])
            # 异常过滤1：时长 < 30秒（15000点@500Hz）
            if L < 15000:
                n_short += 1
                continue
            # 异常过滤2：std > 2000 μV（异常高噪声/运动伪影）
            if np.std(watch_sig[:L]) > 2000:
                n_noisy += 1
                continue
            # 手表 R 波
            rw = _detect_r_waves(watch_sig[:L], 500.0)
            # 异常过滤3：R波数 < 20（心率过慢或检测失败）
            if len(rw) < 20:
                n_fewbeat += 1
                continue
            if len(rw) < beats_per_seg + 2:
                continue
            
            # 按心拍配对切段
            for sw, ew, s12, e12 in _segments_from_r(
                rw, r12, beats_per_seg, pad_before, pad_after, L, min_len):
                X.append(resample(watch_sig[sw:ew].reshape(1, -1), out_len, axis=1))
                Y.append(resample(m12_500[:, s12:e12], out_len, axis=1))
                SID.append(sid)
    
    X = np.stack(X).astype(np.float32)
    Y = np.stack(Y).astype(np.float32)
    print(f"生成段数: {len(X)}, 跳过被试: {n_skip}")
    print(f"异常过滤: 过短{n_short} 高噪声{n_noisy} R波过少{n_fewbeat}")
    print(f"X shape: {X.shape}, Y shape: {Y.shape}")
    print(f"X 范围: [{X.min():.1f}, {X.max():.1f}] μV")
    print(f"Y 范围: [{Y.min():.1f}, {Y.max():.1f}] μV")
    
    np.savez_compressed(OUT_NPZ, X=X, Y=Y, sids=np.array(SID), subjects=common)
    print(f"已保存到 {OUT_NPZ}")
    return X, Y, SID, common


if __name__ == '__main__':
    build_watch_d12()
