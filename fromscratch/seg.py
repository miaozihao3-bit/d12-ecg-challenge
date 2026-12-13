"""seg.py — Step2：R 波检测 + 心拍对齐切段（从零手搓版）

## 为什么必须做这一步（赛题一的真正难点）

d6 和 d12 是**同一个被试的两次独立采集**（文件时间戳差几分钟，信号区间完全不重叠）：
    d6  20260721-151009  →  信号覆盖 [151009, 151129]（120 s）
    d12 20260721-151353  →  信号覆盖 [151353, 151513]（120 s）

所以**直接逐点比较，相关系数 ≈ 0**。这不是数据坏了，而是「两个不同时刻的心跳」。
如果就这么拿去训练，模型面对的是纯噪声→标签，学不到东西（这正是很多人第一步就卡住的地方）。

## 解法：把「时间对齐」换成「心拍对齐」

同一被试在几分钟内，逐拍形态高度稳定（同一颗心脏、同一套电极位置）。
于是：
    1. 在输入(d6) 和标签(d12) 上**各自独立**检测 R 波；
    2. 假设输入的**第 k 个 R 波**与标签的**第 k 个 R 波**是同一拍；
    3. 按「每 5 拍一段」切窗，各自切出本地的 5 拍，再重采样到统一长度。

这样模型的监督信号变成「这一拍的稀疏导联 → 这一拍的 12 导联」，学的是**形态映射**，
而不是去猜「某个绝对时间点上发生了什么」。

## 这个策略的代价（答辩要能主动讲清楚）

按心拍索引配对隐含假设「两次采集的瞬时心率序列一致」。实际几分钟内心率会漂移，
所以第 k 拍严格来说不是同一拍 —— 这是对齐后 CC 上限只有 ~0.3 而不是 0.9 的主因。
它是**信息缺失**导致的天花板，不是模型不够大。
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, resample

FS = 1000.0
BEATS_PER_SEG = 5          # 每段包含 5 个心拍
OUT_LEN = 5000             # 重采样后的统一长度（5 拍 → 5000 点）
PAD_BEFORE = 150           # 段起点：首个 R 波前 150 ms（@1000Hz = 150 点）
PAD_AFTER = 200            # 段终点：末个 R 波后 200 ms
MIN_LEN = 2000             # 原始段太短就丢弃


def cc(a: np.ndarray, b: np.ndarray) -> float:
    """皮尔逊相关系数（赛题评分指标）。"""
    a = np.asarray(a, dtype=np.float64).ravel() - np.mean(a)
    b = np.asarray(b, dtype=np.float64).ravel() - np.mean(b)
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def bandpass(x: np.ndarray, fs: float, lo: float = 5.0, hi: float = 20.0) -> np.ndarray:
    """带通滤波。QRS 波群的主要能量在 5~20 Hz，滤掉基线漂移和高频噪声后 R 波才突出。

    用 filtfilt（零相位、前后各滤一遍）而不是 lfilter：
    否则滤波会引入相位延迟，检出的 R 波位置整体偏移，切窗就偏了。
    """
    b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def detect_r_peaks(x: np.ndarray, fs: float = FS, min_rr: float = 0.40) -> np.ndarray:
    """检测 R 波位置（返回采样点索引数组）。

    思路：带通 → 取绝对值 → 自适应阈值（95 分位的一半）→ 找峰。
      - distance  : 两个 R 波至少间隔 min_rr 秒，防重复检峰
      - prominence: 峰的突出度也要够，防把 T 波误判成 R 波

    ⚠️ min_rr 是**踩过坑的参数**，别随手调小：
      初版用 0.25 s（允许 240 bpm），结果 HNU11002 把 T 波误检成 R 波，
      检出 233 个峰（≈115 bpm，静息状态不可能），「第 k 拍」配对整体错位，
      对齐后 CC 反而是 -0.068；改成 0.40 s 后检出 161 个峰（79 bpm，正常），
      CC 恢复到 +0.536。
      0.40 s 对应上限 150 bpm，覆盖静息/轻度活动场景且足够安全。
    """
    f = bandpass(np.nan_to_num(np.asarray(x, dtype=np.float64)), fs)
    thr = np.percentile(np.abs(f), 95) * 0.5
    peaks, _ = find_peaks(f, height=thr, distance=int(min_rr * fs),
                          prominence=thr * 0.5)
    return peaks


def pair_segments(r_in: np.ndarray, r_out: np.ndarray,
                  beats: int = BEATS_PER_SEG,
                  pad_before: int = PAD_BEFORE, pad_after: int = PAD_AFTER,
                  L_in: int | None = None, L_out: int | None = None,
                  min_len: int = MIN_LEN):
    """按心拍索引把输入/标签配对切窗。

    返回 [(s_in, e_in, s_out, e_out), ...]，每项是一对（输入窗口, 标签窗口）。
    第 k 段覆盖第 i 到第 i+beats 个 R 波，步长 = beats（段之间不重叠）。
    """
    n = min(len(r_in), len(r_out)) - beats
    segs = []
    for i in range(0, max(n, 0), beats):
        s_in = max(r_in[i] - pad_before, 0)
        e_in = r_in[i + beats] + pad_after
        s_out = max(r_out[i] - pad_before, 0)
        e_out = r_out[i + beats] + pad_after
        if L_in is not None:
            e_in = min(e_in, L_in)
        if L_out is not None:
            e_out = min(e_out, L_out)
        if e_in - s_in < min_len or e_out - s_out < min_len:
            continue
        segs.append((s_in, e_in, s_out, e_out))
    return segs


def cut_pairs(sig_in: np.ndarray, sig_out: np.ndarray, fs: float = FS,
              out_len: int = OUT_LEN, min_rr: float = 0.40):
    """对齐切段的完整流程：检测 R 波 → 配对 → 重采样到统一长度。

    sig_in : (C_in, N) 输入（d6 的 6 导，或只取 I 导）
    sig_out: (12, N)   标签（d12）
    min_rr : R 波最小间距（秒），传给 detect_r_peaks；调小会引入误检，见其 docstring
    返回 (X, Y)：X (n_seg, C_in, out_len)，Y (n_seg, 12, out_len)，单位 µV
    """
    L = min(sig_in.shape[1], sig_out.shape[1])
    r_in = detect_r_peaks(sig_in[0, :L], fs, min_rr)   # 用 I 导联检 R 波（QRS 最清晰之一）
    r_out = detect_r_peaks(sig_out[0, :L], fs, min_rr)
    segs = pair_segments(r_in, r_out, L_in=L, L_out=L)
    X = [resample(sig_in[:, s:s2], out_len, axis=1) for s, s2, _, _ in segs]
    Y = [resample(sig_out[:, t:t2], out_len, axis=1) for _, _, t, t2 in segs]
    return np.stack(X).astype(np.float32), np.stack(Y).astype(np.float32)


def load_pair(d6_dir: str, d12_dir: str, sid: str):
    """按被试编号读入 d6 / d12 一对信号（单位 µV）。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ecg_io import parse_ecg_xml, to_uV, subject_id

    f6 = [f for f in os.listdir(d6_dir) if subject_id(f) == sid][0]
    f12 = [f for f in os.listdir(d12_dir) if subject_id(f) == sid][0]
    s6, _, sc6 = parse_ecg_xml(os.path.join(d6_dir, f6))
    s12, _, sc12 = parse_ecg_xml(os.path.join(d12_dir, f12))
    return to_uV(s6, sc6), to_uV(s12, sc12)


# ----------------------------------------------------------------------
if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "数据集", "华为官方数据")
    d6_dir, d12_dir = os.path.join(root, "d6"), os.path.join(root, "d12")

    sig6, sig12 = load_pair(d6_dir, d12_dir, "HNU11001")
    L = min(sig6.shape[1], sig12.shape[1])
    print(f"d6 {sig6.shape} @{FS}Hz  vs  d12 {sig12.shape}")
    print(f"两者都覆盖 {L/FS:.1f} s，但属于**不同时间段**的两次采集\n")

    # ---- 检测 R 波 ----
    r6 = detect_r_peaks(sig6[0, :L], FS)
    r12 = detect_r_peaks(sig12[0, :L], FS)
    print(f"检出 R 波：d6 {len(r6)} 个，d12 {len(r12)} 个")
    print(f"  平均 RR 间期：d6 {np.diff(r6).mean()/FS*1000:.0f} ms "
          f"({60/(np.diff(r6).mean()/FS):.0f} bpm)，"
          f"d12 {np.diff(r12).mean()/FS*1000:.0f} ms "
          f"({60/(np.diff(r12).mean()/FS):.0f} bpm)")

    # ---- 对比：不对齐 vs 心拍对齐 ----
    cc_raw = cc(sig6[0, :L], sig12[0, :L])
    X, Y = cut_pairs(sig6[:6, :L], sig12[:, :L])
    # 逐段算 I 导联 CC（输入 I vs 标签 I），再平均
    per_seg = np.array([cc(X[k, 0], Y[k, 0]) for k in range(len(X))])
    cc_aligned = float(np.median(per_seg))
    print(f"\n段数 {len(X)}   X{X.shape}  Y{Y.shape}")
    print(f"I 导联 CC  逐点不对齐 = {cc_raw:+.3f}")
    print(f"I 导联 CC  心拍对齐后 = {cc_aligned:+.3f}  (逐段中位数)")
    print(f"           逐段分布 中位数 {np.median(per_seg):+.3f} / "
          f"25%分位 {np.percentile(per_seg,25):+.3f} / 75%分位 {np.percentile(per_seg,75):+.3f}")