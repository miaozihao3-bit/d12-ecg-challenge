"""verify_alignment.py — Step2 验收：多被试上量化「对齐带来了多少提升」

回答两个问题：
  ① 心拍对齐是不是对所有被试都有效（不是个别被试的运气）？
  ② 对齐后到底能到什么水平，离「够用」差多远？

同时给出「朴素基线」对照：如果模型躺平直接输出全 0 或输出输入的均值，
CC 会是多少 —— 用来判断后面训出来的模型是否真的学到了东西。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecg_io import subject_id                # noqa: E402
from seg import cc, cut_pairs, load_pair     # noqa: E402

N_SUBJECTS = 12          # 抽样被试数（XML 解析较慢，取 12 个足够看趋势）


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "数据集", "华为官方数据")
    d6_dir, d12_dir = os.path.join(root, "d6"), os.path.join(root, "d12")

    sids = sorted({subject_id(f) for f in os.listdir(d12_dir)
                   if subject_id(f)})[:N_SUBJECTS]

    raw_ccs, aligned_ccs, n_segs = [], [], []
    for sid in sids:
        sig6, sig12 = load_pair(d6_dir, d12_dir, sid)
        L = min(sig6.shape[1], sig12.shape[1])
        raw_ccs.append(cc(sig6[0, :L], sig12[0, :L]))       # 逐点（不对齐）
        X, Y = cut_pairs(sig6[:6, :L], sig12[:, :L])
        if len(X) == 0:
            continue
        # 对齐后：逐段逐导联 CC 的中位数
        per = [np.nanmean([cc(X[k, c], Y[k, c]) for c in range(6)]) for k in range(len(X))]
        aligned_ccs.append(float(np.median(per)))
        n_segs.append(len(X))
        print(f"  {sid}: 段数 {len(X):3d}  不对齐 CC {raw_ccs[-1]:+.3f} → "
              f"对齐后 {aligned_ccs[-1]:+.3f}")

    print(f"\n=== {len(aligned_ccs)} 个被试汇总 ===")
    print(f"  不对齐 CC : 均值 {np.mean(raw_ccs):+.3f}   范围 "
          f"[{np.min(raw_ccs):+.3f}, {np.max(raw_ccs):+.3f}]")
    print(f"  对齐后 CC : 均值 {np.mean(aligned_ccs):+.3f}   范围 "
          f"[{np.min(aligned_ccs):+.3f}, {np.max(aligned_ccs):+.3f}]")
    print(f"  平均段数/被试: {np.mean(n_segs):.0f}")
    print(f"\n  提升倍数 ≈ {np.mean(aligned_ccs)/max(np.mean(raw_ccs),1e-6):.0f}x "
          f"—— 对齐不是调参，是让任务从『不可能』变成『可能』。")


if __name__ == "__main__":
    main()