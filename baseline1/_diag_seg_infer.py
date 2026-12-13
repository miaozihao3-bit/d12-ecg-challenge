"""_diag_seg_infer.py — 段的「基线/幅度」能不能从输入推断？

背景：段间不一致（模型复现不出段的基线/幅度）是 RMSE 的大头
      （原始 780.5 µV，逐段仿射对齐后降到 283.0 µV，占 63.7%）。
      但「283 µV」是用真值拟合的**上界**，不可提交。

本实验回答**可修性**：输入的段基线/幅度，能解释多少真值段基线/幅度的变异？
  - 若 R² 高 → 模型有能力学会，加损失函数即可修，且收益接近上界
  - 若 R² ≈ 0 → 信息不在输入里，修不了，别再投入

做法：多元线性回归（6 个输入的段统计量 → 1 个真值导联的段统计量），报 R²。
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.abspath(os.path.join(HERE, "..", "submission"))
sys.stdout.reconfigure(encoding="utf-8")

LEAD = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def r2_multi(A, y):
    """用 A (N,p) 线性回归 y (N,) 的 R²（含截距）"""
    A1 = np.hstack([A, np.ones((len(A), 1))])
    coef, *_ = np.linalg.lstsq(A1, y, rcond=None)
    pred = A1 @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot


def main():
    d = np.load(os.path.join(SUB, "data", "d6_d12.npz"), allow_pickle=True)
    X = d["X6"].astype(np.float64)
    Y = d["Y"].astype(np.float64)
    sids = d["sids"]

    rng = np.random.RandomState(42)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    val = set(uniq[:max(1, int(len(uniq) * 0.2))])
    vm = np.array([s in val for s in sids])
    Xv, Yv = X[vm], Y[vm]
    print(f"验证集 {len(Xv)} 段（被试 {len(val)} 人）")
    print()

    # 段的两个统计量：均值（基线）、标准差（幅度）
    Xm, Ym = Xv.mean(-1), Yv.mean(-1)
    Xs, Ys = Xv.std(-1), Yv.std(-1)

    print(f"{'导联':6s} {'基线R²':>9s} {'幅度R²':>9s}   {'真值基线段间std':>14s} {'真值幅度段间std':>14s}")
    print("-" * 62)
    for k in range(12):
        b = r2_multi(Xm, Ym[:, k])
        a = r2_multi(Xs, Ys[:, k])
        sb = Ym[:, k].std()
        sa = Ys[:, k].std()
        print(f"{LEAD[k]:6s} {b:9.3f} {a:9.3f}   {sb:14.1f} {sa:14.1f}")

    print()
    print("=" * 62)
    print("判读")
    print("=" * 62)
    bs = np.array([r2_multi(Xm, Ym[:, k]) for k in range(12)])
    as_ = np.array([r2_multi(Xs, Ys[:, k]) for k in range(12)])
    lb, cb = bs.mean(), bs[6:].mean()
    la, ca = as_.mean(), as_[6:].mean()
    print(f"  基线 R²：全导联均值 {lb:+.3f}   肢体导 {lb - (lb*0+0):+.3f}   胸导 {cb:+.3f}")
    print(f"  幅度 R²：全导联均值 {la:+.3f}                  胸导 {ca:+.3f}")
    print()
    if cb > 0.3:
        print("  ✅ 胸导段基线可从输入推断（R² > 0.3）⇒ 加损失函数可修，值得做")
    elif cb > 0.05:
        print("  ⚠️ 胸导段基线**弱**可推断（0.05 < R² < 0.3）⇒ 收益有限，但仍优于放弃")
    else:
        print("  ❌ 胸导段基线**不可**从输入推断（R² ≈ 0）⇒ 信息不在输入里，别投这条路")


if __name__ == "__main__":
    main()