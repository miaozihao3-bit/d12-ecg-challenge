"""linear_upper_bound.py —— 上限实测②：线性 d6→d12 回归，估计数据可线性解释的信息上限

原理：用 6导输入回归 12导标签（同 R波对齐段，与 train 同一数据管线），
     以"线性回归能达成的每导联 CC"作为数据信息下限（非线性模型只能 ≥ 它）。
     若线性 CC 就低（如 <0.4），说明 async 数据本身信息有限，0.7 需谨慎。
用法：python linear_upper_bound.py [--max_subjects 30]
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import build_dataset_aligned

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def per_lead_cc(yp, yt):
    """每导联 CC：对全部样本合并算（赛题口径）。yp/yt: (N, 12, T)"""
    ccs = []
    for i in range(12):
        a = yp[:, i].ravel(); b = yt[:, i].ravel()
        a = a - a.mean(); b = b - b.mean()
        r = float((a * b).sum() / (np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum()) + 1e-8))
        ccs.append(r)
    return np.array(ccs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_subjects", type=int, default=30, help="用前N被试（默认30，线性回归快）")
    args = ap.parse_args()

    print(f"构建 R波对齐数据（前{args.max_subjects}被试）...")
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"), os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000, max_subjects=args.max_subjects,
    )
    d = res["six2twelve"]
    X = d["X"]; Y = d["Y"]  # (N, 6, T), (N, 12, T)
    N = len(X)
    print(f"样本: {N} 段  X{X.shape} Y{Y.shape}")

    # 把每段展平成向量，线性回归: Y_t 的每个导联每个时间点用同一 W? 不，用全局线性映射
    # 为控制规模：对每导联独立拟合  y_i(t) ≈ w_i @ x(t)   （x(t)=6导在时刻t的值）
    # 即: Y (N,12,T) vs X (N,6,T)：每个输出导联一个 w(6,)
    Xf = X.transpose(0, 2, 1).reshape(-1, 6)   # (N*T, 6)
    Yf = Y.transpose(0, 2, 1).reshape(-1, 12)  # (N*T, 12)
    print(f"展平样本: Xf{Xf.shape} Yf{Yf.shape}")

    # 加一列常数项（截距）
    Xc = np.hstack([Xf, np.ones((len(Xf), 1))])  # (N*T, 7)

    # 每导联最小二乘: w = (Xc^T Xc)^-1 Xc^T y
    ccs = np.zeros(12)
    for i in range(12):
        y = Yf[:, i]
        w, *_ = np.linalg.lstsq(Xc, y, rcond=None)
        pred = Xc @ w
        a = pred - pred.mean(); b = y - y.mean()
        r = float((a * b).sum() / (np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum()) + 1e-8))
        ccs[i] = r
    print(f"\n线性 d6→d12 每导联 CC（={len(Xf)//5000//1} 段合并，赛题口径）:")
    for name, c in zip(LEAD_NAMES, ccs):
        print(f"  {name}: {c:.4f}")
    print(f"\n** 全导联平均线性 CC: {ccs.mean():.4f} **   ← 数据可线性解释的信息上限（粗）")


if __name__ == "__main__":
    main()