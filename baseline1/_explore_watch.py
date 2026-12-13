"""_explore_watch.py — 事实核查：为什么手表任务 RMSE=93.68µV，六导却是 746µV？

疑点：两者都是「预测 vs 真实12导联」的 RMSE，凭什么差 8 倍？
      如果手表任务真能拿到 7.47/10 分（六导只有 0.94），
      那优化优先级要彻底重排 —— 必须查清。

核查三个层面：
  1. 两个数据集 npz 里到底存了什么（形状/尺度）
  2. 输入和标签的幅值量级（µV）
  3. RMSE 计算时用的「缺失导联」集合是否不同
"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

SIX = r"D:/obsidian/obsidian/竞赛/submission/data/d6_d12.npz"
WATCH = r"D:/obsidian/obsidian/竞赛/submission/data/watch_d12.npz"

for name, p in (("六导 d6_d12", SIX), ("手表 watch_d12", WATCH)):
    print("=" * 72)
    print(f"{name}   {p}")
    print("=" * 72)
    d = np.load(p, allow_pickle=True)
    for k in d.files:
        a = d[k]
        if a.ndim >= 2 and a.dtype.kind == "f":
            print(f"  {k:6s} shape={str(a.shape):22s} "
                  f"范围[{a.min():9.1f}, {a.max():9.1f}] std={a.std():8.1f}")
        else:
            print(f"  {k:6s} shape={str(a.shape):22s} dtype={a.dtype}")

    # 关键：输入 和 标签 的幅值对比
    X = d["X"] if "X" in d.files else d["X1"] if "X1" in d.files else d["X6"]
    Y = d["Y"]
    print(f"\n  输入 X 的 std = {X.std():8.1f} µV    （输入幅值量级）")
    print(f"  标签 Y 的 std = {Y.std():8.1f} µV    （标签幅值量级）")
    print(f"  → 输入/标签 幅值比 = {X.std()/Y.std():.4f}")

    # 逐导联标签的 std（看胸导和肢体导差多少）
    print(f"\n  标签各导联 std（µV）:")
    names = ["I", "II", "III", "aVR", "aVL", "aVF",
             "V1", "V2", "V3", "V4", "V5", "V6"]
    for i, n in enumerate(names):
        print(f"    {n:4s} {Y[:, i].std():8.1f}", end="")
        if i % 4 == 3:
            print()
    print()
    print()