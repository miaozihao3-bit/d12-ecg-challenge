"""_explore.py — 事实核查：两个数据集文件里到底装了什么？

用途：定位「验证集从哪来」这个事实问题。
这不是你要学的核心代码，只是把数据结构打印出来看清楚。
"""
import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

PATHS = [
    r"D:/obsidian/obsidian/竞赛/fromscratch/data/d6_d12.npz",
    r"D:/obsidian/obsidian/竞赛/submission/data/d6_d12.npz",
]

for p in PATHS:
    print("=" * 72)
    print(p)
    print("=" * 72)
    d = np.load(p, allow_pickle=True)
    for k in d.files:
        arr = d[k]
        print(f"  {k:8s} shape={str(arr.shape):22s} dtype={arr.dtype}")
    # sids 是划分验证集的关键：每段属于哪个被试
    if "sids" in d.files:
        sids = d["sids"]
        uniq = sorted(set(sids.tolist()))
        print(f"  -> sids: {len(uniq)} 个被试, 覆盖 {sids[0]} ~ {sids[-1]}")
        print(f"  -> 前5个被试: {uniq[:5]}")
    print()