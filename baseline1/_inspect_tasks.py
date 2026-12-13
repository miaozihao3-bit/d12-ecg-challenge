"""_inspect_tasks.py — 摸清单导任务的训练路径：数据在哪、键是什么、形状多大"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.abspath(os.path.join(HERE, "..", "submission"))
SCRATCH = os.path.abspath(os.path.join(HERE, "..", "fromscratch"))
sys.stdout.reconfigure(encoding="utf-8")


def show(path):
    print(f"--- {path}")
    if not os.path.exists(path):
        print("    (不存在)")
        return
    d = np.load(path, allow_pickle=True)
    for k in d.files:
        a = d[k]
        print(f"    {k:12s} shape={str(a.shape):20s} dtype={a.dtype}")
    # 段数一致性检查
    if "X1" in d.files and "X6" in d.files:
        print(f"    X1 段数 == X6 段数 ? {d['X1'].shape[0] == d['X6'].shape[0]}")


for p in [os.path.join(SUB, "data", "d6_d12.npz"),
          os.path.join(SUB, "data", "watch_d12.npz"),
          os.path.join(SCRATCH, "data", "d6_d12.npz")]:
    show(p)

print()
print("=== submission/train.py 的任务分发 ===")
train_py = os.path.join(SUB, "train.py")
if os.path.exists(train_py):
    for i, line in enumerate(open(train_py, encoding="utf-8"), 1):
        s = line.rstrip("\n")
        if any(w in s for w in ["task", "watch", "one2twelve", "six2twelve", "TASKS",
                                "load_task", "n_leads", "add_argument"]):
            print(f"  {i:4d}: {s[:110]}")