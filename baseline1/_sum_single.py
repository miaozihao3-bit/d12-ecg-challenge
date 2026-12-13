"""_sum_single.py — 汇总单导任务四个 loss 配置的 3-seed 结果与净收益

净收益 = 准确性增益 + 加分变化
  准确性 50 分制 = 50 × 0.5 × Δr
  加分 10 分制
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "fromscratch", "out"))
sys.stdout.reconfigure(encoding="utf-8")

CFGS = ["full", "cc_var", "cc_mse", "cc_only"]


def best_of(path):
    """返回 (r, rmse, bonus)。旧日志用 '保存最佳' 行。"""
    if not os.path.exists(path):
        return None
    rs = []
    for line in open(path, encoding="utf-8"):
        if "保存最佳" in line:
            m = re.search(r"val_r\s+([\d.]+)\s+rmse\s+([\d.]+)", line)
            b = re.search(r"加分\s+([\d.]+)", line)
            if m:
                rs.append((float(m.group(1)), float(m.group(2)),
                           float(b.group(1)) if b else float("nan")))
    return rs[-1] if rs else None


def collect(task, cfg, seeds):
    vals = [best_of(os.path.join(OUT, f"ss_{task}_{cfg}_{s}.log")) for s in seeds]
    vals = [v for v in vals if v]
    if not vals:
        return None
    a = np.array(vals)
    return a[:, 0].mean(), a[:, 0].std(), a[:, 1].mean(), a[:, 2].mean()


for task in ["single2twelve", "six2twelve"]:
    seeds = [1, 2] if task == "six2twelve" else [0, 1, 2]
    # 六导 seed0 用的是 abl_* 命名，单独补进来
    print(f"===== {task} =====")
    base = None
    rows = []
    for cfg in CFGS:
        st = collect(task, cfg, seeds)
        if st is None:
            continue
        r, rs, rmse, bo = st
        extra = os.path.join(OUT, f"abl_{cfg.replace('_','')}.log")
        if task == "six2twelve" and os.path.exists(extra):
            v = best_of(extra)
            if v:
                r, rs, rmse, bo = (r + v[0]) / 2, np.nan, (rmse + v[1]) / 2, (bo + v[2]) / 2
        if cfg == "full":
            base = (r, bo)
        rows.append((cfg, r, rs, rmse, bo))

    if base is None:
        continue
    print(f"  {'配置':10s} {'r':>9s} {'seed std':>9s} {'RMSE':>9s} {'加分':>6s} {'净收益':>8s}")
    print("  " + "-" * 58)
    for cfg, r, rs, rmse, bo in rows:
        if cfg == "full":
            net = "  (基准)"
        else:
            dr = r - base[0]
            dbo = bo - base[1]
            net = f"{50 * 0.5 * dr + dbo:+.2f}"
        rss = f"{rs:.4f}" if np.isfinite(rs) else "   -"
        print(f"  {cfg:10s} {r:9.4f} {rss:>9s} {rmse:9.1f} {bo:6.2f} {net:>8s}")
    print()
