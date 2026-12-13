"""_mix_ensemble.py — 单导混合集成对比：v7 wavenet_e + v6 transformer

背景：cc_only 让 wavenet_e 大涨（0.1965→0.2321）、却让 transformer 大跌（0.2296→0.1954）。
      故单导集成应「各取所长」：wavenet_e 用 v7，transformer 用 v6。

对比四组：
  ① v6 四模型（现状基线）
  ② v7 四模型（同源新 loss，已知变差）
  ③ 混合：v7 wavenet_e ×2 + v6 transformer ×2
  ④ v7 wavenet_e ×2（仅 wavenet_e）
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.abspath(os.path.join(HERE, "..", "submission"))
sys.path.insert(0, SUB)
sys.stdout.reconfigure(encoding="utf-8")

from eval_v3 import predict, report          # noqa: E402
from train import load_task, cc_rmse_report  # noqa: E402

TASK = "watch2twelve"


def main():
    _Xtr, _Ytr, Xva, Yva = load_task(TASK, seed=42)
    yt = Yva.numpy()
    print(f"任务 {TASK} | 验证 {len(Xva)} 段")
    print()

    cache: dict[tuple[str, int, str], np.ndarray | None] = {}

    def get(kind, seed, tag):
        key = (kind, seed, tag)
        if key not in cache:
            print(f"[{tag}] {kind} seed{seed}")
            cache[key] = predict(TASK, kind, seed, tag, Xva)
        return cache[key]

    def ens(name, specs):
        ps = [get(k, s, t) for k, s, t in specs]
        ps = [p for p in ps if p is not None]
        if not ps:
            print(f"  {name}: 无可用模型")
            return None
        return (name, np.mean(ps, 0))

    groups = [
        ("① v6 四模型（基线）", [("wavenet_e", 0, "v6"), ("wavenet_e", 1, "v6"),
                                 ("transformer", 0, "v6"), ("transformer", 1, "v6")]),
        ("② v7 四模型", [("wavenet_e", 0, "v7"), ("wavenet_e", 1, "v7"),
                         ("transformer", 0, "v7"), ("transformer", 1, "v7")]),
        ("③ 混合 v7wE+v6tf", [("wavenet_e", 0, "v7"), ("wavenet_e", 1, "v7"),
                              ("transformer", 0, "v6"), ("transformer", 1, "v6")]),
        ("④ v7 wavenet_e ×2", [("wavenet_e", 0, "v7"), ("wavenet_e", 1, "v7")]),
        ("⑤ 混合(仅v7wE0+v6tf0/1)", [("wavenet_e", 0, "v7"),
                                    ("transformer", 0, "v6"), ("transformer", 1, "v6")]),
    ]

    print("=" * 72)
    rows = []
    for name, specs in groups:
        got = ens(name, specs)
        if got is None:
            continue
        nm, yp = got
        r, ccs, rmse_m, bonus = report(nm, yp, yt, TASK)
        rows.append((nm, r, ccs[:6].mean(), ccs[6:].mean(), rmse_m, bonus))

    print()
    print("=" * 72)
    print(f"{'集成':26s} {'r':>8s} {'肢体':>7s} {'胸导':>7s} {'RMSE缺':>9s}")
    print("-" * 72)
    for nm, r, lb, ch, rmse_m, _bo in rows:
        print(f"{nm:26s} {r:8.4f} {lb:7.4f} {ch:7.4f} {rmse_m:9.1f}")

    base = next((r for nm, r, *_ in rows if nm.startswith("①")), None)
    print()
    print("=" * 72)
    print("对比基线（① v6 四模型）—— 单导无 RMSE 加分，故只看 Δr 的准确性增益")
    print("=" * 72)
    for nm, r, *_ in rows:
        if base is not None:
            print(f"  {nm:26s} Δr = {r - base:+.4f}   准确性 = {50 * 0.5 * (r - base):+.3f} 分")

    # 每导联 CC（供 final_scores.json 记录）
    print()
    print("=" * 72)
    print("每导联 CC")
    print("=" * 72)
    lead_names = ["I", "II", "III", "aVR", "aVL", "aVF",
                  "V1", "V2", "V3", "V4", "V5", "V6"]
    for nm, specs in groups:
        got = ens(nm, specs)
        if got is None:
            continue
        _nm, yp = got
        _r, ccs, _rmse, _bo = cc_rmse_report(yp, yt, TASK)
        vals = ", ".join(f"{n}: {c:.4f}" for n, c in zip(lead_names, ccs))
        print(f"  {nm}")
        print(f"    [{vals}]")


if __name__ == "__main__":
    main()