"""_verify_doc_v7.py — 核验「结论与改进方向.md」的关键数字与 final_scores.json 一致"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.stdout.reconfigure(encoding="utf-8")

js = json.load(open(os.path.join(ROOT, "submission", "results", "final_scores.json"),
                    encoding="utf-8"))
doc = open(os.path.join(ROOT, "_结论与改进方向.md"), encoding="utf-8").read()

expect = [
    ("r1_global", js["final"]["r1_global"], "0.2471"),
    ("r2_global", js["final"]["r2_global"], "0.2395"),
    ("total_global", js["final"]["total_global"], "0.2433"),
    ("rmse_bonus_r2", js["final"]["rmse_bonus_r2"], "0.73"),
]

allok = True
for name, val, want in expect:
    ok_json = abs(float(val) - float(want)) < 1e-9
    ok_doc = want in doc
    ok = ok_json and ok_doc
    allok &= ok
    print(f"  {name:16s} json={val:<8} 文档含 {want}? {ok_doc}   {'OK' if ok else 'CHECK'}")

# 交叉核验：方案描述里的 tag 映射应与 predict.py 一致
pred = open(os.path.join(ROOT, "submission", "predict.py"), encoding="utf-8").read()
for pair in ['("six2twelve", "wavenet_se"): "v7"',
             '("watch2twelve", "wavenet_e"): "v7"',
             '("watch2twelve", "transformer"): "v6"']:
    hit = pair in pred
    allok &= hit
    print(f"  predict.py 含 {pair[:46]:48s} {'OK' if hit else 'CHECK'}")

# 提交包权重齐全性（文档 §6.2 的第 ① 项）
need = ["wavenet_se_six2twelve_v7_0.pt", "wavenet_se_six2twelve_v7_1.pt",
        "wavenet_e_watch2twelve_v7_0.pt", "wavenet_e_watch2twelve_v7_1.pt",
        "transformer_watch2twelve_v6_0.pt", "transformer_watch2twelve_v6_1.pt"]
wdir = os.path.join(ROOT, "竞赛提交包_赛题一", "weights")
for n in need:
    hit = os.path.exists(os.path.join(wdir, n))
    allok &= hit
    print(f"  提交包权重 {n:36s} {'OK' if hit else 'MISSING'}")

print()
print("文档行数:", doc.count("\n") + 1, "| 字节:", len(doc.encode("utf-8")))
print("总体:", "✅ 全部一致" if allok else "❌ 存在不一致")
