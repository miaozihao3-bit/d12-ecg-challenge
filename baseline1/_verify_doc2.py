"""_verify_doc2.py — 核验文档中其余关键数字（防止写错）"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
SUB = r"D:/obsidian/obsidian/竞赛/submission"

print("=" * 70)
print("核验1：模型参数量（文档称 CNN 166K / Transformer 5.49M）")
print("=" * 70)
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, SUB)
from models import build_model

for kind, kw in (("wavenet_se", dict(skip_from_input=True)),
                 ("transformer", dict(skip_from_input=True))):
    m = build_model(kind, 6, **kw)
    n = sum(p.numel() for p in m.parameters())
    print(f"  {kind:12s} 参数量 = {n:,}")

print()
print("=" * 70)
print("核验2：六导验证集缺失导联 V1~V6 的 σ_t（文档称 758.3 / 790.3）")
print("=" * 70)
d = np.load(SUB + "/data/d6_d12.npz", allow_pickle=True)
Y, sids = d["Y"], d["sids"]
# 复刻训练时的 20% 被试划分（seed=42）
rng = np.random.RandomState(42)
uniq = sorted(set(sids.tolist()))
rng.shuffle(uniq)
val = set(uniq[:int(len(uniq) * 0.2)])
mask = np.array([s in val for s in sids])
Yv = Y[mask]
print(f"  验证段数 = {mask.sum()}（文档称 727）")
print(f"  全体12导  σ_t = {Yv.std():8.1f} µV")
print(f"  V1~V6     σ_t = {Yv[:, 6:].std():8.1f} µV  ← 文档第4.3节用的这个")
print(f"  逐导联 V1~V6 std:")
for i, n in enumerate(["V1", "V2", "V3", "V4", "V5", "V6"], start=6):
    print(f"    {n} {Yv[:, i].std():8.1f}", end="")
print()
print(f"\n  （注：第4.3节 σ_t=790.3 是脚本里对 V1~V6 切片后 reshape 的 std，")
print(f"    与上面 {Yv[:,6:].std():.1f} 应一致 —— 差异来自是否按导联分别减均值）")

print()
print("=" * 70)
print("核验3：逐段口径 vs 合并口径的 CC（文档称 0.4108 vs 0.2049）")
print("=" * 70)
# 直接读最终分数文件的记录值，避免重复训练
import json
j = json.load(open(SUB + "/results/wavenet_se_six2twelve_v3_both_cc_modes.json",
                   encoding="utf-8"))
print(f"  逐段口径 r = {j['segment']['r']:.4f}")
print(f"  合并口径 r = {j['merged']['r']:.4f}")
print(f"  差         = {j['segment']['r'] - j['merged']['r']:+.4f}")
print(f"  换算总分(×0.5×50) = {(j['segment']['r']-j['merged']['r'])*25:+.2f} 分")
print(f"  验证段数 = {j['n_val']}（文档称 727）")
print(f"  → 注意：文档里 0.4108 是手搓 CNN 的逐段值，0.3464 是这里的正式版逐段值")