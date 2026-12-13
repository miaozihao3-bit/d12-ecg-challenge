"""_quantify_affine_impact.py — 量化 evaluate.py 仿射公式 bug 在【真实数据】上的影响

目的：判断这个 bug 是否值得修（影响多大），并给出修复前后的数字对照。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.abspath(os.path.join(HERE, "..", "submission"))
sys.path.insert(0, SUB)

from models import build_model          # noqa: E402

NPZ = os.path.join(SUB, "data", "d6_d12.npz")
W = os.path.join(SUB, "weights", "wavenet_se_six2twelve_v6_1.pt")
INPUT_SCALE = 1000.0
MISS = np.arange(6, 12)


def split(sids, frac=0.2, seed=42):
    rng = np.random.RandomState(seed)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    val = set(uniq[:max(1, int(len(uniq) * frac))])
    m = np.array([s in val for s in sids])
    return ~m, m


def affine_wrong(p, t):
    """evaluate.py 现状：缺去均值"""
    a = (p * t).sum(-1) / ((p * p).sum(-1) + 1e-8)
    b = t.mean(-1) - a * p.mean(-1)
    return a, b, np.sqrt(((t - (a[..., None] * p + b[..., None])) ** 2).mean())


def affine_right(p, t):
    """正确：先各自去均值"""
    pc = p - p.mean(-1, keepdims=True)
    tc = t - t.mean(-1, keepdims=True)
    a = (pc * tc).sum(-1) / ((pc ** 2).sum(-1) + 1e-12)
    b = t.mean(-1) - a * p.mean(-1)
    return a, b, np.sqrt(((t - (a[..., None] * p + b[..., None])) ** 2).mean())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = np.load(NPZ, allow_pickle=True)
    X, Y, sids = d["X6"], d["Y"], d["sids"]
    _, vm = split(sids)
    Xv, Yv = X[vm], Y[vm]
    print(f"验证段 {len(Xv)}（复刻 seed=42、按被试 20% 划分）")

    m = build_model("wavenet_se", 6, skip_from_input=True)
    m.load_state_dict(torch.load(W, weights_only=True))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m.to(dev).eval()
    Xt = torch.from_numpy(Xv.astype(np.float32) / INPUT_SCALE)
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xt), 16):
            with torch.autocast("cuda", enabled=(dev == "cuda")):
                preds.append(m(Xt[i:i + 16].to(dev)).float().cpu().numpy())
    yp = np.concatenate(preds).astype(np.float64)      # mV
    yt = (Yv / INPUT_SCALE).astype(np.float64)          # mV

    p_m, t_m = yp[:, MISS], yt[:, MISS]
    raw = float(np.sqrt(((p_m - t_m) ** 2).mean())) * 1000
    _, _, aff_w = affine_wrong(p_m, t_m)
    _, _, aff_r = affine_right(p_m, t_m)
    aff_w *= 1000
    aff_r *= 1000

    print()
    print("=" * 70)
    print("真实数据（六导 watch... 实为 six2twelve，V1~V6 缺失导联）")
    print("=" * 70)
    print(f"  原始 RMSE                = {raw:8.1f} µV")
    print(f"  仿射 RMSE（现状公式）    = {aff_w:8.1f} µV   降幅 {(1-aff_w/raw)*100:5.1f}%")
    print(f"  仿射 RMSE（去均值修正）  = {aff_r:8.1f} µV   降幅 {(1-aff_r/raw)*100:5.1f}%")
    print(f"  两公式差                 = {aff_w-aff_r:8.1f} µV  "
          f"（现状高估 {(aff_w/max(aff_r,1e-9)-1)*100:.2f}%）")

    # 均值量级（解释为什么会有差）
    print(f"\n  预测均值 |p̄| 平均 = {np.abs(p_m.mean(-1)).mean()*1000:.1f} µV")
    print(f"  真值均值 |t̄| 平均 = {np.abs(t_m.mean(-1)).mean()*1000:.1f} µV")
    print(f"  → 均值非零时，缺去均值会使斜率有偏（偏差 ∝ 均值/方差）")

    print()
    print("=" * 70)
    print("对照报告第181行引用的数字")
    print("=" * 70)
    print("  报告称『仿射对齐后 RMSE 可降至约 396 µV』")
    print(f"  现状公式算出 {aff_w:.0f} µV ／ 修正后 {aff_r:.0f} µV")


if __name__ == "__main__":
    main()