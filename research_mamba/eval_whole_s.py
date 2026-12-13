# -*- coding: utf-8 -*-
"""eval_whole_s.py — 整段模型 S 协议评估（桥接现实分数）。

对 S 协议 12 验证被试（同 research_official_v2 --subjects 12）：
  d12 XML → 官方预处理 → 60000 点 → 整段模型单次前向 → 12 导
  → official_cc vs 金标准（gen1 口径）→ 平均

对照：交付版 v15 S 协议 gen1=0.7877 / score=0.7948。
用法：
  python eval_whole_s.py --kind wavenet --win 20000 --tag wn_w20 --seed 0
"""
import os
import sys
import glob
import argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SUB = os.path.join(ROOT, "submission")
sys.path.insert(0, SUB)
sys.path.insert(0, ROOT)

from train import INPUT_SCALE, WEIGHTS
from s4d import VCGS4D
from models import build_model
from preprocess import preprocess_signal
from research_official_v2 import parse_d12_xml, official_cc, find_xml
from output import LEADS

RAW = os.path.join(ROOT, "submission", "data", "raw")
CORR_LEADS = tuple(l for l in LEADS if l != "I")
N_OUT = 60000


def make_model(kind, n_in):
    if kind == "s4d":
        return VCGS4D(n_in, d=128, n_layers=12)
    if kind == "wavenet":
        return build_model("vcg_wavenet_e", n_in, hidden=128, n_layers=12)
    if kind == "wavenet_res":
        return build_model("vcg_wavenet_er", n_in, hidden=128, n_layers=12)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["s4d", "wavenet", "wavenet_res"],
                    required=True)
    ap.add_argument("--win", type=int, default=5000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wpath", default="",
                    help="直接指定权重路径（覆盖 vcg_{kind}_win{win}_{tag}_{seed}.pt 命名）")
    args = ap.parse_args()

    # S 协议验证被试（research_official_v2 同款：seed42 前 12 人）
    d6sids = np.load(os.path.join(RAW, "..", "d6_d12_npy", "sids.npy"))
    uniq = sorted(set(d6sids.tolist()))
    rng = np.random.RandomState(42)
    rng.shuffle(uniq)
    val = uniq[:max(1, int(len(uniq) * 0.2))][:12]
    print(f"S 协议验证 {len(val)} 人")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model(args.kind, 1).to(device)
    wf = (args.wpath if args.wpath else
          os.path.join(WEIGHTS, f"vcg_{args.kind}_win{args.win}_{args.tag}_{args.seed}.pt"))
    assert os.path.exists(wf), f"缺权重 {wf}"
    model.load_state_dict(torch.load(wf, weights_only=True, map_location="cpu"))
    model.eval()

    ccs_all = []
    done = 0
    for sid in val:
        p = find_xml("d12", sid)
        if p is None:
            print(f"  {sid} 无 d12 XML，跳过")
            continue
        d12, fs = parse_d12_xml(p)
        gold = preprocess_signal(d12.astype(np.float64), float(fs))
        if gold.shape[1] < N_OUT:
            print(f"  {sid} 过短，跳过")
            continue
        gold = gold[:, :N_OUT]
        x = torch.from_numpy(
            gold[0:1].astype(np.float32)) / INPUT_SCALE          # I 导
        with torch.no_grad():
            pred = model(x[None].to(device)).float().cpu().numpy()[0]  # (12,60000)
        pred = pred * INPUT_SCALE
        ccs = [official_cc(pred[i], gold[i]) for i in range(12) if LEADS[i] != "I"]
        cc = float(np.mean(ccs))
        ccs_all.append(cc)
        print(f"  {sid} gen1 整段={cc:+.4f}", flush=True)
        done += 1
    if done:
        print(f"\n===== 整段模型 S 协议（{done} 人平均）=====")
        print(f"  gen1 = {np.mean(ccs_all):+.4f}（交付 v15 S 协议 gen1=0.7877 / "
              f"score=0.7948）")


if __name__ == "__main__":
    main()
