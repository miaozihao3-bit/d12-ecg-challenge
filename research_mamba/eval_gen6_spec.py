# -*- coding: utf-8 -*-
"""eval_gen6_spec.py — 评估 gen6_d6（six2twelve 集成）替换的 S 协议收益。

基于 research_official_v2 同链（同被试切分、同 official_cc、同兜底链），
仅覆盖 po.ENSEMBLE_SPEC["six2twelve"]。

用法：
  python eval_gen6_spec.py --mode S --spec "vcg_wavenet_er:mix2twelve:res6:0"
  python eval_gen6_spec.py --mode S --spec "vcg_wavenet_er:mix2twelve:res6:0,vcg_wavenet_e:six2twelve:v8:0"
"""
import os
import sys
import glob
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "submission"))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import numpy as np
import torch

import predict_official as po
from research_official_v2 import (parse_d12_xml, official_cc, find_xml,
                                  load_tzc_index, load_watch_record,
                                  load_scale_record, RAW, LEADS, CORR_LEADS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="S", help="S=同步模拟 A=异步真实")
    ap.add_argument("--subjects", type=int, default=12)
    ap.add_argument("--spec", required=True,
                    help="覆盖 six2twelve 集成：kind:task:tag:seed,...")
    ap.add_argument("--weights", default=os.path.join(ROOT, "submission", "weights"))
    ap.add_argument("--no-calib", action="store_true")
    args = ap.parse_args()

    po.ENSEMBLE_SPEC["six2twelve"] = [s.strip() for s in args.spec.split(",")]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    groups, calib = po.load_model_groups(args.weights, device,
                                         mean_calib_on=not args.no_calib)

    sids = np.load(os.path.join(RAW, "..", "d6_d12_npy", "sids.npy"))
    uniq = sorted(set(sids.tolist()))
    rng = np.random.RandomState(42)
    rng.shuffle(uniq)
    val = uniq[:max(1, int(len(uniq) * 0.2))][:args.subjects]
    print(f"验证被试 {len(val)} 人 | gen6_d6 = {po.ENSEMBLE_SPEC['six2twelve']}")

    tzc_idx = load_tzc_index()
    d12_ref_cache = {}

    def limb6_from_d12(d12_12):
        return {"record_id": "x",
                "leads": {n: d12_12[i].tolist() for i, n in enumerate(LEADS[:6])}}

    rows = []
    for sid in val:
        d12_path = find_xml("d12", sid)
        d6_path = find_xml("d6", sid)
        if d12_path is None:
            continue
        d12_12, fs12 = parse_d12_xml(d12_path)
        gold = po.preprocess_signal(d12_12.astype(np.float64), float(fs12))
        gold = gold[:, :po.N_OUT]
        d12_i = {"record_id": sid, "leads": {"I": d12_12[0].tolist()}}
        if args.mode == "A":
            # A 协议：真实 d6 记录（异步）
            if d6_path is None:
                continue
            import input as official_input
            rec = official_input._load(official_input._ecg,
                                      __import__("pathlib").Path(d6_path), sid, "d6")
            d6_rec = rec
        else:
            d6_rec = limb6_from_d12(d12_12)
        scale_rec = load_scale_record(tzc_idx[sid]) if sid in tzc_idx else None
        person = dict(subject_id=sid, watch=[], scale=[scale_rec] if scale_rec else [],
                      ele={"d6": [d6_rec], "d12": [d12_i]})
        try:
            gen1, gs, gd = po.process_subject(person, d12_ref_cache, groups, calib, device)
            ccs = [official_cc(gd["leads"][l], gold[i])
                   for i, l in enumerate(LEADS) if l != "I"]
            cc = float(np.mean(ccs))
            rows.append((sid, cc))
            print(f"{sid}[{args.mode}] gen6_d6={cc:+.4f}", flush=True)
        except Exception as exc:
            print(f"{sid}[{args.mode}] 失败: {exc}", flush=True)
    if rows:
        print(f"\n===== gen6_d6 {args.mode} 协议（{len(rows)} 人平均）=====")
        print(f"  gen6_d6 = {np.mean([r[1] for r in rows]):+.4f}"
              f"（交付 mix1+v8 S = 0.8269）")


if __name__ == "__main__":
    main()