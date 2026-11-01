"""evaluate.py — 官方口径评估 + 集成

用法：
  python evaluate.py                     # 评估全部权重 + 集成，写 results/final_scores.json
  python evaluate.py --tag v2            # 指定权重标签（默认 v2）
"""
import os
import sys
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from models import build_model, LEAD_NAMES
from train import load_task, cc_rmse_report, per_lead_cc_global

HERE = os.path.dirname(__file__)
WEIGHTS = os.path.join(HERE, "weights")
RESULTS = os.path.join(HERE, "results")


def affine_rmse_missing(yp, yt, task):
    """缺失导联的'仿射对齐 RMSE'（每段每导联最优 a·yp+b 对齐后取 RMSE）。

    用于报告讨论：分离'幅度/基线可校正误差'与'形态/相位不可校正误差'。
    返回 (raw_rmse, affine_rmse, affine_ratio)。
    """
    miss = np.arange(6, 12) if task in ("six2twelve", "tzc2twelve") else np.arange(1, 12)
    B, C, L = yp.shape
    yp_m = yp[:, miss]
    yt_m = yt[:, miss]
    raw = float(np.sqrt(((yp_m - yt_m) ** 2).mean()))
    # 每段每导联最优仿射对齐；返回 µV 单位（与原始 RMSE 一致）
    # ⚠️ 最优斜率必须【先各自去均值】：a* = Σ(p-p̄)(t-t̄) / Σ(p-p̄)²。
    #    若省略去均值，当信号均值非零时（ECG 典型均值数百 µV）斜率会有偏，
    #    导致 affine_rmse 被高估 —— 真实数据上实测高估约 48%。
    #    自检：构造 t=2p+3（完全线性），正确实现残差应为 0。
    pc = yp_m - yp_m.mean(-1, keepdims=True)
    tc = yt_m - yt_m.mean(-1, keepdims=True)
    a = (pc * tc).sum(-1) / ((pc ** 2).sum(-1) + 1e-8)
    b = yt_m.mean(-1) - a * yp_m.mean(-1)
    res = yt_m - (a[..., None] * yp_m + b[..., None])
    aff = float(np.sqrt((res ** 2).mean())) * 1000.0   # mV → µV
    raw = raw * 1000.0
    return raw, aff, aff / (raw + 1e-8)


def evaluate_ckpt(task, kind, seed, tag="v2"):
    """加载权重 → 验证集赛题口径评估。返回 dict。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, Ytr, Xva, Yva = load_task(task, seed=42)
    n_in = Xva.shape[1]
    m = build_model(kind, n_in, skip_from_input=(task in ("six2twelve", "tzc2twelve")))
    p = os.path.join(WEIGHTS, f"{kind}_{task}_{tag}_{seed}.pt")
    if not os.path.exists(p):
        return None
    m.load_state_dict(torch.load(p, weights_only=True))
    m.to(device).eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xva), 32):
            with torch.autocast("cuda"):
                preds.append(m(Xva[i:i + 32].to(device)).float().cpu().numpy())
    yp = np.concatenate(preds, 0)
    r, ccs, rmse_m, bonus = cc_rmse_report(yp, Yva.numpy(), task)
    raw, aff, ratio = affine_rmse_missing(yp, Yva.numpy(), task)
    return {"task": task, "kind": kind, "seed": seed, "r": r, "ccs": ccs,
            "rmse_miss": rmse_m, "bonus": bonus, "affine_rmse_miss": aff,
            "yp": yp, "yt": Yva.numpy()}


def ensemble(task, ckpt_list, tag="v2"):
    """多模型输出平均后评估"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, Ytr, Xva, Yva = load_task(task, seed=42)
    n_in = Xva.shape[1]
    all_pred = []
    for kind, seed in ckpt_list:
        m = build_model(kind, n_in, skip_from_input=(task in ("six2twelve", "tzc2twelve")))
        p = os.path.join(WEIGHTS, f"{kind}_{task}_{tag}_{seed}.pt")
        m.load_state_dict(torch.load(p, weights_only=True))
        m.to(device).eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(Xva), 32):
                with torch.autocast("cuda"):
                    preds.append(m(Xva[i:i + 32].to(device)).float().cpu().numpy())
        all_pred.append(np.concatenate(preds, 0))
    yp = np.mean(all_pred, 0)
    r, ccs, rmse_m, bonus = cc_rmse_report(yp, Yva.numpy(), task)
    raw, aff, ratio = affine_rmse_missing(yp, Yva.numpy(), task)
    return {"r": r, "ccs": ccs, "rmse_miss": rmse_m, "bonus": bonus,
            "affine_rmse_miss": aff}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()
    tag = args.tag
    os.makedirs(RESULTS, exist_ok=True)
    candidates = [
        ("six2twelve", "wavenet_se", 0), ("six2twelve", "wavenet_se", 1),
        ("six2twelve", "wavenet_e", 0), ("six2twelve", "wavenet", 0),
        ("single2twelve", "wavenet_e", 0), ("single2twelve", "wavenet_e", 1),
        ("tzc2twelve", "wavenet_se", 0),
    ]
    results = {}
    for task, kind, seed in candidates:
        d = evaluate_ckpt(task, kind, seed, tag=tag)
        if d:
            results[f"{kind}_{task}_{seed}"] = d
            print(f"{kind}_{task}_{seed}: r={d['r']:.4f} RMSE缺={d['rmse_miss']:.1f} "
                  f"加分={d['bonus']:.2f} 仿射RMSE缺={d['affine_rmse_miss']:.1f}")

    # 集成组合
    ens_r1 = ensemble("single2twelve", [("wavenet_e", 0), ("wavenet_e", 1)], tag=tag)
    ens_r2 = ensemble("six2twelve", [("wavenet_se", 0), ("wavenet_se", 1)], tag=tag)
    ens_r2b = ensemble("six2twelve", [("wavenet_se", 0), ("wavenet_se", 1),
                                      ("wavenet_e", 0), ("wavenet", 0)], tag=tag)
    print(f"\n集成 r1(单导,2模型) = {ens_r1['r']:.4f}  加分={ens_r1['bonus']:.2f}  "
          f"仿射RMSE缺={ens_r1['affine_rmse_miss']:.1f}")
    print(f"集成 r2(六导,2模型) = {ens_r2['r']:.4f}  加分={ens_r2['bonus']:.2f}  "
          f"仿射RMSE缺={ens_r2['affine_rmse_miss']:.1f}")
    print(f"集成 r2(六导,4模型) = {ens_r2b['r']:.4f}  加分={ens_r2b['bonus']:.2f}")

    total2 = 0.5 * ens_r1["r"] + 0.5 * ens_r2["r"]
    total2b = 0.5 * ens_r1["r"] + 0.5 * ens_r2b["r"]
    print(f"\n最终方案A（2+2集成）总分(不含加分) = {total2:.4f}")
    print(f"最终方案B（2+4集成）总分(不含加分) = {total2b:.4f}")

    report = {
        "single_models": {k: {"r": v["r"], "rmse_miss": v["rmse_miss"], "bonus": v["bonus"],
                              "affine_rmse_miss": v["affine_rmse_miss"],
                              "ccs": v["ccs"].round(4).tolist()} for k, v in results.items()
                          if v["task"] == "single2twelve"},
        "six_models": {k: {"r": v["r"], "rmse_miss": v["rmse_miss"], "bonus": v["bonus"],
                           "affine_rmse_miss": v["affine_rmse_miss"],
                           "ccs": v["ccs"].round(4).tolist()} for k, v in results.items()
                       if v["task"] == "six2twelve"},
        "tzc_model": {k: {"r": v["r"], "rmse_miss": v["rmse_miss"], "bonus": v["bonus"],
                          "affine_rmse_miss": v["affine_rmse_miss"],
                          "ccs": v["ccs"].round(4).tolist()} for k, v in results.items()
                      if v["task"] == "tzc2twelve"},
        "ensemble_r1": {"r": ens_r1["r"], "bonus": ens_r1["bonus"],
                        "rmse_miss": ens_r1["rmse_miss"],
                        "affine_rmse_miss": ens_r1["affine_rmse_miss"],
                        "ccs": ens_r1["ccs"].round(4).tolist()},
        "ensemble_r2": {"r": ens_r2["r"], "bonus": ens_r2["bonus"],
                        "rmse_miss": ens_r2["rmse_miss"],
                        "affine_rmse_miss": ens_r2["affine_rmse_miss"],
                        "ccs": ens_r2["ccs"].round(4).tolist()},
        "ensemble_r2_4model": {"r": ens_r2b["r"], "bonus": ens_r2b["bonus"]},
        "total_2_2": total2, "total_2_4": total2b,
        "leads": LEAD_NAMES,
    }
    with open(os.path.join(RESULTS, "final_scores.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("已写 results/final_scores.json")


if __name__ == "__main__":
    main()

