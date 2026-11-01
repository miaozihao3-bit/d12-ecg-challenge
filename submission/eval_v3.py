"""eval_v3.py — 通用评估：WaveNet-E / Transformer 单模型 + 跨模型集成

用法：
  python eval_v3.py --task watch2twelve --tag v3
  python eval_v3.py --task six2twelve --tag v3
"""
import os, sys, argparse, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train import load_task, cc_rmse_report, INPUT_SCALE
from models import build_model, LEAD_NAMES

WEIGHTS = os.path.join(os.path.dirname(__file__), "weights")
RESULTS = os.path.join(os.path.dirname(__file__), "results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def predict(task, kind, seed, tag, Xva):
    """加载模型并预测。kind: wavenet_e | transformer"""
    n_in = Xva.shape[1]
    if kind == "transformer":
        m = build_model(kind, n_in, hidden=128, d_model=256, nhead=8,
                        num_layers=6, downsample=10,
                        skip_from_input=(task in ("six2twelve", "tzc2twelve")))
    else:
        m = build_model(kind, n_in, hidden=128, n_layers=12,
                        skip_from_input=(task in ("six2twelve", "tzc2twelve")))
    p = os.path.join(WEIGHTS, f"{kind}_{task}_{tag}_{seed}.pt")
    if not os.path.exists(p):
        print(f"  [跳过] 权重不存在: {os.path.basename(p)}")
        return None
    print(f"  加载 {os.path.basename(p)}")
    m.load_state_dict(torch.load(p, weights_only=True))
    m.to(DEVICE).eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xva), 32):
            with torch.autocast("cuda"):
                preds.append(m(Xva[i:i + 32].to(DEVICE)).float().cpu().numpy())
    return np.concatenate(preds, 0)


def report(name, yp, yt, task):
    r, ccs, rmse_m, bonus = cc_rmse_report(yp, yt, task)
    print(f"  {name}: r={r:.4f} 肢体={ccs[:6].mean():.4f} 胸导={ccs[6:].mean():.4f} "
          f"RMSE缺={rmse_m:.1f}µV 加分={bonus:.2f}")
    return r, ccs, rmse_m, bonus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["watch2twelve", "six2twelve", "single2twelve", "tzc2twelve"])
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--kinds", nargs="+", default=["wavenet_se", "wavenet_e", "transformer"],
                    help="模型种类列表，跨模型集成")
    args = ap.parse_args()

    Xtr, Ytr, Xva, Yva = load_task(args.task, seed=42)
    print(f"任务 {args.task} | 验证 {len(Xva)} 段 | 设备 {DEVICE} | tag {args.tag}")
    yt = Yva.numpy()

    all_preds = {}  # (kind, seed) -> yp

    # 单模型评估
    for kind in args.kinds:
        for seed in args.seeds:
            yp = predict(args.task, kind, seed, args.tag, Xva)
            if yp is not None:
                all_preds[(kind, seed)] = yp
                report(f"{kind}_seed{seed}", yp, yt, args.task)

    if not all_preds:
        print("没有可用模型，退出")
        return

    # 同模型多seed集成
    for kind in args.kinds:
        seeds_avail = [s for s in args.seeds if (kind, s) in all_preds]
        if len(seeds_avail) >= 2:
            yp_ens = np.mean([all_preds[(kind, s)] for s in seeds_avail], axis=0)
            report(f"{kind}_集成({len(seeds_avail)}模型)", yp_ens, yt, args.task)

    # 跨模型集成（所有可用模型取平均）
    if len(all_preds) >= 2:
        yp_cross = np.mean(list(all_preds.values()), axis=0)
        r, ccs, rmse_m, bonus = report(f"跨模型集成({len(all_preds)}模型)", yp_cross, yt, args.task)
        print(f"\n每导联 CC (跨模型集成):")
        for name, cc in zip(LEAD_NAMES, ccs):
            print(f"  {name}: {cc:.4f}")

        # 保存结果
        result = {
            "task": args.task, "tag": args.tag, "n_val": len(Xva),
            "n_models": len(all_preds),
            "models": [f"{k}_seed{s}" for (k, s) in all_preds.keys()],
            "cross_ensemble_r": float(r),
            "cross_ensemble_ccs": ccs.tolist(),
            "cross_ensemble_rmse_miss": float(rmse_m),
            "cross_ensemble_bonus": float(bonus),
            "per_model": {},
        }
        for (kind, seed), yp in all_preds.items():
            r_i, ccs_i, rmse_i, bonus_i = cc_rmse_report(yp, yt, args.task)
            result["per_model"][f"{kind}_seed{seed}"] = {
                "r": float(r_i), "rmse_miss": float(rmse_i), "bonus": float(bonus_i)}
        out = os.path.join(RESULTS, f"{args.task}_ensemble_{args.tag}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存: {out}")


if __name__ == "__main__":
    main()
