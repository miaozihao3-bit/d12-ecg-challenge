"""VCG集成评估：多seed模型平均后算逐段CC。"""
import os, sys, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from models import build_model, LEAD_NAMES
from train import load_task

def per_segment_cc(yp, yt):
    N, C, L = yp.shape
    ccs = np.zeros((N, C))
    for i in range(N):
        for c in range(C):
            a = yp[i, c].astype(np.float64)
            b = yt[i, c].astype(np.float64)
            a = a - a.mean(); b = b - b.mean()
            denom = np.sqrt((a**2).sum()) * np.sqrt((b**2).sum())
            ccs[i, c] = float((a*b).sum() / (denom + 1e-8))
    return ccs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--kind", default="vcg_wavenet_e")
    ap.add_argument("--tag", default="vcg1")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, Xva, Yva = load_task(args.task, seed=42)
    n_in = Xva.shape[1]
    seeds = [int(s) for s in args.seeds.split(",")]

    # 加载所有模型，平均预测
    preds = []
    for sd in seeds:
        p = os.path.join(os.path.dirname(__file__), "weights",
                         f"{args.kind}_{args.task}_{args.tag}_{sd}.pt")
        if not os.path.exists(p):
            print(f"缺权重 {p}，跳过 seed {sd}")
            continue
        m = build_model(args.kind, n_in)
        m.load_state_dict(torch.load(p, weights_only=True))
        m.to(device).eval()
        yp_list = []
        with torch.no_grad():
            for i in range(0, len(Xva), args.batch):
                with torch.autocast("cuda"):
                    yp_list.append(m(Xva[i:i+args.batch].to(device)).float().cpu())
        preds.append(torch.cat(yp_list, dim=0).numpy())
        print(f"seed {sd} 加载完成")

    yp = np.mean(preds, axis=0)  # 模型平均
    yt = Yva.numpy()

    ccs = per_segment_cc(yp, yt)
    r = ccs.mean()
    limb = ccs[:, :6].mean()
    chest = ccs[:, 6:].mean()

    print(f"\n=== {args.kind} {args.task} {args.tag} 集成(seeds={seeds}) ===")
    print(f"验证段: {len(Xva)}")
    print(f"逐段口径 r={r:.4f}  肢体={limb:.4f}  胸导={chest:.4f}")
    print("每导联逐段CC:")
    for n, c in zip(LEAD_NAMES, ccs.mean(0)):
        print(f"  {n}: {c:.4f}")

if __name__ == "__main__":
    main()
