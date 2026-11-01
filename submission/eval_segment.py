"""逐段口径评估：加载模型权重，在验证集上算逐段CC，和全局口径对比。"""
import os, sys, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from models import build_model, LEAD_NAMES
from train import load_task, INPUT_SCALE

def per_segment_cc(yp, yt):
    """逐段逐导联CC，返回 (N, 12) 的CC矩阵。"""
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
    ap.add_argument("--kind", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, Xva, Yva = load_task(args.task, seed=42)
    n_in = Xva.shape[1]

    model = build_model(args.kind, n_in)
    weight_path = os.path.join(os.path.dirname(__file__), "weights",
                               f"{args.kind}_{args.task}_{args.tag}_{args.seed}.pt")
    model.load_state_dict(torch.load(weight_path, weights_only=True))
    model.to(device).eval()

    yp_list = []
    with torch.no_grad():
        for i in range(0, len(Xva), args.batch):
            with torch.autocast("cuda"):
                yp_list.append(model(Xva[i:i+args.batch].to(device)).float().cpu())
    yp = torch.cat(yp_list, dim=0).numpy()
    yt = Yva.numpy()

    # 逐段口径
    ccs_seg = per_segment_cc(yp, yt)  # (N, 12)
    r_seg = ccs_seg.mean()
    limb_seg = ccs_seg[:, :6].mean()
    chest_seg = ccs_seg[:, 6:].mean()

    # 全局口径
    ccs_global = np.zeros(12)
    for c in range(12):
        a = yp[:, c].reshape(-1); b = yt[:, c].reshape(-1)
        a = a - a.mean(); b = b - b.mean()
        ccs_global[c] = (a*b).sum() / (np.sqrt((a**2).sum()) * np.sqrt((b**2).sum()) + 1e-8)
    r_global = ccs_global.mean()

    print(f"=== {args.kind} {args.task} {args.tag} seed{args.seed} ===")
    print(f"验证段: {len(Xva)}")
    print(f"逐段口径 r={r_seg:.4f}  肢体={limb_seg:.4f}  胸导={chest_seg:.4f}")
    print(f"全局口径 r={r_global:.4f}  肢体={ccs_global[:6].mean():.4f}  胸导={ccs_global[6:].mean():.4f}")
    print()
    print("每导联逐段CC:")
    for n, c in zip(LEAD_NAMES, ccs_seg.mean(0)):
        print(f"  {n}: {c:.4f}")
    print()
    print("每导联全局CC:")
    for n, c in zip(LEAD_NAMES, ccs_global):
        print(f"  {n}: {c:.4f}")

if __name__ == "__main__":
    main()
