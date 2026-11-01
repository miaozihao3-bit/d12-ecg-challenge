"""eval_ensemble.py — 混合集成评估（VCGWaveNetE + VCGTransformer）

用法：
  python eval_ensemble.py --task watch2twelve   # 单导
  python eval_ensemble.py --task six2twelve     # 六导
  python eval_ensemble.py --task six2twelve --seeds 0  # 只用seed0（3模型集成）
"""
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
    ap.add_argument("--task", choices=["watch2twelve", "six2twelve"], default="six2twelve")
    ap.add_argument("--tag", default="vcg1")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1], help="VCGWaveNetE的seed列表")
    ap.add_argument("--tf-seeds", type=int, nargs="+", default=[0], help="VCGTransformer的seed列表（默认只用seed0，因seed1偏弱）")
    ap.add_argument("--no-transformer", action="store_true", help="只用VCGWaveNetE")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_in = 1 if args.task == "watch2twelve" else 6
    _, _, Xva, Yva = load_task(args.task, seed=42)

    preds = []
    names = []

    # VCGWaveNetE
    for sd in args.seeds:
        p = os.path.join(os.path.dirname(__file__), "weights",
                         f"vcg_wavenet_e_{args.task}_{args.tag}_{sd}.pt")
        if not os.path.exists(p):
            print(f"[跳过] 缺权重 {os.path.basename(p)}")
            continue
        m = build_model("vcg_wavenet_e", n_in)
        m.load_state_dict(torch.load(p, weights_only=True))
        m.to(device).eval()
        yp = []
        with torch.no_grad():
            for i in range(0, len(Xva), 32):
                with torch.autocast("cuda"):
                    yp.append(m(Xva[i:i+32].to(device)).float().cpu())
        preds.append(torch.cat(yp, dim=0).numpy())
        names.append(f"VCGWaveNetE seed{sd}")
        print(f"VCGWaveNetE seed{sd} 加载完成")

    # VCGTransformer
    if not args.no_transformer:
        for sd in args.tf_seeds:
            p = os.path.join(os.path.dirname(__file__), "weights",
                             f"vcg_transformer_{args.task}_{args.tag}_{sd}.pt")
            if not os.path.exists(p):
                print(f"[跳过] 缺权重 {os.path.basename(p)}")
                continue
            m = build_model("vcg_transformer", n_in, downsample=10)
            m.load_state_dict(torch.load(p, weights_only=True))
            m.to(device).eval()
            yp = []
            with torch.no_grad():
                for i in range(0, len(Xva), 32):
                    with torch.autocast("cuda"):
                        yp.append(m(Xva[i:i+32].to(device)).float().cpu())
            preds.append(torch.cat(yp, dim=0).numpy())
            names.append(f"VCGTransformer seed{sd}")
            print(f"VCGTransformer seed{sd} 加载完成")

    if not preds:
        print("无可用权重")
        return

    # 各单模型逐段CC
    yt = Yva.numpy()
    print("\n=== 单模型 ===")
    for i, name in enumerate(names):
        ccs = per_segment_cc(preds[i], yt)
        print(f"  {name}: 逐段r={ccs.mean():.4f} 肢体={ccs[:,:6].mean():.4f} 胸导={ccs[:,6:].mean():.4f}")

    # 混合集成
    yp = np.mean(preds, axis=0)
    ccs = per_segment_cc(yp, yt)
    r = ccs.mean()
    print(f"\n=== 混合集成 ({' + '.join(names)}) ===")
    print(f"逐段 r={r:.4f}  肢体={ccs[:,:6].mean():.4f}  胸导={ccs[:,6:].mean():.4f}")
    for n, c in zip(LEAD_NAMES, ccs.mean(0)):
        print(f"  {n}: {c:.4f}")


if __name__ == "__main__":
    main()
