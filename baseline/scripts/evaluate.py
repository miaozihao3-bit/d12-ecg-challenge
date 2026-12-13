"""evaluate.py —— 赛题评分一致的评估（对验证集）

- 复用 train.py 的 make_data / split_by_subject（同一 seed=42，评估集与训练一致）
- 输出：每导联 CC、全导联平均 CC（r）、RMSE、RMSE 加分
- 用法：python evaluate.py --model cnn --task single2twelve
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train import make_data, split_by_subject, pearson_cc, rmse
from models import CNNBaseline, MiniTransformer

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "..", "results")

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]


def per_lead_cc_numpy(yp, yt):
    """每导联 Pearson CC。yp/yt: (N, leads, T) numpy"""
    leads = []
    for i in range(yp.shape[1]):
        a, b = yp[:, i], yt[:, i]
        a = a - a.mean(); b = b - b.mean()
        r = float((a * b).sum() / (np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum()) + 1e-8))
        leads.append(r)
    return np.array(leads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "transformer"], default="cnn")
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="single2twelve")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    X, Y, sids = make_data(args.task, quick=False)
    (_, _), (Xva, Yva) = split_by_subject(X, Y, sids, val_frac=0.2, seed=42)
    print(f"验证集: {len(Xva)} 段")

    n_in = X.shape[1]
    model = CNNBaseline(n_in) if args.model == "cnn" else MiniTransformer(n_in)
    ckpt = os.path.join(OUT_DIR, f"{args.model}_{args.task}_best.pt")
    if not os.path.exists(ckpt):
        print(f"[错误] 找不到 {ckpt}，先运行 train.py")
        return
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.to(device).eval()

    # 分 batch 前向，避免一次喂全部验证段爆显存（Transformer 注意力大）
    preds, trues = [], []
    with torch.no_grad():
        for i in range(0, len(Xva), 8):
            xb = Xva[i:i + 8].to(device)
            yb = Yva[i:i + 8].to(device)
            preds.append(model(xb).cpu())
            trues.append(yb.cpu())
    yp = torch.cat(preds, dim=0).numpy()
    yt = torch.cat(trues, dim=0).numpy()

    cc_per = per_lead_cc_numpy(yp, yt)
    r_mean = float(cc_per.mean())
    rmse_val = float(np.sqrt(((yp - yt) ** 2).mean()))
    bonus = 10.0 if rmse_val <= 70.0 else 10.0 / (rmse_val / 70.0)

    lines = [
        f"== {args.model} {args.task}（验证集 {len(Xva)} 段）==",
        f"全导联平均 CC（r）: {r_mean:.4f}",
        f"RMSE (uV): {rmse_val:.2f}    RMSE 加分: {bonus:.2f}",
        "每导联 CC:",
    ]
    lines += [f"  {name}: {c:.4f}" for name, c in zip(LEAD_NAMES, cc_per)]
    txt = "\n".join(lines)
    print(txt)
    out = os.path.join(OUT_DIR, f"{args.model}_{args.task}_evaluate.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()