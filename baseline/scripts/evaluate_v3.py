"""evaluate_v3.py —— V3 评估（与 v2 完全隔离）

- 复用 train_v3.py 的 make_data_v3 / split_by_subject（同一 seed=42）
- 加载 cnn_v3_{task}_best.pt，推理验证集
- 输出：每导联 CC、全导联平均 CC（r）、RMSE、RMSE 加分
- 用法：python evaluate_v3.py --task single2twelve
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train_v3 import make_data_v3, split_by_subject, fit_linear_baseline
from models_v3 import CNNBaselineV3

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
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="single2twelve")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    X, Y, sids = make_data_v3(args.task, quick=False)
    (Xtr, Ytr), (Xva, Yva) = split_by_subject(X, Y, sids, val_frac=0.2, seed=42)
    print(f"验证集: {len(Xva)} 段")

    n_in = X.shape[1]
    model = CNNBaselineV3(n_in)

    # 重新拟合线性基线（与训练时一致，仅用训练集）
    W = fit_linear_baseline(Xtr.numpy(), Ytr.numpy())
    model.set_linear_baseline(W)

    ckpt = os.path.join(OUT_DIR, f"cnn_v3_{args.task}_best.pt")
    if not os.path.exists(ckpt):
        print(f"[错误] 找不到 {ckpt}，先运行 train_v3.py")
        return
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.to(device).eval()

    with torch.no_grad():
        yp = model(Xva.to(device)).cpu().numpy()
    yt = Yva.numpy()

    cc_per = per_lead_cc_numpy(yp, yt)
    r_mean = float(cc_per.mean())
    rmse_val = float(np.sqrt(((yp - yt) ** 2).mean()))
    bonus = 10.0 if rmse_val <= 70.0 else 10.0 / (rmse_val / 70.0)

    lines = [
        f"== cnn_v3 {args.task}（验证集 {len(Xva)} 段）==",
        f"全导联平均 CC（r）: {r_mean:.4f}",
        f"RMSE (uV): {rmse_val:.2f}    RMSE 加分: {bonus:.2f}",
        "每导联 CC:",
    ]
    lines += [f"  {name}: {c:.4f}" for name, c in zip(LEAD_NAMES, cc_per)]
    txt = "\n".join(lines)
    print(txt)
    out = os.path.join(OUT_DIR, f"cnn_v3_{args.task}_evaluate.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()
