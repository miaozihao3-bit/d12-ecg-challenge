"""evaluate_leadgen.py —— LeadGenerator 迁移模型评估（六导→12导）

输出和 v3/v3b 一致口径的全局 CC、RMSE、每导联 CC、加分。
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import build_dataset_aligned
from models_leadgen import LeadGenerator

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
OUT_DIR = os.path.join(HERE, "..", "results")

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def global_cc_numpy(yp, yt):
    N, L, T = yp.shape
    ccs = []
    for i in range(L):
        a = yp[:, i, :].reshape(-1).astype(np.float64)
        b = yt[:, i, :].reshape(-1).astype(np.float64)
        a = a - a.mean(); b = b - b.mean()
        denom = np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum())
        ccs.append(float((a * b).sum() / (denom + 1e-8)))
    return float(np.mean(ccs)), np.array(ccs)


def rmse_numpy(yp, yt):
    return float(np.sqrt(((yp - yt) ** 2).mean()))


def bonus(rmse_val):
    if rmse_val <= 70:
        return 10.0
    return 10.0 / (rmse_val / 70.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="six2twelve")
    ap.add_argument("--ckpt", default=None, help="checkpoint路径，默认自动找")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 加载数据
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"),
        os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000,
    )
    d = res["six2twelve"] if args.task == "six2twelve" else res["single2twelve"]
    X = torch.from_numpy(d["X"].astype(np.float32))
    Y = d["Y"].astype(np.float32)
    sids = res["subject_ids"].copy()

    # 按被试切分（和训练一致）
    rng = np.random.RandomState(42)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * 0.2))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])
    Xva, Yva = X[val_mask], Y[val_mask]
    print(f"验证集: {len(Xva)} 段")

    # 加载模型
    ckpt = args.ckpt or os.path.join(OUT_DIR, f"cnn_leadgen_{args.task}_best.pt")
    model = LeadGenerator(n_in=X.shape[1], n_out=12)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    print(f"加载 checkpoint: {ckpt}")

    # 推理
    with torch.no_grad():
        yp_list = []
        for i in range(0, len(Xva), 32):
            yp_list.append(model(Xva[i:i + 32].to(device)).cpu().numpy())
    yp = np.concatenate(yp_list, axis=0)

    # 评估
    cc_global, cc_per_lead = global_cc_numpy(yp, Yva)
    rmse_val = rmse_numpy(yp, Yva)
    bonus_val = bonus(rmse_val)

    # 输出
    print(f"\n{'='*60}")
    print(f"LeadGenerator {args.task} 评估结果")
    print(f"{'='*60}")
    print(f"全局 CC (12导联平均): {cc_global:.4f}")
    print(f"RMSE: {rmse_val:.2f} µV")
    print(f"RMSE 加分: {bonus_val:.2f}")
    print(f"\n每导联 CC:")
    for i, name in enumerate(LEAD_NAMES):
        print(f"  {name:4s}: {cc_per_lead[i]:.4f}")
    print(f"\n肢体导平均: {cc_per_lead[:6].mean():.4f}")
    print(f"胸导平均:   {cc_per_lead[6:].mean():.4f}")

    # 保存
    out_path = os.path.join(OUT_DIR, f"cnn_leadgen_{args.task}_evaluate.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"LeadGenerator {args.task} 评估结果\n")
        f.write(f"全局 CC: {cc_global:.4f}\n")
        f.write(f"RMSE: {rmse_val:.2f} µV\n")
        f.write(f"RMSE 加分: {bonus_val:.2f}\n")
        f.write(f"\n每导联 CC:\n")
        for i, name in enumerate(LEAD_NAMES):
            f.write(f"  {name}: {cc_per_lead[i]:.4f}\n")
        f.write(f"\n肢体导平均: {cc_per_lead[:6].mean():.4f}\n")
        f.write(f"胸导平均: {cc_per_lead[6:].mean():.4f}\n")
    print(f"\n已保存评估结果: {out_path}")


if __name__ == "__main__":
    main()
