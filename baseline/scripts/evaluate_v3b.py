"""evaluate_v3b.py —— V3B 评估脚本（六导优化版，与 v3 完全隔离）

- 加载 cnn_v3b_{task}_best.pt
- 输出：每导联全局 CC + 全导联平均 CC + RMSE + RMSE 加分
- 与 evaluate_v3.py 的区别：无线性基线，模型为 CNNBaselineV3B
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import build_dataset_aligned
from models_v3b import CNNBaselineV3B

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
OUT_DIR = os.path.join(HERE, "..", "results")

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def add_derived_channels(X):
    I = X[:, 0, :]
    dI = np.diff(I, axis=1, prepend=I[:, :1])
    d2I = np.diff(dI, axis=1, prepend=dI[:, :1])
    kernel = np.ones(50, dtype=np.float32) / 50.0
    envelope = np.apply_along_axis(
        lambda m: np.convolve(np.abs(m), kernel, mode='same'),
        axis=1, arr=I
    ).astype(np.float32)
    return np.stack([I, dI, d2I, envelope], axis=1)


def make_data(task):
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"),
        os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000,
    )
    d = res["six2twelve"] if task == "six2twelve" else res["single2twelve"]
    X = d["X"].astype(np.float32)
    Y = d["Y"].astype(np.float32)
    sids = res["subject_ids"].copy()
    if task == "single2twelve":
        X = add_derived_channels(X)
    return torch.from_numpy(X), torch.from_numpy(Y), sids


def split_by_subject(X, Y, sids, val_frac=0.2, seed=42):
    rng = np.random.RandomState(seed)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])
    if val_mask.all():
        val_mask[0] = False
    if not val_mask.any():
        val_mask[0] = True
    return (X[~val_mask], Y[~val_mask]), (X[val_mask], Y[val_mask])


def per_lead_cc(yp, yt):
    """每导联全局 CC。yp, yt: (N, 12, T) → (12,)"""
    ccs = []
    for i in range(yp.shape[1]):
        a = yp[:, i, :].reshape(-1).astype(np.float64)
        b = yt[:, i, :].reshape(-1).astype(np.float64)
        a = a - a.mean(); b = b - b.mean()
        denom = np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum())
        ccs.append(float((a * b).sum() / (denom + 1e-8)))
    return np.array(ccs)


def rmse_per_lead(yp, yt):
    """每导联 RMSE (µV)。"""
    return np.sqrt(((yp - yt) ** 2).reshape(yp.shape[0], 12, -1).mean(axis=(0, 2)))


def rmse_bonus(rmse_uv):
    """RMSE 加分：≤70µV→10，否则 10÷(RMSE/70)"""
    if rmse_uv <= 70:
        return 10.0
    return 10.0 / (rmse_uv / 70.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="six2twelve")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tag", type=str, default="", help="checkpoint 文件名后缀")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    X, Y, sids = make_data(args.task)
    _, (Xva, Yva) = split_by_subject(X, Y, sids)
    print(f"验证集: {len(Xva)} 段")

    n_in = Xva.shape[1]
    model = CNNBaselineV3B(n_in)
    tag_suffix = f"_{args.tag}" if args.tag else ""
    ckpt_path = os.path.join(OUT_DIR, f"cnn_v3b_{args.task}{tag_suffix}_best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    with torch.no_grad():
        yp_list = []
        for i in range(0, len(Xva), args.batch):
            yp_list.append(model(Xva[i:i + args.batch].to(device)).cpu())
        yp_all = torch.cat(yp_list, dim=0).numpy()

    yt_all = Yva.numpy()

    cc_per_lead = per_lead_cc(yp_all, yt_all)
    cc_mean = float(cc_per_lead.mean())
    rmse_pl = rmse_per_lead(yp_all, yt_all)
    rmse_mean = float(rmse_pl.mean())
    bonus = rmse_bonus(rmse_mean)

    print(f"\n== cnn_v3b {args.task}{tag_suffix}（验证集 {len(Xva)} 段）==")
    print(f"全导联平均 CC（r）: {cc_mean:.4f}")
    print(f"RMSE (uV): {rmse_mean:.2f}    RMSE 加分: {bonus:.2f}")
    print("每导联 CC:")
    for name, cc in zip(LEAD_NAMES, cc_per_lead):
        print(f"  {name}: {cc:.4f}")

    out_path = os.path.join(OUT_DIR, f"cnn_v3b_{args.task}{tag_suffix}_evaluate.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"== cnn_v3b {args.task}{tag_suffix}（验证集 {len(Xva)} 段）==\n")
        f.write(f"全导联平均 CC（r）: {cc_mean:.4f}\n")
        f.write(f"RMSE (uV): {rmse_mean:.2f}    RMSE 加分: {bonus:.2f}\n")
        f.write("每导联 CC:\n")
        for name, cc in zip(LEAD_NAMES, cc_per_lead):
            f.write(f"  {name}: {cc:.4f}\n")
    print(f"\n已保存: {out_path}")


if __name__ == "__main__":
    main()
