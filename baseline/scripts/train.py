"""train.py —— 阶段②训练循环（CNN / Transformer 通用）

- 数据：直接调 build_dataset（跳过 npy 缓存，用户决定）
- 切分：按被试 80/20（防同一被试段泄漏到两边）
- loss： (1 - CC) + λ·MSE，λ 默认 1.0 可调（动手口子）
- --quick：只用前 50 段 × 2 epoch，秒级验证链路
- 产出：results/{model}_{task}_loss.png  +  {model}_{task}_best.pt
"""
import os
import sys
import argparse

# Windows 上 torch 与 numpy/scipy 的 OpenMP runtime 冲突，必须在导入库之前设置
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import build_dataset_aligned
from models import CNNBaseline, MiniTransformer

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
OUT_DIR = os.path.join(HERE, "..", "results")


# ---------------- 评估（动手口子：CC/RMSE 公式用户亲手写） ----------------
def pearson_cc(y_pred, y_true):
    """全导联平均 Pearson CC。输入/输出 y: (batch, n_leads, T)。"""
    yp = y_pred - y_pred.mean(dim=-1, keepdim=True)
    yt = y_true - y_true.mean(dim=-1, keepdim=True)
    denom = yp.norm(dim=-1) * yt.norm(dim=-1)
    cc = (yp * yt).sum(dim=-1) / (denom + 1e-8)
    return cc.mean()


def rmse(y_pred, y_true):
    """全导联平均 RMSE（µV）"""
    return torch.sqrt(((y_pred - y_true) ** 2).mean())


# ---------------- 数据 ----------------
def make_data(task, quick=False):
    """返回 (X, Y, sids)；task: 'single2twelve' | 'six2twelve'"""
    # R 波对齐切段（同一被试两次采集心拍对齐才有可学的逐点对应）
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"),
        os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if quick else None,
    )
    d = res["six2twelve"] if task == "six2twelve" else res["single2twelve"]
    if d is None:
        raise RuntimeError(f"build_dataset_aligned 未产出 {task}，检查数据路径")
    X = torch.from_numpy(d["X"]).float()
    Y = torch.from_numpy(d["Y"]).float()
    sids = res["subject_ids"].copy()
    if quick:
        X, Y, sids = X[:50], Y[:50], sids[:50]
    return X, Y, sids


def split_by_subject(X, Y, sids, val_frac=0.2, seed=42):
    """按被试切训练/验证：同一被试所有段只落一侧（防泄漏）。"""
    rng = np.random.RandomState(seed)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])
    # 确保训练/验证都非空
    if val_mask.all():
        val_mask[0] = False
    if not val_mask.any():
        val_mask[0] = True
    return (X[~val_mask], Y[~val_mask]), (X[val_mask], Y[val_mask])


# ---------------- 训练 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "transformer"], default="cnn")
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="single2twelve")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambda_mse", type=float, default=1.0, help="MSE 权重（动手口子，可调）")
    ap.add_argument("--quick", action="store_true", help="只用前50段×2epoch 验证链路")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    X, Y, sids = make_data(args.task, quick=args.quick)
    (Xtr, Ytr), (Xva, Yva) = split_by_subject(X, Y, sids)
    print(f"数据集 {args.task}: 总 {len(X)} 段（{len(set(sids.tolist()))} 被试）"
          f"→ 训练 {len(Xtr)} 段 / 验证 {len(Xva)} 段")

    os.makedirs(OUT_DIR, exist_ok=True)
    n_in = X.shape[1]
    model = CNNBaseline(n_in) if args.model == "cnn" else MiniTransformer(n_in)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    losses, val_ccs = [], []
    best_cc = -1.0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb = Xtr[idx].to(device); yb = Ytr[idx].to(device)
            opt.zero_grad()
            yp = model(xb)
            # MSE 用标签方差归一化，使 (1-CC) 与 MSE 同量级（否则 MSE~300 淹没 (1-CC)~1）
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc(yp, yb)) + args.lambda_mse * mse_norm
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        losses.append(tot / nb)

        # 验证：全局 CC（与 evaluate.py 一致，避免 batch 平均 CC 虚高误导）
        model.eval()
        with torch.no_grad():
            # 分 batch 前向，避免一次喂全部验证段爆显存（Transformer 注意力大）
            preds, trues = [], []
            for i in range(0, len(Xva), args.batch):
                xb = Xva[i:i + args.batch].to(device)
                yb = Yva[i:i + args.batch].to(device)
                preds.append(model(xb).cpu())
                trues.append(yb.cpu())
            yp_all = torch.cat(preds, dim=0)
            yt_all = torch.cat(trues, dim=0)
            # 赛题口径 CC：每段各自算 CC，再对全部段平均（与 evaluate.py 一致）
            def _per_seg_cc(yp, yt):
                # yp/yt: (N, leads, T)；返回每个样本的全导联平均 CC
                yp = yp - yp.mean(dim=-1, keepdim=True)
                yt = yt - yt.mean(dim=-1, keepdim=True)
                denom = yp.norm(dim=-1) * yt.norm(dim=-1)
                per_lead = (yp * yt).sum(dim=-1) / (denom + 1e-8)   # (N, leads)
                return per_lead.mean(dim=-1)                         # (N,)
            cc = _per_seg_cc(yp_all, yt_all).mean().item()
        val_ccs.append(cc)
        print(f"epoch {ep + 1}/{args.epochs}: loss={losses[-1]:.4f}  val_CC(每段平均)={cc:.4f}")
        if cc > best_cc:
            best_cc = cc
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"{args.model}_{args.task}_best.pt"))

    # loss 曲线（保存 png，方便看趋势）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(losses, marker="o", label="train loss")
        plt.plot(val_ccs, marker="s", label="val CC")
        plt.title(f"{args.model} {args.task}")
        plt.xlabel("epoch"); plt.ylabel("value"); plt.legend()
        plt.savefig(os.path.join(OUT_DIR, f"{args.model}_{args.task}_loss.png"))
        plt.close()
        print(f"已保存 loss 曲线: {os.path.join(OUT_DIR, f'{args.model}_{args.task}_loss.png')}")
    except Exception as e:
        print(f"[提示] matplotlib 画图跳过: {e}")

    print(f"最佳验证 CC: {best_cc:.4f}")


if __name__ == "__main__":
    main()