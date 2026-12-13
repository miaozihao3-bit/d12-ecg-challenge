"""train_v3b.py —— V3B 训练循环（六导优化版，与 v3 完全隔离）

改动（相对 train_v3.py）：
1. 去掉线性残差基线拟合（六导基线过拟合）
2. 优化器 AdamW，weight_decay=1e-4（正则化）
3. 验证时计算全局 CC（所有验证集段拼起来算每导联 CC 再平均），与 evaluate 口径一致
   （v3 用 batch 平均 CC，导致训练最佳 checkpoint ≠ 评估最佳）
4. 模型 CNNBaselineV3B（分组解码器 + Dropout）
5. 产出文件名 cnn_v3b_*
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import build_dataset_aligned
from models_v3b import CNNBaselineV3B

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
OUT_DIR = os.path.join(HERE, "..", "results")


# ---------------- 评估函数 ----------------
def pearson_cc_batch(y_pred, y_true):
    """batch 内每段每导联 CC 的平均（用于 loss）。输入 (B, 12, T)"""
    yp = y_pred - y_pred.mean(dim=-1, keepdim=True)
    yt = y_true - y_true.mean(dim=-1, keepdim=True)
    denom = yp.norm(dim=-1) * yt.norm(dim=-1)
    cc = (yp * yt).sum(dim=-1) / (denom + 1e-8)
    return cc.mean()


def rmse(y_pred, y_true):
    """全导联平均 RMSE（µV）"""
    return torch.sqrt(((y_pred - y_true) ** 2).mean())


def global_cc_numpy(yp, yt):
    """全局 CC：所有段拼起来算每导联 CC，再取 12 导联平均。
    yp, yt: (N, 12, T) numpy array
    返回 (全局平均CC, 12导联CC数组)
    """
    N, L, T = yp.shape
    ccs = []
    for i in range(L):
        a = yp[:, i, :].reshape(-1).astype(np.float64)
        b = yt[:, i, :].reshape(-1).astype(np.float64)
        a = a - a.mean()
        b = b - b.mean()
        denom = np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum())
        ccs.append(float((a * b).sum() / (denom + 1e-8)))
    return float(np.mean(ccs)), np.array(ccs)


# ---------------- 派生特征通道（仅单导，v3b 主要用于六导但保留兼容）----------------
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


# ---------------- 数据 ----------------
def make_data_v3b(task, quick=False):
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"),
        os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if quick else None,
    )
    d = res["six2twelve"] if task == "six2twelve" else res["single2twelve"]
    if d is None:
        raise RuntimeError(f"build_dataset_aligned 未产出 {task}")
    X = d["X"].astype(np.float32)
    Y = d["Y"].astype(np.float32)
    sids = res["subject_ids"].copy()
    if task == "single2twelve":
        X = add_derived_channels(X)
        print(f"单导派生通道: X 形状 {X.shape}（通道: I, dI, d²I, 包络）")
    if quick:
        X, Y, sids = X[:50], Y[:50], sids[:50]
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


# ---------------- 训练 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="six2twelve")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--lambda_mse", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--scheduler", choices=["none", "cosine"], default="cosine")
    ap.add_argument("--patience", type=int, default=15, help="early stopping patience（0=禁用）")
    ap.add_argument("--tag", type=str, default="", help="输出文件名后缀，如 cosine40")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 2
        args.batch = 8

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    X, Y, sids = make_data_v3b(args.task, quick=args.quick)
    (Xtr, Ytr), (Xva, Yva) = split_by_subject(X, Y, sids)
    print(f"数据集 {args.task}: 总 {len(X)} 段（{len(set(sids.tolist()))} 被试）"
          f"→ 训练 {len(Xtr)} 段 / 验证 {len(Xva)} 段")
    print(f"输入通道数: {X.shape[1]}")
    print(f"v3b 配置: 无线性基线, AdamW wd={args.weight_decay}, dropout={args.dropout}, "
          f"scheduler={args.scheduler}, early_stop_patience={args.patience}, 验证用全局CC")
    tag_suffix = f"_{args.tag}" if args.tag else ""

    os.makedirs(OUT_DIR, exist_ok=True)
    n_in = X.shape[1]
    model = CNNBaselineV3B(n_in, dropout=args.dropout)
    model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01) if args.scheduler == "cosine" else None

    losses, val_ccs = [], []
    best_cc = -1.0
    best_epoch = 0
    no_improve = 0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb = Xtr[idx].to(device); yb = Ytr[idx].to(device)
            opt.zero_grad()
            yp = model(xb)
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc_batch(yp, yb)) + args.lambda_mse * mse_norm
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        if scheduler is not None:
            scheduler.step()
        losses.append(tot / nb)

        # 验证：全局 CC（与 evaluate 口径一致）
        model.eval()
        with torch.no_grad():
            # 分批前向防 OOM
            yp_list = []
            for i in range(0, len(Xva), args.batch):
                yp_list.append(model(Xva[i:i + args.batch].to(device)).cpu())
            yp_all = torch.cat(yp_list, dim=0).numpy()
        cc_global, cc_per_lead = global_cc_numpy(yp_all, Yva.numpy())
        val_ccs.append(cc_global)
        cur_lr = opt.param_groups[0]['lr']
        print(f"epoch {ep + 1}/{args.epochs}: loss={losses[-1]:.4f}  val_global_CC={cc_global:.4f}"
              f"  lr={cur_lr:.2e}  (肢体均={cc_per_lead[:6].mean():.3f}, 胸导均={cc_per_lead[6:].mean():.3f})")
        if cc_global > best_cc:
            best_cc = cc_global
            best_epoch = ep + 1
            no_improve = 0
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"cnn_v3b_{args.task}{tag_suffix}_best.pt"))
        else:
            no_improve += 1
        if args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping: 连续 {args.patience} epoch 无提升，停止训练")
            break

    # loss 曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(losses, marker="o", label="train loss")
        plt.plot(val_ccs, marker="s", label="val global CC")
        plt.title(f"cnn_v3b {args.task}{tag_suffix} (best={best_cc:.4f} @ep{best_epoch})")
        plt.xlabel("epoch"); plt.ylabel("value"); plt.legend()
        plt.savefig(os.path.join(OUT_DIR, f"cnn_v3b_{args.task}{tag_suffix}_loss.png"))
        plt.close()
        print(f"已保存 loss 曲线: cnn_v3b_{args.task}{tag_suffix}_loss.png")
    except Exception as e:
        print(f"[提示] matplotlib 画图跳过: {e}")

    print(f"最佳验证全局 CC: {best_cc:.4f} (epoch {best_epoch})")
    print(f"模型文件: cnn_v3b_{args.task}{tag_suffix}_best.pt")


if __name__ == "__main__":
    main()
