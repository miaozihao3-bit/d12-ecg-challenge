"""train_v3.py —— 阶段③ V3 训练循环（与 v2 完全隔离）

- 数据：调用 build_dataset_aligned，单导加派生通道 [I,dI,d²I,包络]，六导原信号
- 切分：按被试 80/20（防同一被试段泄漏）
- 线性残差基线：训练集最小二乘拟合 W (12, C_in)，存入模型 buffer
- loss：(1 - CC) + λ·MSE_norm（MSE_norm = RMSE² / 标签方差）
- 配置：RTX 4090，batch 64 / 20 epoch / lr 1e-3（--quick 模式降配）
- 产出：results/cnn_v3_{task}_best.pt + loss.png
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import build_dataset_aligned
from models_v3 import CNNBaselineV3

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
OUT_DIR = os.path.join(HERE, "..", "results")


# ---------------- 评估函数 ----------------
def pearson_cc(y_pred, y_true):
    """全导联平均 Pearson CC。输入 (batch, n_leads, T)"""
    yp = y_pred - y_pred.mean(dim=-1, keepdim=True)
    yt = y_true - y_true.mean(dim=-1, keepdim=True)
    denom = yp.norm(dim=-1) * yt.norm(dim=-1)
    cc = (yp * yt).sum(dim=-1) / (denom + 1e-8)
    return cc.mean()


def rmse(y_pred, y_true):
    """全导联平均 RMSE（µV）"""
    return torch.sqrt(((y_pred - y_true) ** 2).mean())


# ---------------- 派生特征通道（仅单导）----------------
def add_derived_channels(X):
    """
    单导 X: (N, 1, 5000) → 4 通道 (N, 4, 5000)
    通道: [I, dI(一阶差分), d²I(二阶差分), 包络(滑动绝对值均值, 窗口50点=50ms)]
    """
    I = X[:, 0, :]  # (N, 5000)
    dI = np.diff(I, axis=1, prepend=I[:, :1])  # (N, 5000)
    d2I = np.diff(dI, axis=1, prepend=dI[:, :1])  # (N, 5000)
    # 包络：滑动绝对值均值
    kernel = np.ones(50, dtype=np.float32) / 50.0
    envelope = np.apply_along_axis(
        lambda m: np.convolve(np.abs(m), kernel, mode='same'),
        axis=1, arr=I
    ).astype(np.float32)
    return np.stack([I, dI, d2I, envelope], axis=1)  # (N, 4, 5000)


# ---------------- 线性残差基线拟合 ----------------
def fit_linear_baseline(X_train, Y_train):
    """
    最小二乘拟合固定线性映射 W: 输入导 → 12 导
    X_train: (N, C_in, T)  训练集输入
    Y_train: (N, 12, T)    训练集标签
    返回 W: (12, C_in)  每目标导对每输入导的线性系数
    """
    N, C_in, T = X_train.shape
    # 展开时间维: (N*T, C_in) 和 (N*T, 12)
    X_flat = X_train.transpose(0, 2, 1).reshape(-1, C_in)
    Y_flat = Y_train.transpose(0, 2, 1).reshape(-1, 12)
    # 最小二乘: Y = X @ W.T  =>  W.T = lstsq(X, Y)
    W_T, _, _, _ = np.linalg.lstsq(X_flat, Y_flat, rcond=None)
    W = W_T.T.astype(np.float32)  # (12, C_in)
    # 验证基线质量（训练集上的 CC）
    Y_base_flat = X_flat @ W_T
    base_cc = np.corrcoef(Y_flat.flatten(), Y_base_flat.flatten())[0, 1]
    print(f"线性基线拟合完成: W 形状 {W.shape}, 训练集基线 CC = {base_cc:.4f}")
    return W


# ---------------- 数据 ----------------
def make_data_v3(task, quick=False):
    """
    返回 (X, Y, sids)；task: 'single2twelve' | 'six2twelve'
    单导 X 加派生通道 → (N, 4, 5000)；六导原信号 → (N, 6, 5000)
    """
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"),
        os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if quick else None,
    )
    d = res["six2twelve"] if task == "six2twelve" else res["single2twelve"]
    if d is None:
        raise RuntimeError(f"build_dataset_aligned 未产出 {task}")
    X = d["X"].astype(np.float32)  # (N, C_in, 5000)
    Y = d["Y"].astype(np.float32)  # (N, 12, 5000)
    sids = res["subject_ids"].copy()

    # 单导加派生通道
    if task == "single2twelve":
        X = add_derived_channels(X)
        print(f"单导派生通道: X 形状 {X.shape}（通道: I, dI, d²I, 包络）")

    if quick:
        X, Y, sids = X[:50], Y[:50], sids[:50]
    return torch.from_numpy(X), torch.from_numpy(Y), sids


def split_by_subject(X, Y, sids, val_frac=0.2, seed=42):
    """按被试切训练/验证：同一被试所有段只落一侧（防泄漏）"""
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
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="single2twelve")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambda_mse", type=float, default=1.0)
    ap.add_argument("--quick", action="store_true", help="前50段×2epoch 验证链路")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 2
        args.batch = 8

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    X, Y, sids = make_data_v3(args.task, quick=args.quick)
    (Xtr, Ytr), (Xva, Yva) = split_by_subject(X, Y, sids)
    print(f"数据集 {args.task}: 总 {len(X)} 段（{len(set(sids.tolist()))} 被试）"
          f"→ 训练 {len(Xtr)} 段 / 验证 {len(Xva)} 段")
    print(f"输入通道数: {X.shape[1]}（单导=4派生通道, 六导=6原通道）")

    os.makedirs(OUT_DIR, exist_ok=True)
    n_in = X.shape[1]
    model = CNNBaselineV3(n_in)

    # 拟合线性残差基线（仅用训练集）
    W = fit_linear_baseline(Xtr.numpy(), Ytr.numpy())
    model.set_linear_baseline(W)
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
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc(yp, yb)) + args.lambda_mse * mse_norm
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        losses.append(tot / nb)

        # 验证：全局 CC
        model.eval()
        with torch.no_grad():
            yp_all = model(Xva.to(device))
            yp_c = yp_all - yp_all.mean(dim=-1, keepdim=True)
            yt_c = Yva.to(device) - Yva.to(device).mean(dim=-1, keepdim=True)
            denom = yp_c.norm(dim=-1) * yt_c.norm(dim=-1)
            cc = ((yp_c * yt_c).sum(dim=-1) / (denom + 1e-8)).mean().item()
        val_ccs.append(cc)
        print(f"epoch {ep + 1}/{args.epochs}: loss={losses[-1]:.4f}  val_CC={cc:.4f}")
        if cc > best_cc:
            best_cc = cc
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"cnn_v3_{args.task}_best.pt"))

    # loss 曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(losses, marker="o", label="train loss")
        plt.plot(val_ccs, marker="s", label="val CC")
        plt.title(f"cnn_v3 {args.task}")
        plt.xlabel("epoch"); plt.ylabel("value"); plt.legend()
        plt.savefig(os.path.join(OUT_DIR, f"cnn_v3_{args.task}_loss.png"))
        plt.close()
        print(f"已保存 loss 曲线: cnn_v3_{args.task}_loss.png")
    except Exception as e:
        print(f"[提示] matplotlib 画图跳过: {e}")

    print(f"最佳验证 CC: {best_cc:.4f}")


if __name__ == "__main__":
    main()
