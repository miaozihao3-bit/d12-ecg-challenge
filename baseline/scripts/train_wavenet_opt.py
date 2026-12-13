"""train_wavenet_opt.py —— WaveNet 优化版（12层 + 数据增强 + 调参）

改进点：
1. 12 层扩张卷积（感受野 8191 点=16.4秒，覆盖完整10秒段）
2. 数据增强：高斯噪声 + 幅值缩放 + 基线漂移
3. 调参：lr=3e-4, weight_decay=5e-4, cosine 调度
4. 梯度裁剪（防止梯度爆炸）

用法:
  python train_wavenet_opt.py --task six2twelve --epochs 40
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
from models_wavenet import WaveNetECG

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
OUT_DIR = os.path.join(HERE, "..", "results")


# ==================== 数据增强 ====================

def augment_batch(x):
    """对输入 batch 做数据增强。
    x: (B, C, L)
    """
    B, C, L = x.shape
    # 高斯噪声（50% 概率）
    if np.random.random() < 0.5:
        std = np.random.uniform(0.02, 0.08)
        x = x + torch.randn_like(x) * std
    # 幅值缩放（50% 概率）
    if np.random.random() < 0.5:
        scale = torch.empty(B, 1, 1, device=x.device).uniform_(0.8, 1.2)
        x = x * scale
    # 基线漂移（30% 概率）
    if np.random.random() < 0.3:
        t = torch.linspace(0, 2 * np.pi, L, device=x.device).unsqueeze(0).unsqueeze(0)
        freq = torch.empty(B, 1, 1, device=x.device).uniform_(0.5, 2.0)
        phase = torch.empty(B, 1, 1, device=x.device).uniform_(0, 2 * np.pi)
        amplitude = np.random.uniform(0.05, 0.15)
        drift = amplitude * torch.sin(freq * t + phase)
        x = x + drift
    return x


# ==================== 评估函数 ====================

def pearson_cc_batch(y_pred, y_true):
    yp = y_pred - y_pred.mean(dim=-1, keepdim=True)
    yt = y_true - y_true.mean(dim=-1, keepdim=True)
    denom = yp.norm(dim=-1) * yt.norm(dim=-1)
    cc = (yp * yt).sum(dim=-1) / (denom + 1e-8)
    return cc.mean()


def rmse(y_pred, y_true):
    return torch.sqrt(((y_pred - y_true) ** 2).mean())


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="six2twelve")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--n_layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--tag", default="opt12")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 2
        args.batch = 8
        args.n_layers = 4

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}, 任务: {args.task}")
    print(f"WaveNet: {args.n_layers}层, hidden={args.hidden}")

    # 加载数据
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"),
        os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if args.quick else None,
    )
    d = res[args.task]
    X = torch.from_numpy(d["X"].astype(np.float32))
    Y = torch.from_numpy(d["Y"].astype(np.float32))
    sids = res["subject_ids"].copy()
    if args.quick:
        X, Y, sids = X[:50], Y[:50], sids[:50]

    # 按被试切分
    rng = np.random.RandomState(42)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * 0.2))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])
    Xtr, Ytr = X[~val_mask], Y[~val_mask]
    Xva, Yva = X[val_mask], Y[val_mask]
    print(f"训练 {len(Xtr)} / 验证 {len(Xva)}, 输入通道 {X.shape[1]}")

    # 创建模型
    model = WaveNetECG(n_leads_in=X.shape[1], hidden=args.hidden, n_layers=args.n_layers)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    rf = model.receptive_field()
    print(f"模型参数量: {n_params:,}, 感受野: {rf} 点 ({rf/500:.1f} 秒)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    os.makedirs(OUT_DIR, exist_ok=True)
    best_cc = -1
    best_epoch = 0
    no_improve = 0
    losses, val_ccs, val_rmses = [], [], []

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb = Xtr[idx].to(device); yb = Ytr[idx].to(device)
            # 数据增强
            xb_aug = augment_batch(xb)
            opt.zero_grad()
            yp = model(xb_aug)
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc_batch(yp, yb)) + mse_norm
            loss.backward()
            # 梯度裁剪
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            tot += loss.item(); nb += 1
        scheduler.step()
        losses.append(tot / nb)

        # 验证（无增强）
        model.eval()
        with torch.no_grad():
            yp_list = []
            for i in range(0, len(Xva), args.batch):
                yp_list.append(model(Xva[i:i + args.batch].to(device)).cpu())
            yp_all = torch.cat(yp_list, dim=0).numpy()
        cc_global, cc_per_lead = global_cc_numpy(yp_all, Yva.numpy())
        rmse_val = rmse(torch.from_numpy(yp_all), Yva).item()
        val_ccs.append(cc_global)
        val_rmses.append(rmse_val)

        print(f"epoch {ep+1}/{args.epochs}: loss={losses[-1]:.4f}  val_CC={cc_global:.4f}"
              f"  RMSE={rmse_val:.1f}  (肢体={cc_per_lead[:6].mean():.3f}, 胸导={cc_per_lead[6:].mean():.3f})")

        if cc_global > best_cc:
            best_cc = cc_global
            best_epoch = ep + 1
            no_improve = 0
            torch.save(model.state_dict(),
                       os.path.join(OUT_DIR, f"wavenet_{args.task}_{args.tag}_best.pt"))
        else:
            no_improve += 1
        if args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping: 连续 {args.patience} epoch 无提升")
            break

    # 保存评估结果
    eval_path = os.path.join(OUT_DIR, f"wavenet_{args.task}_{args.tag}_evaluate.txt")
    with open(eval_path, "w", encoding="utf-8") as f:
        f.write(f"模型: WaveNet ({args.n_layers}层, hidden={args.hidden})\n")
        f.write(f"任务: {args.task}\n")
        f.write(f"参数量: {n_params:,}\n")
        f.write(f"感受野: {rf} 点 ({rf/500:.1f} 秒)\n")
        f.write(f"数据增强: 高斯噪声+幅值缩放+基线漂移\n")
        f.write(f"最佳 epoch: {best_epoch}\n")
        f.write(f"全局 CC: {best_cc:.4f}\n")
        f.write(f"RMSE: {val_rmses[best_epoch-1]:.2f} µV\n")
        f.write(f"RMSE 加分: {10 / (val_rmses[best_epoch-1] / 70):.2f}\n")
        f.write(f"肢体导平均 CC: {cc_per_lead[:6].mean():.4f}\n")
        f.write(f"胸导平均 CC: {cc_per_lead[6:].mean():.4f}\n")
        f.write("\n各导联 CC:\n")
        lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        for name, cc in zip(lead_names, cc_per_lead):
            f.write(f"  {name}: {cc:.4f}\n")

    print(f"\n训练完成: 最佳 val_CC={best_cc:.4f} (epoch {best_epoch})")
    print(f"评估结果已保存: {eval_path}")


if __name__ == "__main__":
    main()
