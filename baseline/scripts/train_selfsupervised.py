"""train_selfsupervised.py —— 自监督预训练 + 有监督微调（方案C）

自监督预训练：随机 mask 输入导联 + 数据增强，让模型从残缺输入重建 12 导。
不需要外部数据集，直接用华为训练数据。

流程:
1. 自监督预训练（掩码+增强，20-30 epoch）→ 保存 v3b_ssl_pretrain.pt
2. 有监督微调（原始数据，10-20 epoch）→ 保存 v3b_ssl_finetune_best.pt
3. 评估对比

用法:
  python train_selfsupervised.py --pretrain --epochs 25
  python train_selfsupervised.py --finetune --pretrained_ckpt results/v3b_ssl_pretrain.pt
  python train_selfsupervised.py --both --epochs 25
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
from models_v3b import CNNBaselineV3B

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
OUT_DIR = os.path.join(HERE, "..", "results")

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


# ==================== 数据增强 ====================

def mask_leads(x, mask_ratio=0.3):
    """随机 mask 掉输入导联中的一部分（置零）。
    x: (B, C_in, L)
    """
    B, C, L = x.shape
    n_mask = max(1, int(C * mask_ratio))
    out = x.clone()
    for b in range(B):
        mask_idx = torch.randperm(C)[:n_mask]
        out[b, mask_idx] = 0.0
    return out


def amplitude_scale(x, scale_range=(0.8, 1.2)):
    """随机幅值缩放。"""
    B, C, L = x.shape
    scale = torch.empty(B, 1, 1, device=x.device).uniform_(*scale_range)
    return x * scale


def add_gaussian_noise(x, std=0.05):
    """加高斯噪声。"""
    noise = torch.randn_like(x) * std
    return x + noise


def add_baseline_drift(x, amplitude=0.1):
    """加基线漂移（低频正弦）。"""
    B, C, L = x.shape
    t = torch.linspace(0, 2 * np.pi, L, device=x.device).unsqueeze(0).unsqueeze(0)  # (1,1,L)
    freq = torch.empty(B, 1, 1, device=x.device).uniform_(0.5, 2.0)  # 0.5-2 Hz
    phase = torch.empty(B, 1, 1, device=x.device).uniform_(0, 2 * np.pi)
    drift = amplitude * torch.sin(freq * t + phase)
    return x + drift


def augment(x, training=True):
    """组合增强：掩码 + 幅值缩放 + 噪声 + 基线漂移。"""
    if not training:
        return x
    x = mask_leads(x, mask_ratio=np.random.uniform(0.15, 0.4))
    x = amplitude_scale(x)
    x = add_gaussian_noise(x, std=np.random.uniform(0.02, 0.08))
    if np.random.random() < 0.5:
        x = add_baseline_drift(x, amplitude=np.random.uniform(0.05, 0.15))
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


# ==================== 数据加载 ====================

def load_huawei_data():
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"),
        os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000,
    )
    d = res["six2twelve"]
    X = torch.from_numpy(d["X"].astype(np.float32))
    Y = torch.from_numpy(d["Y"].astype(np.float32))
    sids = res["subject_ids"].copy()

    rng = np.random.RandomState(42)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * 0.2))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])
    return (X[~val_mask], Y[~val_mask]), (X[val_mask], Y[val_mask])


# ==================== 预训练 ====================

def pretrain(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    print("\n[1/3] 加载华为数据...")
    (Xtr, Ytr), (Xva, Yva) = load_huawei_data()
    print(f"训练 {len(Xtr)} / 验证 {len(Xva)}")

    print("\n[2/3] 创建 v3b 模型...")
    model = CNNBaselineV3B(n_leads_in=6)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    print(f"\n[3/3] 自监督预训练 {args.epochs} epoch（掩码+增强）...")
    best_cc = -1
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb = Xtr[idx].to(device); yb = Ytr[idx].to(device)
            # 自监督：增强输入，目标仍是完整 12 导
            xb_aug = augment(xb, training=True)
            opt.zero_grad()
            yp = model(xb_aug)
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc_batch(yp, yb)) + mse_norm
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        scheduler.step()

        # 验证（用原始数据，无增强）
        model.eval()
        with torch.no_grad():
            yp_list = []
            for i in range(0, len(Xva), args.batch):
                yp_list.append(model(Xva[i:i + args.batch].to(device)).cpu())
            yp_all = torch.cat(yp_list, dim=0).numpy()
        cc_global, _ = global_cc_numpy(yp_all, Yva.numpy())

        print(f"epoch {ep+1}/{args.epochs}: loss={tot/nb:.4f}  val_CC={cc_global:.4f}")
        if cc_global > best_cc:
            best_cc = cc_global
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "v3b_ssl_pretrain.pt"))

    print(f"\n自监督预训练完成: 最佳 val_CC={best_cc:.4f}")
    print(f"预训练权重已保存: {OUT_DIR}/v3b_ssl_pretrain.pt")


# ==================== 微调 ====================

def finetune(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    print("\n[1/3] 加载华为数据...")
    (Xtr, Ytr), (Xva, Yva) = load_huawei_data()
    print(f"训练 {len(Xtr)} / 验证 {len(Xva)}")

    print("\n[2/3] 创建模型并加载自监督预训练权重...")
    model = CNNBaselineV3B(n_leads_in=6)
    pretrained_path = args.pretrained_ckpt or os.path.join(OUT_DIR, "v3b_ssl_pretrain.pt")
    if os.path.exists(pretrained_path):
        state = torch.load(pretrained_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"已加载预训练权重: {pretrained_path}")
    else:
        print(f"[警告] 预训练权重不存在: {pretrained_path}，使用随机初始化")
    model.to(device)

    # 微调时可以选择冻结编码器前几层
    if args.freeze > 0:
        frozen = 0
        for name, param in model.named_parameters():
            if name.startswith(('enc1.', 'enc2.')) and args.freeze >= 2:
                param.requires_grad = False
                frozen += 1
            elif name.startswith('enc1.') and args.freeze >= 1:
                param.requires_grad = False
                frozen += 1
        print(f"冻结 {frozen} 个参数张量")

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                             lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    print(f"\n[3/3] 有监督微调 {args.epochs} epoch...")
    best_cc = -1
    best_epoch = 0
    no_improve = 0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb = Xtr[idx].to(device); yb = Ytr[idx].to(device)
            # 微调时用原始数据（也可以加轻度增强）
            opt.zero_grad()
            yp = model(xb)
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc_batch(yp, yb)) + mse_norm
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            yp_list = []
            for i in range(0, len(Xva), args.batch):
                yp_list.append(model(Xva[i:i + args.batch].to(device)).cpu())
            yp_all = torch.cat(yp_list, dim=0).numpy()
        cc_global, cc_per_lead = global_cc_numpy(yp_all, Yva.numpy())
        rmse_val = rmse(torch.from_numpy(yp_all), Yva).item()

        print(f"epoch {ep+1}/{args.epochs}: loss={tot/nb:.4f}  val_CC={cc_global:.4f}  RMSE={rmse_val:.1f}"
              f"  (肢体={cc_per_lead[:6].mean():.3f}, 胸导={cc_per_lead[6:].mean():.3f})")

        if cc_global > best_cc:
            best_cc = cc_global
            best_epoch = ep + 1
            no_improve = 0
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "v3b_ssl_finetune_best.pt"))
        else:
            no_improve += 1
        if args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping: 连续 {args.patience} epoch 无提升")
            break

    print(f"\n微调完成: 最佳 val_CC={best_cc:.4f} (epoch {best_epoch})")
    print(f"微调权重已保存: {OUT_DIR}/v3b_ssl_finetune_best.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrain", "finetune", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--freeze", type=int, default=0)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--pretrained_ckpt", default=None)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    if args.mode in ("pretrain", "both"):
        print("=" * 60)
        print("阶段 1: 自监督预训练（掩码+增强）")
        print("=" * 60)
        pretrain(args)

    if args.mode in ("finetune", "both"):
        print("\n" + "=" * 60)
        print("阶段 2: 有监督微调")
        print("=" * 60)
        finetune(args)


if __name__ == "__main__":
    main()
