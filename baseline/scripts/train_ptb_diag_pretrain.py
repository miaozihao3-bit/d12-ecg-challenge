"""train_ptb_diag_pretrain.py —— PTB Diagnostic 预训练 + 华为微调（方案A）

流程:
1. PTB Diagnostic (549条12导) 预训练 v3b（六导→12导，20-30 epoch）
2. 加载预训练权重，华为数据微调（10-20 epoch）
3. 评估对比

用法:
  python train_ptb_diag_pretrain.py --mode both --epochs 25
  python train_ptb_diag_pretrain.py --mode pretrain --epochs 30
  python train_ptb_diag_pretrain.py --mode finetune --pretrained_ckpt results/v3b_ptbdiag_pretrain.pt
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
from load_ptb_diagnostic import build_ptb_diagnostic_dataset
from models_v3b import CNNBaselineV3B

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
PTB_DIAG_DIR = os.path.join(HERE, "..", "..", "ptb_diagnostic")
OUT_DIR = os.path.join(HERE, "..", "results")

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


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


def load_ptb_diag_data(max_records=None):
    """加载 PTB Diagnostic 六导→12导数据。"""
    # 优先用解压后的目录，如果只有 zip 就提示
    if not os.path.exists(PTB_DIAG_DIR):
        raise FileNotFoundError(f"PTB Diagnostic 目录不存在: {PTB_DIAG_DIR}，请先解压 zip")

    data = build_ptb_diagnostic_dataset(PTB_DIAG_DIR, max_records=max_records, task="six2twelve")
    X = torch.from_numpy(data['six2twelve']['X'])
    Y = torch.from_numpy(data['six2twelve']['Y'])
    return X, Y


def load_huawei_data():
    """加载华为六导→12导数据，按被试切分。"""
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


def pretrain(args):
    """在 PTB Diagnostic 上预训练 v3b。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    print("\n[1/3] 加载 PTB Diagnostic 数据...")
    X, Y = load_ptb_diag_data(max_records=args.max_records)
    print(f"PTB Diagnostic 数据: {X.shape}")

    # 切分训练/验证（随机 90/10）
    n = len(X)
    perm = torch.randperm(n)
    n_val = max(1, int(n * 0.1))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    Xtr, Ytr = X[train_idx], Y[train_idx]
    Xva, Yva = X[val_idx], Y[val_idx]
    print(f"训练 {len(Xtr)} / 验证 {len(Xva)}")

    print("\n[2/3] 创建 v3b 模型...")
    model = CNNBaselineV3B(n_leads_in=6)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    print(f"\n[3/3] PTB Diagnostic 预训练 {args.epochs} epoch...")
    best_cc = -1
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
            loss = (1 - pearson_cc_batch(yp, yb)) + mse_norm
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        scheduler.step()

        # 验证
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
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "v3b_ptbdiag_pretrain.pt"))

    print(f"\nPTB Diagnostic 预训练完成: 最佳 val_CC={best_cc:.4f}")
    print(f"预训练权重已保存: {OUT_DIR}/v3b_ptbdiag_pretrain.pt")


def finetune(args):
    """加载 PTB Diagnostic 预训练权重，在华为数据上微调。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    print("\n[1/3] 加载华为数据...")
    (Xtr, Ytr), (Xva, Yva) = load_huawei_data()
    print(f"训练 {len(Xtr)} / 验证 {len(Xva)}")

    print("\n[2/3] 创建模型并加载 PTB Diagnostic 预训练权重...")
    model = CNNBaselineV3B(n_leads_in=6)
    pretrained_path = args.pretrained_ckpt or os.path.join(OUT_DIR, "v3b_ptbdiag_pretrain.pt")
    if os.path.exists(pretrained_path):
        state = torch.load(pretrained_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"已加载预训练权重: {pretrained_path}")
    else:
        print(f"[警告] 预训练权重不存在: {pretrained_path}，使用随机初始化")
    model.to(device)

    # 微调时可选冻结编码器前几层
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

    print(f"\n[3/3] 华为数据微调 {args.epochs} epoch...")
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
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "v3b_ptbdiag_finetune_best.pt"))
        else:
            no_improve += 1
        if args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping: 连续 {args.patience} epoch 无提升")
            break

    print(f"\n微调完成: 最佳 val_CC={best_cc:.4f} (epoch {best_epoch})")
    print(f"微调权重已保存: {OUT_DIR}/v3b_ptbdiag_finetune_best.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrain", "finetune", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--freeze", type=int, default=0)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--max_records", type=int, default=None)
    ap.add_argument("--pretrained_ckpt", default=None)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    if args.mode in ("pretrain", "both"):
        print("=" * 60)
        print("阶段 1: PTB Diagnostic 预训练")
        print("=" * 60)
        pretrain(args)

    if args.mode in ("finetune", "both"):
        print("\n" + "=" * 60)
        print("阶段 2: 华为数据微调")
        print("=" * 60)
        finetune(args)


if __name__ == "__main__":
    main()
