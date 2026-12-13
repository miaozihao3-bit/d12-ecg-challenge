"""train_generic.py —— 通用训练脚本（支持 MIMO-Net / WaveNet / v3b）

用法:
  python train_generic.py --model mimo --task six2twelve --epochs 30
  python train_generic.py --model wavenet --task six2twelve --epochs 30
  python train_generic.py --model v3b --task six2twelve --epochs 30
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

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
OUT_DIR = os.path.join(HERE, "..", "results")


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


def build_model(model_name, n_leads_in):
    if model_name == "mimo":
        from models_mimo import MIMONet
        return MIMONet(n_leads_in=n_leads_in, hidden=128, dropout=0.2)
    elif model_name == "wavenet":
        from models_wavenet import WaveNetECG
        return WaveNetECG(n_leads_in=n_leads_in, hidden=128, n_layers=10)
    elif model_name == "v3b":
        from models_v3b import CNNBaselineV3B
        return CNNBaselineV3B(n_leads_in=n_leads_in, hidden=128, dropout=0.2)
    else:
        raise ValueError(f"未知模型: {model_name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mimo", "wavenet", "v3b"], required=True)
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="six2twelve")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 2
        args.batch = 8

    tag = args.tag or args.model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}, 模型: {args.model}, 任务: {args.task}")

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
    model = build_model(args.model, X.shape[1])
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_params:,}")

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
            opt.zero_grad()
            yp = model(xb)
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc_batch(yp, yb)) + mse_norm
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        scheduler.step()
        losses.append(tot / nb)

        # 验证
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
                       os.path.join(OUT_DIR, f"{args.model}_{args.task}_{tag}_best.pt"))
        else:
            no_improve += 1
        if args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping: 连续 {args.patience} epoch 无提升")
            break

    # 保存评估结果
    eval_path = os.path.join(OUT_DIR, f"{args.model}_{args.task}_{tag}_evaluate.txt")
    with open(eval_path, "w", encoding="utf-8") as f:
        f.write(f"模型: {args.model}\n")
        f.write(f"任务: {args.task}\n")
        f.write(f"参数量: {n_params:,}\n")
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
