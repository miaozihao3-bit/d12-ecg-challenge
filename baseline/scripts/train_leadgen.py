"""train_leadgen.py —— ECG Lead Generator 迁移模型微调（六导→12导）

基于 PTB-XL 预训练的 LeadGenerator 权重迁移，在华为数据上微调。
- 模型：1336万参数，4层U-Net + ResBlk(InstanceNorm) + FiLM条件
- 策略：冻结编码器前2层(e1,e2,d1,d2)，微调解码器和上层，低lr防过拟合
- 输出：cnn_leadgen_six2twelve_best.pt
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
from models_leadgen import LeadGenerator, load_pretrained_leadgen

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
OUT_DIR = os.path.join(HERE, "..", "results")
WEIGHTS_PATH = os.path.join(HERE, "..", "..", "ecg_lead_gen_weights", "model.safetensors")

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


def make_data(task, quick=False):
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"),
        os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if quick else None,
    )
    d = res["six2twelve"] if task == "six2twelve" else res["single2twelve"]
    X = d["X"].astype(np.float32)
    Y = d["Y"].astype(np.float32)
    sids = res["subject_ids"].copy()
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


def freeze_encoder_layers(model, freeze_until=2):
    """冻结编码器前 N 层（e1..eN, d1..dN），只微调解码器和上层。"""
    frozen = 0
    for name, param in model.named_parameters():
        if name.startswith(('e1.', 'e2.', 'd1.', 'd2.')) and freeze_until >= 2:
            param.requires_grad = False
            frozen += 1
        elif name.startswith(('e1.', 'd1.')) and freeze_until >= 1:
            param.requires_grad = False
            frozen += 1
    print(f"冻结 {frozen} 个参数张量，编码器前 {freeze_until} 层固定")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="six2twelve")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--freeze", type=int, default=2, help="冻结编码器前N层(0=全部微调)")
    ap.add_argument("--lambda_mse", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 2
        args.batch = 8

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    X, Y, sids = make_data(args.task, quick=args.quick)
    (Xtr, Ytr), (Xva, Yva) = split_by_subject(X, Y, sids)
    print(f"数据集 {args.task}: 总 {len(X)} 段 → 训练 {len(Xtr)} / 验证 {len(Xva)}")
    print(f"输入通道: {X.shape[1]}, 输出通道: 12")

    os.makedirs(OUT_DIR, exist_ok=True)
    n_in = X.shape[1]

    # 加载预训练迁移模型
    if os.path.exists(WEIGHTS_PATH):
        model = load_pretrained_leadgen(n_in=n_in, n_out=12, weights_path=WEIGHTS_PATH)
    else:
        print(f"[警告] 预训练权重不存在: {WEIGHTS_PATH}，使用随机初始化")
        model = LeadGenerator(n_in=n_in, n_out=12)

    # 冻结编码器前几层
    if args.freeze > 0:
        freeze_encoder_layers(model, freeze_until=args.freeze)

    model.to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {n_total:,} (可训练: {n_trainable:,})")

    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                             lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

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
        val_ccs.append(cc_global)
        print(f"epoch {ep + 1}/{args.epochs}: loss={losses[-1]:.4f}  val_CC={cc_global:.4f}"
              f"  (肢体均={cc_per_lead[:6].mean():.3f}, 胸导均={cc_per_lead[6:].mean():.3f})")
        if cc_global > best_cc:
            best_cc = cc_global
            best_epoch = ep + 1
            no_improve = 0
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"cnn_leadgen_{args.task}_best.pt"))
        else:
            no_improve += 1
        if args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping: 连续 {args.patience} epoch 无提升")
            break

    # loss 曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(losses, marker="o", label="train loss")
        plt.plot(val_ccs, marker="s", label="val global CC")
        plt.title(f"leadgen {args.task} (best={best_cc:.4f} @ep{best_epoch})")
        plt.xlabel("epoch"); plt.ylabel("value"); plt.legend()
        plt.savefig(os.path.join(OUT_DIR, f"cnn_leadgen_{args.task}_loss.png"))
        plt.close()
        print(f"已保存 loss 曲线: cnn_leadgen_{args.task}_loss.png")
    except Exception as e:
        print(f"[提示] matplotlib 画图跳过: {e}")

    print(f"最佳验证全局 CC: {best_cc:.4f} (epoch {best_epoch})")


if __name__ == "__main__":
    main()
