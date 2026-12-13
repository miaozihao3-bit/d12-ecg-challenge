"""train_ptbxl_randommask.py —— PTB-XL 随机掩码预训练 + 华为微调

预训练策略：
- 从 PTB-XL 完整 12 导中，每次随机选 6 个导（任意组合，不一定是肢体导）作为输入
- 目标是完整 12 导（固定顺序）
- 输入通道固定 6，和六导微调一致
- 模型学会从任意 6 导组合重建 12 导，泛化能力强

微调：
- 六导任务：直接用（输入层匹配）
- 单导任务：4 通道补零到 6 通道（不用改输入层）

用法:
  python train_ptbxl_randommask.py --mode pretrain --epochs 15
  python train_ptbxl_randommask.py --mode finetune --task six2twelve --epochs 30
  python train_ptbxl_randommask.py --mode both --task six2twelve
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
from load_ptbxl import load_record, resample_100_to_500
from models_wavenet import WaveNetECG

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
PTBXL_DIR = os.path.join(HERE, "..", "..", "ptb_xl", "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
OUT_DIR = os.path.join(HERE, "..", "results")


# ==================== 随机掩码 ====================

def random_select_6_leads(y, n_select=6):
    """从完整 12 导中随机选 n_select 个导作为输入。
    y: (B, 12, L)
    返回: (B, n_select, L)，选中的导按随机顺序排列
    """
    B, C, L = y.shape
    selected = []
    for b in range(B):
        idx = torch.randperm(C)[:n_select].sort()[0]  # 随机选 6 个导，排序
        selected.append(y[b, idx])
    return torch.stack(selected, dim=0)  # (B, 6, L)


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


# ==================== PTB-XL 数据加载 ====================

def load_ptbxl_full12(max_records=None, out_len=5000):
    """加载 PTB-XL 完整 12 导数据。
    返回: (N, 12, 5000) numpy array
    """
    import pandas as pd

    records_dir = os.path.join(PTBXL_DIR, "records500")
    csv_path = os.path.join(PTBXL_DIR, "ptbxl_database.csv")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"元数据 CSV 不存在: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"PTB-XL 元数据: {len(df)} 条记录")

    if max_records:
        df = df.head(max_records)
        print(f"限制加载: {len(df)} 条")

    all_sigs = []
    loaded = 0
    failed = 0

    for _, row in df.iterrows():
        if 'filename_hr' in row:
            filename = row['filename_hr']
        else:
            filename = row.get('filename_lr', '')

        record_path = os.path.join(PTBXL_DIR, filename)
        if not os.path.exists(record_path + '.dat'):
            failed += 1
            continue

        try:
            sig12 = load_record(record_path)  # (12, 5000)
        except Exception as e:
            failed += 1
            continue

        if sig12.shape[-1] > out_len:
            sig12 = sig12[:, :out_len]
        elif sig12.shape[-1] < out_len:
            pad = np.zeros((12, out_len - sig12.shape[-1]), dtype=np.float32)
            sig12 = np.concatenate([sig12, pad], axis=-1)

        all_sigs.append(sig12)
        loaded += 1
        if loaded % 1000 == 0:
            print(f"  已加载 {loaded} 条...")

    print(f"加载完成: 成功 {loaded}, 失败 {failed}")
    return np.array(all_sigs, dtype=np.float32)  # (N, 12, 5000)


# ==================== 华为数据加载 ====================

def load_huawei_data(task="six2twelve"):
    """加载华为数据，按被试切分。"""
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"),
        os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000,
    )
    d = res[task]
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
    """PTB-XL 随机掩码预训练。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    print("\n[1/3] 加载 PTB-XL 完整 12 导数据...")
    Y_full = load_ptbxl_full12(max_records=args.max_records)
    print(f"PTB-XL 数据: {Y_full.shape}")

    # 切分训练/验证（随机 95/5，数据量大）
    n = len(Y_full)
    perm = np.random.RandomState(42).permutation(n)
    n_val = max(1, int(n * 0.05))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    Ytr = torch.from_numpy(Y_full[train_idx])
    Yva = torch.from_numpy(Y_full[val_idx])
    print(f"训练 {len(Ytr)} / 验证 {len(Yva)}")

    print("\n[2/3] 创建 WaveNet 12 层模型...")
    model = WaveNetECG(n_leads_in=6, hidden=128, n_layers=12)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    rf = model.receptive_field()
    print(f"参数量: {n_params:,}, 感受野: {rf} 点 ({rf/500:.1f} 秒)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    print(f"\n[3/3] PTB-XL 随机掩码预训练 {args.epochs} epoch...")
    best_cc = -1
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Ytr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            yb = Ytr[idx].to(device)
            # 随机选 6 导作为输入
            xb = random_select_6_leads(yb, n_select=6)
            opt.zero_grad()
            yp = model(xb)
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc_batch(yp, yb)) + mse_norm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); nb += 1
        scheduler.step()

        # 验证（固定选前 6 导，模拟六导任务）
        model.eval()
        with torch.no_grad():
            yp_list = []
            for i in range(0, len(Yva), args.batch):
                yb = Yva[i:i + args.batch].to(device)
                xb = yb[:, :6, :]  # 固定前 6 导
                yp_list.append(model(xb).cpu())
            yp_all = torch.cat(yp_list, dim=0).numpy()
        cc_global, _ = global_cc_numpy(yp_all, Yva.numpy())

        print(f"epoch {ep+1}/{args.epochs}: loss={tot/nb:.4f}  val_CC={cc_global:.4f}")
        if cc_global > best_cc:
            best_cc = cc_global
            torch.save(model.state_dict(), os.path.join(OUT_DIR, "wavenet_ptbxl_randommask_pretrain.pt"))

    print(f"\nPTB-XL 预训练完成: 最佳 val_CC={best_cc:.4f}")
    print(f"预训练权重已保存: {OUT_DIR}/wavenet_ptbxl_randommask_pretrain.pt")


# ==================== 微调 ====================

def finetune(args):
    """加载 PTB-XL 预训练权重，华为数据微调。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}, 任务: {args.task}")

    print("\n[1/3] 加载华为数据...")
    (Xtr, Ytr), (Xva, Yva) = load_huawei_data(task=args.task)
    print(f"训练 {len(Xtr)} / 验证 {len(Xva)}, 输入通道 {Xtr.shape[1]}")

    print("\n[2/3] 创建模型并加载 PTB-XL 预训练权重...")
    model = WaveNetECG(n_leads_in=6, hidden=128, n_layers=12)
    pretrained_path = args.pretrained_ckpt or os.path.join(OUT_DIR, "wavenet_ptbxl_randommask_pretrain.pt")
    if os.path.exists(pretrained_path):
        state = torch.load(pretrained_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"已加载预训练权重: {pretrained_path}")
    else:
        print(f"[警告] 预训练权重不存在: {pretrained_path}，使用随机初始化")
    model.to(device)

    # 单导任务：输入是 4 通道，需要补零到 6 通道
    is_single = (args.task == "single2twelve")
    if is_single:
        print("单导任务：输入 4 通道补零到 6 通道")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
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
            # 单导补零到 6 通道
            if is_single:
                pad = torch.zeros(xb.shape[0], 2, xb.shape[2], device=device)
                xb = torch.cat([xb, pad], dim=1)  # (B, 6, L)
            opt.zero_grad()
            yp = model(xb)
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc_batch(yp, yb)) + mse_norm
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item(); nb += 1
        scheduler.step()

        # 验证
        model.eval()
        with torch.no_grad():
            yp_list = []
            for i in range(0, len(Xva), args.batch):
                xb = Xva[i:i + args.batch].to(device)
                if is_single:
                    pad = torch.zeros(xb.shape[0], 2, xb.shape[2], device=device)
                    xb = torch.cat([xb, pad], dim=1)
                yp_list.append(model(xb).cpu())
            yp_all = torch.cat(yp_list, dim=0).numpy()
        cc_global, cc_per_lead = global_cc_numpy(yp_all, Yva.numpy())
        rmse_val = rmse(torch.from_numpy(yp_all), Yva).item()

        print(f"epoch {ep+1}/{args.epochs}: loss={tot/nb:.4f}  val_CC={cc_global:.4f}"
              f"  RMSE={rmse_val:.1f}  (肢体={cc_per_lead[:6].mean():.3f}, 胸导={cc_per_lead[6:].mean():.3f})")

        if cc_global > best_cc:
            best_cc = cc_global
            best_epoch = ep + 1
            no_improve = 0
            torch.save(model.state_dict(),
                       os.path.join(OUT_DIR, f"wavenet_ptbxl_{args.task}_finetune_best.pt"))
        else:
            no_improve += 1
        if args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping: 连续 {args.patience} epoch 无提升")
            break

    # 保存评估结果
    eval_path = os.path.join(OUT_DIR, f"wavenet_ptbxl_{args.task}_finetune_evaluate.txt")
    with open(eval_path, "w", encoding="utf-8") as f:
        f.write(f"模型: WaveNet 12层 (PTB-XL随机掩码预训练+华为微调)\n")
        f.write(f"任务: {args.task}\n")
        f.write(f"最佳 epoch: {best_epoch}\n")
        f.write(f"全局 CC: {best_cc:.4f}\n")
        f.write(f"RMSE: {rmse_val:.2f} µV\n")
        f.write(f"RMSE 加分: {10 / (rmse_val / 70):.2f}\n")
        f.write(f"肢体导平均 CC: {cc_per_lead[:6].mean():.4f}\n")
        f.write(f"胸导平均 CC: {cc_per_lead[6:].mean():.4f}\n")

    print(f"\n微调完成: 最佳 val_CC={best_cc:.4f} (epoch {best_epoch})")
    print(f"评估结果已保存: {eval_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pretrain", "finetune", "both"], default="both")
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="six2twelve")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max_records", type=int, default=None)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--pretrained_ckpt", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 2
        args.batch = 8
        args.max_records = 50

    os.makedirs(OUT_DIR, exist_ok=True)

    if args.mode in ("pretrain", "both"):
        print("=" * 60)
        print("阶段 1: PTB-XL 随机掩码预训练")
        print("=" * 60)
        pretrain(args)

    if args.mode in ("finetune", "both"):
        print("\n" + "=" * 60)
        print(f"阶段 2: 华为数据微调 ({args.task})")
        print("=" * 60)
        finetune(args)


if __name__ == "__main__":
    main()
