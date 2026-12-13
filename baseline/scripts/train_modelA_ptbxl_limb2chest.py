"""train_modelA_ptbxl_limb2chest.py —— 模型A：PTB-XL 肢体6导 → 胸导6导

级联方案的模型A：学习肢体导到胸导的电生理映射。
输入：PTB-XL 前6导（I,II,III,aVR,aVL,aVF），单位µV
输出：PTB-XL 后6导（V1-V6），单位µV
架构：WaveNet 12层
数据：PTB-XL records500，约21799条

用法:
  python train_modelA_ptbxl_limb2chest.py --epochs 15 --batch 32
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from models_wavenet import WaveNetECG

HERE = os.path.dirname(__file__)
PTBXL_DIR = r"D:\obsidian\obsidian\竞赛\ptb_xl\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
OUT_DIR = os.path.join(HERE, "..", "results")

LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


# ==================== PTB-XL 数据加载 ====================

def load_ptbxl_records500(ptbxl_dir, max_records=None, out_len=5000):
    """加载 PTB-XL records500（原生500Hz），返回 (N,12,out_len) 数组，单位µV。"""
    import wfdb
    import pandas as pd

    records_dir = os.path.join(ptbxl_dir, "records500")
    csv_path = os.path.join(ptbxl_dir, "ptbxl_database.csv")
    df = pd.read_csv(csv_path)
    print(f"PTB-XL 元数据: {len(df)} 条")

    if max_records:
        df = df.head(max_records)

    signals = []
    loaded = 0
    failed = 0

    for _, row in df.iterrows():
        filename = row.get('filename_hr', '')
        record_path = os.path.join(ptbxl_dir, filename)
        if not os.path.exists(record_path + '.dat'):
            failed += 1
            continue
        try:
            record = wfdb.rdrecord(record_path)
            sig = record.p_signal.T.astype(np.float64)  # (12, 5000) mV
            # mV -> µV
            sig = sig * 1000.0
            # 处理NaN
            sig = np.nan_to_num(sig, nan=0.0)
            # 裁剪/补零到 out_len
            if sig.shape[1] > out_len:
                sig = sig[:, :out_len]
            elif sig.shape[1] < out_len:
                pad = np.zeros((12, out_len - sig.shape[1]), dtype=np.float64)
                sig = np.concatenate([sig, pad], axis=1)
            signals.append(sig)
            loaded += 1
            if loaded % 2000 == 0:
                print(f"  已加载 {loaded} 条...")
        except Exception as e:
            failed += 1
            continue

    print(f"加载完成: 成功 {loaded}, 失败 {failed}")
    return np.array(signals, dtype=np.float32)  # (N, 12, 5000) µV


# ==================== 数据增强 ====================

def augment_batch(x):
    B, C, L = x.shape
    if np.random.random() < 0.5:
        std = np.random.uniform(0.02, 0.08)
        x = x + torch.randn_like(x) * std
    if np.random.random() < 0.5:
        scale = torch.empty(B, 1, 1, device=x.device).uniform_(0.8, 1.2)
        x = x * scale
    if np.random.random() < 0.3:
        t = torch.linspace(0, 2 * np.pi, L, device=x.device).unsqueeze(0).unsqueeze(0)
        freq = torch.empty(B, 1, 1, device=x.device).uniform_(0.5, 2.0)
        phase = torch.empty(B, 1, 1, device=x.device).uniform_(0, 2 * np.pi)
        amplitude = np.random.uniform(0.05, 0.15)
        x = x + amplitude * torch.sin(freq * t + phase)
    return x


# ==================== 评估 ====================

def pearson_cc_batch(y_pred, y_true):
    yp = y_pred - y_pred.mean(dim=-1, keepdim=True)
    yt = y_true - y_true.mean(dim=-1, keepdim=True)
    denom = yp.norm(dim=-1) * yt.norm(dim=-1)
    return ((yp * yt).sum(dim=-1) / (denom + 1e-8)).mean()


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


# ==================== 主训练流程 ====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--n_layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--max_records", type=int, default=None)
    ap.add_argument("--tag", default="modelA_limb2chest")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 2
        args.batch = 8
        args.n_layers = 4
        args.max_records = 100

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}, 任务: 模型A 肢体6导→胸导6导 (PTB-XL)")
    print(f"WaveNet: {args.n_layers}层, hidden={args.hidden}")

    # 加载数据
    print("\n[1/3] 加载 PTB-XL records500...")
    sig12 = load_ptbxl_records500(PTBXL_DIR, max_records=args.max_records, out_len=5000)
    print(f"数据形状: {sig12.shape} (N, 12, 5000) µV")

    # 输入=前6导（肢体），输出=后6导（胸导）
    X = torch.from_numpy(sig12[:, :6, :].astype(np.float32))   # (N, 6, 5000)
    Y = torch.from_numpy(sig12[:, 6:, :].astype(np.float32))   # (N, 6, 5000)

    # 随机切分（PTB-XL记录间独立，不需要按被试）
    rng = np.random.RandomState(42)
    idx = np.arange(len(X))
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * 0.1))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    Xtr, Ytr = X[train_idx], Y[train_idx]
    Xva, Yva = X[val_idx], Y[val_idx]
    print(f"训练 {len(Xtr)} / 验证 {len(Xva)}")

    # 创建模型
    print("\n[2/3] 创建模型...")
    model = WaveNetECG(n_leads_in=6, hidden=args.hidden, n_layers=args.n_layers)
    # 替换输出层为6通道（胸导）
    model.output_conv[-1] = nn.Conv1d(args.hidden, 6, 1)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    rf = model.receptive_field()
    print(f"参数量: {n_params:,}, 感受野: {rf}点 ({rf/500:.1f}秒)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    os.makedirs(OUT_DIR, exist_ok=True)
    best_cc = -1
    best_epoch = 0
    no_improve = 0

    # 训练
    print("\n[3/3] 开始训练...")
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch):
            batch_idx = perm[i:i + args.batch]
            xb = Xtr[batch_idx].to(device); yb = Ytr[batch_idx].to(device)
            xb_aug = augment_batch(xb)
            opt.zero_grad()
            yp = model(xb_aug)
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc_batch(yp, yb)) + mse_norm
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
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
        cc_global, cc_per_lead = global_cc_numpy(yp_all, Yva.numpy())
        rmse_val = rmse(torch.from_numpy(yp_all), Yva).item()

        print(f"epoch {ep+1}/{args.epochs}: loss={tot/nb:.4f}  val_CC={cc_global:.4f}"
              f"  RMSE={rmse_val:.1f}  (V1-3={cc_per_lead[:3].mean():.3f}, V4-6={cc_per_lead[3:].mean():.3f})")

        if cc_global > best_cc:
            best_cc = cc_global
            best_epoch = ep + 1
            no_improve = 0
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"wavenet_{args.tag}_best.pt"))
        else:
            no_improve += 1
        if args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping: 连续 {args.patience} epoch 无提升")
            break

    # 保存评估结果
    eval_path = os.path.join(OUT_DIR, f"wavenet_{args.tag}_evaluate.txt")
    with open(eval_path, "w", encoding="utf-8") as f:
        f.write(f"模型A: WaveNet ({args.n_layers}层, hidden={args.hidden})\n")
        f.write(f"任务: PTB-XL 肢体6导→胸导6导\n")
        f.write(f"参数量: {n_params:,}\n")
        f.write(f"感受野: {rf}点 ({rf/500:.1f}秒)\n")
        f.write(f"训练样本: {len(Xtr)}, 验证样本: {len(Xva)}\n")
        f.write(f"最佳 epoch: {best_epoch}\n")
        f.write(f"胸导平均 CC: {best_cc:.4f}\n")
        f.write(f"RMSE: {rmse_val:.2f} µV\n")
        f.write(f"\n各胸导 CC:\n")
        chest_names = ["V1", "V2", "V3", "V4", "V5", "V6"]
        for name, cc in zip(chest_names, cc_per_lead):
            f.write(f"  {name}: {cc:.4f}\n")

    print(f"\n模型A训练完成: 最佳胸导CC={best_cc:.4f} (epoch {best_epoch})")
    print(f"权重保存: wavenet_{args.tag}_best.pt")
    print(f"评估结果: {eval_path}")


if __name__ == "__main__":
    main()
