"""train_modelA_d12_limb2chest.py —— 模型A(d12版)：d12 肢体6导 → 胸导6导

级联方案的模型A，改用华为d12数据训练（避免PTB-XL负迁移）。
输入：d12 前6导（I,II,III,aVR,aVL,aVF），单位µV
输出：d12 后6导（V1-V6），单位µV
架构：WaveNet 12层
数据：d12 100个被试，R波对齐5拍/段

用法:
  python train_modelA_d12_limb2chest.py --epochs 20 --batch 16
"""
import os
import sys
import glob
import re
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import resample, butter, filtfilt, find_peaks

sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import parse_ecg_xml, LEAD_ORDER_12, _write_leads_matrix
from models_wavenet import WaveNetECG

HERE = os.path.dirname(__file__)
D12_DIR = os.path.join(HERE, "..", "..", "数据集", "华为官方数据", "d12")
OUT_DIR = os.path.join(HERE, "..", "results")


# ==================== 工具函数 ====================

def _xml_id(path):
    m = re.search(r"(HNU\d+)", os.path.basename(path))
    return m.group(1) if m else None


def _bandpass(x, fs, lo=0.5, hi=40.0):
    b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def _detect_r_waves(sig, fs, min_rr=0.25):
    f = _bandpass(sig, fs)
    thr = np.percentile(np.abs(f), 95) * 0.5
    peaks, _ = find_peaks(f, height=thr, distance=int(min_rr * fs), prominence=thr * 0.5)
    return peaks


# ==================== 数据集构建 ====================

def build_d12_limb2chest_dataset(beats_per_seg=5, out_len=5000,
                                   pad_before_ms=150, pad_after_ms=200,
                                   min_len=2000, max_subjects=None):
    """d12 肢体6导 → 胸导6导，R波对齐切段。
    返回: {X: (N,6,out_len) 肢体导, Y: (N,6,out_len) 胸导, subjects, subject_ids}
    """
    d12_files = sorted(glob.glob(os.path.join(D12_DIR, "*.xml")))
    if max_subjects:
        d12_files = d12_files[:max_subjects]
    print(f"d12 文件: {len(d12_files)} 个")

    X, Y, SID = [], [], []
    n_skip = 0
    for fpath in d12_files:
        sid = _xml_id(fpath)
        try:
            leads12, _, _ = parse_ecg_xml(fpath)
        except Exception as e:
            print(f"  跳过 {os.path.basename(fpath)}: {e}")
            n_skip += 1
            continue
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)  # (12, L)
        if m12 is None or m12.shape[1] < min_len:
            n_skip += 1
            continue

        m_limb = m12[:6, :]   # (6, L) 肢体导
        m_chest = m12[6:, :]  # (6, L) 胸导

        r = _detect_r_waves(m_limb[0, :], 1000.0)
        n = len(r) - beats_per_seg
        if n <= 0:
            n_skip += 1
            continue

        pb = int(pad_before_ms / 1000 * 1000)
        pa = int(pad_after_ms / 1000 * 1000)

        for i in range(0, n, beats_per_seg):
            s = max(r[i] - pb, 0)
            e = min(r[i + beats_per_seg] + pa, m12.shape[1])
            if e - s < min_len:
                continue
            X.append(resample(m_limb[:, s:e], out_len, axis=1))
            Y.append(resample(m_chest[:, s:e], out_len, axis=1))
            SID.append(sid)

    if not X:
        return {"X": None, "Y": None, "subjects": [], "subject_ids": [], "skipped": n_skip}

    X = np.stack(X); Y = np.stack(Y); SID = np.array(SID)
    print(f"生成样本: {len(X)} 段, 跳过被试: {n_skip}")
    return {"X": X, "Y": Y, "subjects": sorted(set(SID.tolist())), "subject_ids": SID, "skipped": n_skip}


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
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--n_layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--tag", default="modelA_d12_limb2chest")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 2
        args.batch = 4
        args.n_layers = 4

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}, 任务: 模型A(d12版) 肢体6导→胸导6导")
    print(f"WaveNet: {args.n_layers}层, hidden={args.hidden}")

    # 加载数据
    print("\n[1/3] 加载 d12 数据...")
    res = build_d12_limb2chest_dataset(
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if args.quick else None,
    )
    if res["X"] is None:
        print("错误：没有有效样本")
        return

    X = torch.from_numpy(res["X"].astype(np.float32))  # 肢体6导
    Y = torch.from_numpy(res["Y"].astype(np.float32))  # 胸导6导
    sids = res["subject_ids"]

    # 按被试切分
    rng = np.random.RandomState(42)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * 0.2))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])
    Xtr, Ytr = X[~val_mask], Y[~val_mask]
    Xva, Yva = X[val_mask], Y[val_mask]
    print(f"训练 {len(Xtr)} / 验证 {len(Xva)}")

    # 创建模型
    print("\n[2/3] 创建模型...")
    model = WaveNetECG(n_leads_in=6, hidden=args.hidden, n_layers=args.n_layers)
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
        f.write(f"模型A(d12版): WaveNet ({args.n_layers}层, hidden={args.hidden})\n")
        f.write(f"任务: d12 肢体6导→胸导6导\n")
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

    print(f"\n模型A(d12版)训练完成: 最佳胸导CC={best_cc:.4f} (epoch {best_epoch})")
    print(f"权重保存: wavenet_{args.tag}_best.pt")
    print(f"评估结果: {eval_path}")


if __name__ == "__main__":
    main()
