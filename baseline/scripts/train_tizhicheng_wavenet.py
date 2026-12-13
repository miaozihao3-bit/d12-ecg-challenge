"""train_tizhicheng_wavenet.py —— 体脂秤6导 → 心电图机12导 WaveNet 训练

体脂秤数据：CSV格式，6个有效通道(1,2,9,10,11,12)，500Hz，mV
心电图机d12：XML格式，12导，1000Hz，uV
统一：R波对齐，切5拍一段，重采样到5000点

用法:
  python train_tizhicheng_wavenet.py --epochs 30 --batch 16
"""
import os
import sys
import csv
import glob
import argparse
import re

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import resample, butter, filtfilt, find_peaks

sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import parse_ecg_xml, LEAD_ORDER_12, _write_leads_matrix
from models_wavenet import WaveNetECG

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
TZC_DIR = os.path.join(DATA_ROOT, "t体脂秤", "Export")
D12_DIR = os.path.join(DATA_ROOT, "d12")
OUT_DIR = os.path.join(HERE, "..", "results")

VALID_TZC_COLS = ["1", "2", "9", "10", "11", "12"]
PH_PLACEHOLDER = 399.856934


# ==================== 体脂秤数据加载 ====================

def load_tizhicheng_csv(path):
    """读体脂秤CSV，返回(6导联数组 shape=(N,6), fs, subject_id)。单位uV。"""
    fs = 500.0
    subject_id = None
    rows = []
    header = None
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if first.startswith("被试ID"):
                subject_id = first.split(":")[-1].strip()
            elif "采样率" in first:
                fs = float(first.split(":")[-1].strip())
            elif first == "Index":
                header = row
                continue
            if header is not None:
                try:
                    rows.append([float(x) for x in row])
                except:
                    pass
    if header is None:
        raise ValueError(f"CSV找不到表头: {path}")

    arr = np.array(rows)  # (N, 13)
    col_index = [header.index(c) for c in VALID_TZC_COLS]
    data6 = arr[:, col_index].astype(float)  # (N, 6)

    # 占位值 -> 线性插值
    for c in range(data6.shape[1]):
        mask = np.abs(data6[:, c] - PH_PLACEHOLDER) < 1e-2
        if mask.any():
            valid = ~mask
            if valid.any():
                data6[mask, c] = np.interp(
                    np.where(mask)[0], np.where(valid)[0], data6[valid, c]
                )
    # mV -> uV
    data6 = data6 * 1000.0
    return data6, fs, subject_id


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


def build_tizhicheng_dataset(beats_per_seg=5, out_len=5000,
                              pad_before_ms=150, pad_after_ms=200,
                              min_len=2000, max_subjects=None):
    """体脂秤6导 → d12 12导，R波对齐切段。

    返回: {X: (N,6,out_len), Y: (N,12,out_len), subjects, subject_ids, ...}
    """
    # 加载体脂秤
    tzc_files = {}
    for f in sorted(glob.glob(os.path.join(TZC_DIR, "*.csv"))):
        try:
            data6, fs, sid = load_tizhicheng_csv(f)
            if sid:
                tzc_files[sid] = (data6, fs)
        except Exception as e:
            print(f"  跳过 {os.path.basename(f)}: {e}")

    # 加载d12
    d12_files = {_xml_id(f): f for f in glob.glob(os.path.join(D12_DIR, "*.xml"))}

    common = sorted(set(tzc_files.keys()) & set(d12_files.keys()))
    if max_subjects:
        common = common[:max_subjects]
    print(f"体脂秤记录: {len(tzc_files)}, d12记录: {len(d12_files)}, 共同被试: {len(common)}")

    X6, Y, SID = [], [], []
    n_skip = 0
    for sid in common:
        data6, fs_tzc = tzc_files[sid]  # (N, 6), 500Hz
        leads12, _, _ = parse_ecg_xml(d12_files[sid])
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)  # (12, L), 1000Hz

        # 体脂秤转置为 (6, N)
        m6 = data6.T  # (6, N)

        L6 = m6.shape[1]
        L12 = m12.shape[1]
        if L6 < min_len or L12 < min_len:
            continue

        # 各自检测R波（体脂秤用通道1，d12用I导）
        r6 = _detect_r_waves(m6[0, :L6], fs_tzc)
        r12 = _detect_r_waves(m12[0, :L12], 1000.0)

        n = min(len(r6), len(r12)) - beats_per_seg
        if n <= 0:
            n_skip += 1
            continue

        pad_before_tzc = int(pad_before_ms / 1000 * fs_tzc)
        pad_after_tzc = int(pad_after_ms / 1000 * fs_tzc)
        pad_before_12 = int(pad_before_ms / 1000 * 1000)
        pad_after_12 = int(pad_after_ms / 1000 * 1000)

        for i in range(0, n, beats_per_seg):
            s6 = max(r6[i] - pad_before_tzc, 0)
            e6 = min(r6[i + beats_per_seg] + pad_after_tzc, L6)
            s12 = max(r12[i] - pad_before_12, 0)
            e12 = min(r12[i + beats_per_seg] + pad_after_12, L12)

            if e6 - s6 < min_len or e12 - s12 < min_len:
                continue

            X6.append(resample(m6[:, s6:e6], out_len, axis=1))  # (6, out_len)
            Y.append(resample(m12[:, s12:e12], out_len, axis=1))  # (12, out_len)
            SID.append(sid)

    if not X6:
        return {"X": None, "Y": None, "subjects": [], "subject_ids": [], "skipped": n_skip}

    X6 = np.stack(X6)
    Y = np.stack(Y)
    SID = np.array(SID)
    print(f"生成样本: {len(X6)} 段, 跳过被试: {n_skip}")
    return {
        "X": X6, "Y": Y,
        "subjects": common, "subject_ids": SID,
        "beats_per_seg": beats_per_seg, "out_len": out_len,
        "skipped": n_skip,
    }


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


# ==================== 主训练流程 ====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--n_layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--tag", default="tizhicheng")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 2
        args.batch = 4
        args.n_layers = 4

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}, 任务: 体脂秤6导→12导")
    print(f"WaveNet: {args.n_layers}层, hidden={args.hidden}")

    # 加载数据
    print("\n[1/3] 加载体脂秤+ d12 数据...")
    res = build_tizhicheng_dataset(
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if args.quick else None,
    )
    if res["X"] is None:
        print("错误：没有生成有效样本")
        return

    X = torch.from_numpy(res["X"].astype(np.float32))
    Y = torch.from_numpy(res["Y"].astype(np.float32))
    sids = res["subject_ids"].copy()
    if args.quick:
        X, Y, sids = X[:20], Y[:20], sids[:20]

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
    print("\n[2/3] 创建模型...")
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

    # 训练
    print("\n[3/3] 开始训练...")
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb = Xtr[idx].to(device); yb = Ytr[idx].to(device)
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
                       os.path.join(OUT_DIR, f"wavenet_tizhicheng_{args.tag}_best.pt"))
        else:
            no_improve += 1
        if args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping: 连续 {args.patience} epoch 无提升")
            break

    # 保存评估结果
    eval_path = os.path.join(OUT_DIR, f"wavenet_tizhicheng_{args.tag}_evaluate.txt")
    with open(eval_path, "w", encoding="utf-8") as f:
        f.write(f"模型: WaveNet ({args.n_layers}层, hidden={args.hidden})\n")
        f.write(f"任务: 体脂秤6导→12导\n")
        f.write(f"参数量: {n_params:,}\n")
        f.write(f"感受野: {rf} 点 ({rf/500:.1f} 秒)\n")
        f.write(f"数据增强: 高斯噪声+幅值缩放+基线漂移\n")
        f.write(f"训练样本: {len(Xtr)}, 验证样本: {len(Xva)}\n")
        f.write(f"共同被试数: {len(uniq)}\n")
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
