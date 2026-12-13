"""train_twostage_tizhicheng.py —— 两阶段训练：d12肢体六导预训练 + 体脂秤微调域适应

阶段1：d12 肢体六导(I,II,III,aVR,aVL,aVF) → d12 完整12导（同记录，天然对齐）
阶段2：体脂秤六导 → d12 完整12导（加载阶段1权重，微调域适应）

用法:
  python train_twostage_tizhicheng.py --stage1_epochs 20 --stage2_epochs 20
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
from load_ecg import parse_ecg_xml, LEAD_ORDER_12, LEAD_ORDER_6, _write_leads_matrix
from models_wavenet import WaveNetECG

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
TZC_DIR = os.path.join(DATA_ROOT, "t体脂秤", "Export")
D12_DIR = os.path.join(DATA_ROOT, "d12")
OUT_DIR = os.path.join(HERE, "..", "results")

VALID_TZC_COLS = ["1", "2", "9", "10", "11", "12"]
PH_PLACEHOLDER = 399.856934


# ==================== 通用工具 ====================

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


def load_tizhicheng_csv(path):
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
    arr = np.array(rows)
    col_index = [header.index(c) for c in VALID_TZC_COLS]
    data6 = arr[:, col_index].astype(float)
    for c in range(data6.shape[1]):
        mask = np.abs(data6[:, c] - PH_PLACEHOLDER) < 1e-2
        if mask.any():
            valid = ~mask
            if valid.any():
                data6[mask, c] = np.interp(
                    np.where(mask)[0], np.where(valid)[0], data6[valid, c]
                )
    data6 = data6 * 1000.0  # mV -> uV
    return data6, fs, subject_id


# ==================== 阶段1数据：d12肢体六导 → d12完整12导 ====================

def build_d12_limb_dataset(beats_per_seg=5, out_len=5000,
                            pad_before_ms=150, pad_after_ms=200,
                            min_len=2000, max_subjects=None):
    """d12 肢体六导(前6导) → d12 完整12导，同记录R波对齐切段。

    输入：d12 的 I,II,III,aVR,aVL,aVF（前6导）
    输出：d12 完整12导
    同一条记录，天然对齐。
    """
    d12_files = {_xml_id(f): f for f in glob.glob(os.path.join(D12_DIR, "*.xml"))}
    subjects = sorted(d12_files.keys())
    if max_subjects:
        subjects = subjects[:max_subjects]

    X6, Y, SID = [], [], []
    n_skip = 0
    for sid in subjects:
        leads12, _, _ = parse_ecg_xml(d12_files[sid])
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)  # (12, L)
        L = m12.shape[1]
        if L < min_len:
            continue

        # 输入 = 前6导（肢体导），输出 = 完整12导
        m6 = m12[:6, :]  # (6, L)

        r = _detect_r_waves(m12[0, :L], 1000.0)
        n = len(r) - beats_per_seg
        if n <= 0:
            n_skip += 1
            continue

        pad_before = int(pad_before_ms / 1000 * 1000)
        pad_after = int(pad_after_ms / 1000 * 1000)

        for i in range(0, n, beats_per_seg):
            s = max(r[i] - pad_before, 0)
            e = min(r[i + beats_per_seg] + pad_after, L)
            if e - s < min_len:
                continue
            X6.append(resample(m6[:, s:e], out_len, axis=1))   # (6, out_len)
            Y.append(resample(m12[:, s:e], out_len, axis=1))    # (12, out_len)
            SID.append(sid)

    if not X6:
        return {"X": None, "Y": None, "subjects": [], "subject_ids": [], "skipped": n_skip}

    X6 = np.stack(X6)
    Y = np.stack(Y)
    SID = np.array(SID)
    print(f"  阶段1数据: {len(X6)} 段, 被试 {len(subjects)} 个, 跳过 {n_skip}")
    return {
        "X": X6, "Y": Y,
        "subjects": subjects, "subject_ids": SID,
        "beats_per_seg": beats_per_seg, "out_len": out_len,
        "skipped": n_skip,
    }


# ==================== 阶段2数据：体脂秤六导 → d12完整12导 ====================

def build_tizhicheng_dataset(beats_per_seg=5, out_len=5000,
                              pad_before_ms=150, pad_after_ms=200,
                              min_len=2000, max_subjects=None):
    """体脂秤六导 → d12 完整12导，R波对齐切段。"""
    tzc_files = {}
    for f in sorted(glob.glob(os.path.join(TZC_DIR, "*.csv"))):
        try:
            data6, fs, sid = load_tizhicheng_csv(f)
            if sid:
                tzc_files[sid] = (data6, fs)
        except Exception as e:
            print(f"  跳过 {os.path.basename(f)}: {e}")

    d12_files = {_xml_id(f): f for f in glob.glob(os.path.join(D12_DIR, "*.xml"))}
    common = sorted(set(tzc_files.keys()) & set(d12_files.keys()))
    if max_subjects:
        common = common[:max_subjects]

    X6, Y, SID = [], [], []
    n_skip = 0
    for sid in common:
        data6, fs_tzc = tzc_files[sid]
        leads12, _, _ = parse_ecg_xml(d12_files[sid])
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)
        m6 = data6.T  # (6, N)

        L6 = m6.shape[1]
        L12 = m12.shape[1]
        if L6 < min_len or L12 < min_len:
            continue

        r6 = _detect_r_waves(m6[0, :L6], fs_tzc)
        r12 = _detect_r_waves(m12[0, :L12], 1000.0)
        n = min(len(r6), len(r12)) - beats_per_seg
        if n <= 0:
            n_skip += 1
            continue

        pb_tzc = int(pad_before_ms / 1000 * fs_tzc)
        pa_tzc = int(pad_after_ms / 1000 * fs_tzc)
        pb_12 = int(pad_before_ms / 1000 * 1000)
        pa_12 = int(pad_after_ms / 1000 * 1000)

        for i in range(0, n, beats_per_seg):
            s6 = max(r6[i] - pb_tzc, 0); e6 = min(r6[i + beats_per_seg] + pa_tzc, L6)
            s12 = max(r12[i] - pb_12, 0); e12 = min(r12[i + beats_per_seg] + pa_12, L12)
            if e6 - s6 < min_len or e12 - s12 < min_len:
                continue
            X6.append(resample(m6[:, s6:e6], out_len, axis=1))
            Y.append(resample(m12[:, s12:e12], out_len, axis=1))
            SID.append(sid)

    if not X6:
        return {"X": None, "Y": None, "subjects": [], "subject_ids": [], "skipped": n_skip}

    X6 = np.stack(X6); Y = np.stack(Y); SID = np.array(SID)
    print(f"  阶段2数据: {len(X6)} 段, 共同被试 {len(common)} 个, 跳过 {n_skip}")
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


def split_by_subject(X, Y, sids, val_ratio=0.2, seed=42):
    rng = np.random.RandomState(seed)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_ratio))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])
    return X[~val_mask], Y[~val_mask], X[val_mask], Y[val_mask]


# ==================== 训练函数 ====================

def train_stage(model, Xtr, Ytr, Xva, Yva, epochs, batch, lr, weight_decay,
                grad_clip, patience, device, tag, use_augment=True):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)

    best_cc = -1
    best_epoch = 0
    no_improve = 0
    best_path = os.path.join(OUT_DIR, f"wavenet_twostage_{tag}_best.pt")

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb = Xtr[idx].to(device); yb = Ytr[idx].to(device)
            if use_augment:
                xb = augment_batch(xb)
            opt.zero_grad()
            yp = model(xb)
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc_batch(yp, yb)) + mse_norm
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tot += loss.item(); nb += 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            yp_list = []
            for i in range(0, len(Xva), batch):
                yp_list.append(model(Xva[i:i + batch].to(device)).cpu())
            yp_all = torch.cat(yp_list, dim=0).numpy()
        cc_global, cc_per_lead = global_cc_numpy(yp_all, Yva.numpy())
        rmse_val = rmse(torch.from_numpy(yp_all), Yva).item()

        print(f"  epoch {ep+1}/{epochs}: loss={tot/nb:.4f}  val_CC={cc_global:.4f}"
              f"  RMSE={rmse_val:.1f}  (肢体={cc_per_lead[:6].mean():.3f}, 胸导={cc_per_lead[6:].mean():.3f})")

        if cc_global > best_cc:
            best_cc = cc_global
            best_epoch = ep + 1
            no_improve = 0
            torch.save(model.state_dict(), best_path)
        else:
            no_improve += 1
        if patience > 0 and no_improve >= patience:
            print(f"  Early stopping: 连续 {patience} epoch 无提升")
            break

    # 加载最佳权重
    model.load_state_dict(torch.load(best_path, weights_only=True))
    return model, best_cc, best_epoch, cc_per_lead, rmse_val


# ==================== 主流程 ====================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1_epochs", type=int, default=20)
    ap.add_argument("--stage2_epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--stage1_lr", type=float, default=3e-4)
    ap.add_argument("--stage2_lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--n_layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.stage1_epochs = 2
        args.stage2_epochs = 2
        args.batch = 8
        args.n_layers = 4

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    print(f"WaveNet: {args.n_layers}层, hidden={args.hidden}")
    os.makedirs(OUT_DIR, exist_ok=True)

    # ===== 阶段1：d12肢体六导 → d12完整12导 =====
    print("\n" + "=" * 60)
    print("阶段1：d12肢体六导 → d12完整12导（同记录预训练）")
    print("=" * 60)
    res1 = build_d12_limb_dataset(
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if args.quick else None,
    )
    if res1["X"] is None:
        print("错误：阶段1没有有效样本")
        return

    X1 = torch.from_numpy(res1["X"].astype(np.float32))
    Y1 = torch.from_numpy(res1["Y"].astype(np.float32))
    sids1 = res1["subject_ids"]
    Xtr1, Ytr1, Xva1, Yva1 = split_by_subject(X1, Y1, sids1)
    print(f"训练 {len(Xtr1)} / 验证 {len(Xva1)}")

    model = WaveNetECG(n_leads_in=6, hidden=args.hidden, n_layers=args.n_layers)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    rf = model.receptive_field()
    print(f"参数量: {n_params:,}, 感受野: {rf}点 ({rf/500:.1f}秒)")

    model, cc1, ep1, ccl1, rmse1 = train_stage(
        model, Xtr1, Ytr1, Xva1, Yva1,
        epochs=args.stage1_epochs, batch=args.batch, lr=args.stage1_lr,
        weight_decay=args.weight_decay, grad_clip=args.grad_clip,
        patience=args.patience, device=device, tag="stage1",
        use_augment=True,
    )
    print(f"\n阶段1完成: 最佳 CC={cc1:.4f} (epoch {ep1})")

    # ===== 阶段2：体脂秤六导 → d12完整12导（微调域适应） =====
    print("\n" + "=" * 60)
    print("阶段2：体脂秤六导 → d12完整12导（微调域适应）")
    print("=" * 60)
    res2 = build_tizhicheng_dataset(
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if args.quick else None,
    )
    if res2["X"] is None:
        print("错误：阶段2没有有效样本")
        return

    X2 = torch.from_numpy(res2["X"].astype(np.float32))
    Y2 = torch.from_numpy(res2["Y"].astype(np.float32))
    sids2 = res2["subject_ids"]
    Xtr2, Ytr2, Xva2, Yva2 = split_by_subject(X2, Y2, sids2)
    print(f"训练 {len(Xtr2)} / 验证 {len(Xva2)}")

    # 加载阶段1最佳权重（已经在model里了，因为train_stage返回时加载了最佳权重）
    print(f"已加载阶段1权重，开始微调 (lr={args.stage2_lr})")

    model, cc2, ep2, ccl2, rmse2 = train_stage(
        model, Xtr2, Ytr2, Xva2, Yva2,
        epochs=args.stage2_epochs, batch=min(args.batch, 16), lr=args.stage2_lr,
        weight_decay=args.weight_decay, grad_clip=args.grad_clip,
        patience=args.patience, device=device, tag="stage2_final",
        use_augment=True,
    )
    print(f"\n阶段2完成: 最佳 CC={cc2:.4f} (epoch {ep2})")

    # ===== 保存最终评估结果 =====
    eval_path = os.path.join(OUT_DIR, "wavenet_twostage_tizhicheng_evaluate.txt")
    with open(eval_path, "w", encoding="utf-8") as f:
        f.write(f"模型: WaveNet ({args.n_layers}层, hidden={args.hidden})\n")
        f.write(f"任务: 两阶段训练（d12肢体六导预训练 + 体脂秤微调）\n")
        f.write(f"参数量: {n_params:,}\n")
        f.write(f"感受野: {rf} 点 ({rf/500:.1f} 秒)\n")
        f.write(f"\n=== 阶段1：d12肢体六导 → d12完整12导 ===\n")
        f.write(f"训练样本: {len(Xtr1)}, 验证样本: {len(Xva1)}\n")
        f.write(f"最佳 epoch: {ep1}\n")
        f.write(f"全局 CC: {cc1:.4f}\n")
        f.write(f"RMSE: {rmse1:.2f} µV\n")
        f.write(f"肢体导平均 CC: {ccl1[:6].mean():.4f}\n")
        f.write(f"胸导平均 CC: {ccl1[6:].mean():.4f}\n")
        f.write(f"\n=== 阶段2：体脂秤六导 → d12完整12导（微调） ===\n")
        f.write(f"训练样本: {len(Xtr2)}, 验证样本: {len(Xva2)}\n")
        f.write(f"微调学习率: {args.stage2_lr}\n")
        f.write(f"最佳 epoch: {ep2}\n")
        f.write(f"全局 CC: {cc2:.4f}\n")
        f.write(f"RMSE: {rmse2:.2f} µV\n")
        f.write(f"RMSE 加分: {10 / (rmse2 / 70):.2f}\n")
        f.write(f"肢体导平均 CC: {ccl2[:6].mean():.4f}\n")
        f.write(f"胸导平均 CC: {ccl2[6:].mean():.4f}\n")
        f.write(f"\n各导联 CC（阶段2最终）:\n")
        lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        for name, cc in zip(lead_names, ccl2):
            f.write(f"  {name}: {cc:.4f}\n")

    print(f"\n{'='*60}")
    print(f"两阶段训练完成！")
    print(f"  阶段1（d12肢体六导预训练）: CC={cc1:.4f}")
    print(f"  阶段2（体脂秤微调域适应）:   CC={cc2:.4f}, RMSE={rmse2:.1f}")
    print(f"评估结果已保存: {eval_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
