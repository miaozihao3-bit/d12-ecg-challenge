"""train_twostage_d6.py —— 两阶段训练：d12预训练 + d6微调泛化

阶段1：d12 肢体六导 → d12 完整12导（同记录预训练，学通用映射）
阶段2：d6 肢体六导 → d12 完整12导（微调泛化，适应两次采集的不对齐）

用法:
  python train_twostage_d6.py --stage1_epochs 20 --stage2_epochs 20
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
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
D12_DIR = os.path.join(DATA_ROOT, "d12")
D6_DIR = os.path.join(DATA_ROOT, "d6")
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


# ==================== 阶段1数据：d12肢体六导→完整12导（同记录） ====================

def build_d12_pretrain_dataset(beats_per_seg=5, out_len=5000,
                                 pad_before_ms=150, pad_after_ms=200,
                                 min_len=2000, max_subjects=None):
    """d12 肢体六导 → 完整12导，同记录R波对齐切段。
    返回: {X: (N,6,out_len) 肢体导, Y: (N,12,out_len) 完整12导, subjects, subject_ids}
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
            n_skip += 1
            continue
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)
        if m12 is None or m12.shape[1] < min_len:
            n_skip += 1
            continue

        m_limb = m12[:6, :]   # 肢体六导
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
            Y.append(resample(m12[:, s:e], out_len, axis=1))
            SID.append(sid)

    if not X:
        return {"X": None, "Y": None, "subjects": [], "subject_ids": [], "skipped": n_skip}

    X = np.stack(X); Y = np.stack(Y); SID = np.array(SID)
    print(f"阶段1样本: {len(X)} 段, 跳过被试: {n_skip}")
    return {"X": X, "Y": Y, "subjects": sorted(set(SID.tolist())), "subject_ids": SID, "skipped": n_skip}


# ==================== 阶段2数据：d6肢体六导→d12完整12导（两次采集） ====================

def build_d6_finetune_dataset(beats_per_seg=5, out_len=5000,
                                pad_before_ms=150, pad_after_ms=200,
                                min_len=2000, max_subjects=None):
    """d6 肢体六导 → d12 完整12导，按被试配对，R波对齐切段。
    返回: {X: (N,6,out_len) d6肢体导, Y: (N,12,out_len) d12完整12导, subjects, subject_ids}
    """
    d6_files = {_xml_id(f): f for f in glob.glob(os.path.join(D6_DIR, "*.xml"))}
    d12_files = {_xml_id(f): f for f in glob.glob(os.path.join(D12_DIR, "*.xml"))}
    common = sorted(set(d6_files.keys()) & set(d12_files.keys()))
    if max_subjects:
        common = common[:max_subjects]
    print(f"d6: {len(d6_files)}, d12: {len(d12_files)}, 共同被试: {len(common)}")

    X, Y, SID = [], [], []
    n_skip = 0
    for sid in common:
        try:
            leads6, _, _ = parse_ecg_xml(d6_files[sid])
            leads12, _, _ = parse_ecg_xml(d12_files[sid])
        except Exception as e:
            n_skip += 1
            continue

        m6 = _write_leads_matrix(leads6, LEAD_ORDER_12, 120000)
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)
        if m6 is None or m12 is None:
            n_skip += 1
            continue
        if m6.shape[1] < min_len or m12.shape[1] < min_len:
            n_skip += 1
            continue

        m6_limb = m6[:6, :]   # d6肢体六导（V1-V6全0占位，取前6导）
        r6 = _detect_r_waves(m6_limb[0, :], 1000.0)
        r12 = _detect_r_waves(m12[0, :], 1000.0)
        n = min(len(r6), len(r12)) - beats_per_seg
        if n <= 0:
            n_skip += 1
            continue

        pb = int(pad_before_ms / 1000 * 1000)
        pa = int(pad_after_ms / 1000 * 1000)

        for i in range(0, n, beats_per_seg):
            s6 = max(r6[i] - pb, 0); e6 = min(r6[i + beats_per_seg] + pa, m6.shape[1])
            s12 = max(r12[i] - pb, 0); e12 = min(r12[i + beats_per_seg] + pa, m12.shape[1])
            if e6 - s6 < min_len or e12 - s12 < min_len:
                continue
            X.append(resample(m6_limb[:, s6:e6], out_len, axis=1))
            Y.append(resample(m12[:, s12:e12], out_len, axis=1))
            SID.append(sid)

    if not X:
        return {"X": None, "Y": None, "subjects": [], "subject_ids": [], "skipped": n_skip}

    X = np.stack(X); Y = np.stack(Y); SID = np.array(SID)
    print(f"阶段2样本: {len(X)} 段, 跳过被试: {n_skip}")
    return {"X": X, "Y": Y, "subjects": common, "subject_ids": SID, "skipped": n_skip}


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


# ==================== 训练一个阶段 ====================

def train_stage(model, Xtr, Ytr, Xva, Yva, epochs, batch, lr, weight_decay,
                patience, grad_clip, device, stage_name, save_path):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)

    best_cc = -1
    best_epoch = 0
    no_improve = 0

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), batch):
            batch_idx = perm[i:i + batch]
            xb = Xtr[batch_idx].to(device); yb = Ytr[batch_idx].to(device)
            xb_aug = augment_batch(xb)
            opt.zero_grad()
            yp = model(xb_aug)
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

        limb_cc = cc_per_lead[:6].mean() if len(cc_per_lead) >= 6 else 0
        chest_cc = cc_per_lead[6:].mean() if len(cc_per_lead) >= 12 else 0

        print(f"epoch {ep+1}/{epochs}: loss={tot/nb:.4f}  val_CC={cc_global:.4f}"
              f"  RMSE={rmse_val:.1f}  (肢体={limb_cc:.3f}, 胸导={chest_cc:.3f})")

        if cc_global > best_cc:
            best_cc = cc_global
            best_epoch = ep + 1
            no_improve = 0
            torch.save(model.state_dict(), save_path)
        else:
            no_improve += 1
        if patience > 0 and no_improve >= patience:
            print(f"Early stopping: 连续 {patience} epoch 无提升")
            break

    # 加载最佳权重
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    return best_cc, best_epoch, cc_per_lead, rmse_val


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
    ap.add_argument("--tag", default="twostage_d6")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.stage1_epochs = 2
        args.stage2_epochs = 2
        args.batch = 8
        args.n_layers = 4

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    print("=" * 60)
    print("两阶段训练：d12预训练 + d6微调泛化")
    print("=" * 60)

    # 阶段1数据
    print("\n[阶段1] 加载 d12 预训练数据...")
    res1 = build_d12_pretrain_dataset(
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if args.quick else None,
    )
    if res1["X"] is None:
        print("错误：阶段1没有有效样本")
        return

    X1 = torch.from_numpy(res1["X"].astype(np.float32))
    Y1 = torch.from_numpy(res1["Y"].astype(np.float32))
    sids1 = res1["subject_ids"]

    rng = np.random.RandomState(42)
    uniq1 = sorted(set(sids1.tolist()))
    rng.shuffle(uniq1)
    n_val1 = max(1, int(len(uniq1) * 0.2))
    val_sids1 = set(uniq1[:n_val1])
    val_mask1 = np.array([s in val_sids1 for s in sids1])
    X1tr, Y1tr = X1[~val_mask1], Y1[~val_mask1]
    X1va, Y1va = X1[val_mask1], Y1[val_mask1]
    print(f"阶段1: 训练 {len(X1tr)} / 验证 {len(X1va)}")

    # 创建模型
    print("\n创建模型...")
    model = WaveNetECG(n_leads_in=6, hidden=args.hidden, n_layers=args.n_layers)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    rf = model.receptive_field()
    print(f"参数量: {n_params:,}, 感受野: {rf}点 ({rf/500:.1f}秒)")

    os.makedirs(OUT_DIR, exist_ok=True)
    stage1_path = os.path.join(OUT_DIR, f"wavenet_{args.tag}_stage1_best.pt")

    # 阶段1训练
    print("\n" + "=" * 60)
    print("阶段1：d12肢体六导 → d12完整12导（同记录预训练）")
    print("=" * 60)
    cc1, ep1, cc_per1, rmse1 = train_stage(
        model, X1tr, Y1tr, X1va, Y1va,
        epochs=args.stage1_epochs, batch=args.batch, lr=args.stage1_lr,
        weight_decay=args.weight_decay, patience=args.patience,
        grad_clip=args.grad_clip, device=device, stage_name="stage1",
        save_path=stage1_path,
    )
    print(f"\n阶段1完成: 最佳 CC={cc1:.4f} (epoch {ep1})")

    # 阶段2数据
    print("\n" + "=" * 60)
    print("阶段2：d6肢体六导 → d12完整12导（微调泛化）")
    print("=" * 60)
    res2 = build_d6_finetune_dataset(
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if args.quick else None,
    )
    if res2["X"] is None:
        print("错误：阶段2没有有效样本")
        return

    X2 = torch.from_numpy(res2["X"].astype(np.float32))
    Y2 = torch.from_numpy(res2["Y"].astype(np.float32))
    sids2 = res2["subject_ids"]

    uniq2 = sorted(set(sids2.tolist()))
    rng.shuffle(uniq2)
    n_val2 = max(1, int(len(uniq2) * 0.2))
    val_sids2 = set(uniq2[:n_val2])
    val_mask2 = np.array([s in val_sids2 for s in sids2])
    X2tr, Y2tr = X2[~val_mask2], Y2[~val_mask2]
    X2va, Y2va = X2[val_mask2], Y2[val_mask2]
    print(f"阶段2: 训练 {len(X2tr)} / 验证 {len(X2va)}")

    # 阶段2训练（微调）
    stage2_path = os.path.join(OUT_DIR, f"wavenet_{args.tag}_stage2_final_best.pt")
    cc2, ep2, cc_per2, rmse2 = train_stage(
        model, X2tr, Y2tr, X2va, Y2va,
        epochs=args.stage2_epochs, batch=args.batch, lr=args.stage2_lr,
        weight_decay=args.weight_decay, patience=args.patience,
        grad_clip=args.grad_clip, device=device, stage_name="stage2",
        save_path=stage2_path,
    )
    print(f"\n阶段2完成: 最佳 CC={cc2:.4f} (epoch {ep2})")

    # 保存评估结果
    eval_path = os.path.join(OUT_DIR, f"wavenet_{args.tag}_evaluate.txt")
    with open(eval_path, "w", encoding="utf-8") as f:
        f.write(f"模型: WaveNet ({args.n_layers}层, hidden={args.hidden})\n")
        f.write(f"任务: 两阶段训练（d12预训练 + d6微调泛化）\n")
        f.write(f"参数量: {n_params:,}\n")
        f.write(f"感受野: {rf}点 ({rf/500:.1f}秒)\n\n")

        f.write("=== 阶段1：d12肢体六导 → d12完整12导（同记录预训练） ===\n")
        f.write(f"训练样本: {len(X1tr)}, 验证样本: {len(X1va)}\n")
        f.write(f"最佳 epoch: {ep1}\n")
        f.write(f"全局 CC: {cc1:.4f}\n")
        f.write(f"RMSE: {rmse1:.2f} µV\n")
        f.write(f"肢体导平均 CC: {cc_per1[:6].mean():.4f}\n")
        f.write(f"胸导平均 CC: {cc_per1[6:].mean():.4f}\n\n")

        f.write("=== 阶段2：d6肢体六导 → d12完整12导（微调泛化） ===\n")
        f.write(f"训练样本: {len(X2tr)}, 验证样本: {len(X2va)}\n")
        f.write(f"微调学习率: {args.stage2_lr}\n")
        f.write(f"最佳 epoch: {ep2}\n")
        f.write(f"全局 CC: {cc2:.4f}\n")
        f.write(f"RMSE: {rmse2:.2f} µV\n")
        f.write(f"RMSE 加分: {10 / (rmse2 / 70):.2f}\n")
        f.write(f"肢体导平均 CC: {cc_per2[:6].mean():.4f}\n")
        f.write(f"胸导平均 CC: {cc_per2[6:].mean():.4f}\n\n")

        f.write("各导联 CC（阶段2最终）:\n")
        for name, cc in zip(LEAD_ORDER_12, cc_per2):
            f.write(f"  {name}: {cc:.4f}\n")

    print("\n" + "=" * 60)
    print("两阶段训练完成！")
    print(f"  阶段1（d12预训练）: CC={cc1:.4f}")
    print(f"  阶段2（d6微调泛化）: CC={cc2:.4f}, RMSE={rmse2:.1f}")
    print(f"评估结果已保存: {eval_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
