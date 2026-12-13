# -*- coding: utf-8 -*-
"""train_ptb.py — 外部数据集尝试 A：PTB-XL 整段主干预训练（19601 段 I→12）

依据（研究报告方案三 + 夜间讨论）：v13 失败于"直接混合进一个训练"（分布冲突
切段赢整段输）；两阶段隔离（PTB 学通用形态 → 华为学域）是架构化解法。
本脚本 = 第一阶段：PTB-XL 预训练 WaveNet 整段主干。

数据：ptbxl_d6.npz（19601 段，X6 六导 mV / Y 12导 mV，5000 点 10s @500Hz）
  → 取 I 导（X6[:, :1]，mV）→ 模型训练尺度即 mV（与交付模型一致）

蓝屏防御（2026-10-26 四连 0x13A 根因）：PTB Y 整阵物化 = 4.7GB ×2（×1000 与
astype）→ 内存峰值 ~9.4GB 直逼 16GB → Windows 内核堆崩溃。修复：memmap 惰性
逐 batch 切片（同 v15 的 _MmapLazy 已验证几十小时零崩溃），零大物化、
--safe（纯 fp32+禁 cuDNN）双保险。gpu_probe.py 已实证 GPU 基础计算 60s 稳定。

模型：VCGWaveNetE（同交付主干），seed42 20% 被试验证
产出：weights/vcg_wavenet_ptb_{tag}_{seed}.pt（供华为微调第二阶段）

用法：
  python train_ptb.py --epochs 30 --batch 32 --tag ptb1 --safe
"""
import os
import sys
import argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(os.path.dirname(HERE), "submission")
sys.path.insert(0, SUB)

from train import (train_step_loss, cc_rmse_report, WEIGHTS,
                   RESULTS, LEAD_NAMES)
from models import build_model

PTB = os.path.join(SUB, "data", "ptbxl_d6.npz")
INPUT_SCALE = 1000.0   # 与 train.py 常量一致；PTB 已是 mV 无需缩放


class _PtbLazy:
    """memmap 惰性索引视图：mX(19601,6,5000) → I 导列；mY(19601,12,5000) mV。
    仅按需取整 batch 切片（约 batch×12×5000×4B≈2MB），绝不整阵物化。"""

    def __init__(self, X6, Y, idx):
        self.X6, self.Y, self.idx = X6, Y, idx

    def __len__(self):
        return len(self.idx)

    def batch(self, bi):
        """返回该 batch 的 (x_mV, y_mV) —— 只用 I 导列。"""
        rows = self.idx[bi]
        x = np.ascontiguousarray(self.X6[rows, :1].astype(np.float32, copy=False))
        # astype(copy=False) 在 float32 memmap 上仅返回视图；行子集仍按需读
        y = np.ascontiguousarray(self.Y[rows].astype(np.float32, copy=False))
        return torch.from_numpy(x), torch.from_numpy(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ptb1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-autocast", action="store_true",
                    help="禁用混合精度（纯 float32，防 fp16 驱动路径）")
    ap.add_argument("--safe", action="store_true",
                    help="安全模式：禁 cuDNN + 纯 float32（默认建议开，蓝屏防御）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.safe or args.no_autocast:
        torch.backends.cudnn.enabled = False       # 原生卷积路径（蓝屏防御）
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(WEIGHTS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    # ---- PTB-XL：memmap 惰性加载（关键：绝不整阵物化，防 0x13A）----
    d = np.load(PTB, mmap_mode="r")
    X6, Y, sids = d["X6"], d["Y"], d["sids"]      # 全 memmap，mV float32
    rng = np.random.RandomState(42)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * 0.2))
    val_sids = set(uniq[:n_val])
    vm = np.array([s in val_sids for s in sids])
    ti = np.where(~vm)[0]
    vi = np.where(vm)[0]
    tr = _PtbLazy(X6, Y, ti)
    # 验证集一次性物化（~0.94GB，16GB 内存安全）：保障评估逻辑简单稳定
    Xva = torch.from_numpy(
        np.ascontiguousarray(X6[vi, :1].astype(np.float32, copy=False)))
    Yva = np.ascontiguousarray(Y[vi].astype(np.float32, copy=False))
    print(f"设备 {device} | PTB-XL I→12（mV，训练集 memmap 惰性｜验证 ~0.94GB 物化）"
          f"| 训练 {len(tr)} 段 / 验证 {len(vi)} 段", flush=True)

    model = build_model("vcg_wavenet_e", 1, hidden=128, n_layers=12).to(device)
    print(f"参数 {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    def ctx():
        # 蓝屏防御：safe/no-autocast → 纯 float32
        if args.safe or args.no_autocast:
            return __import__("contextlib").nullcontext()
        return torch.autocast("cuda")

    def lr_at(ep):
        if ep < args.warmup:
            return (ep + 1) / args.warmup
        t = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best_r, best_ep, no_imp = -1.0, 0, 0
    nb_batches = len(tr) // args.batch
    for ep in range(args.epochs):
        model.train()
        tot_loss, tot_cc, nb = 0.0, 0.0, 0
        perm = torch.randperm(len(tr))
        for b in range(0, len(perm), args.batch):
            bi = perm[b:b + args.batch]
            xb, yb = tr.batch(bi)
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad()
            with ctx():
                yp = model(xb).float()
                loss, cc = train_step_loss(yp, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item(); tot_cc += cc.item(); nb += 1
            if nb % 100 == 0:
                print(f"  ep{ep+1} b{nb}/{nb_batches} loss {tot_loss/nb:.4f}", flush=True)
        sched.step()

        model.eval()
        yp_list = []
        with torch.no_grad():
            for b in range(0, len(Xva), args.batch):
                with ctx():
                    yp_list.append(model(Xva[b:b + args.batch].to(device)).float().cpu())
        yp_all = torch.cat(yp_list, dim=0).numpy()
        r, ccs, rmse_m, _ = cc_rmse_report(yp_all, Yva, "single2twelve")
        print(f"ep {ep+1:02d} loss {tot_loss/nb:.4f} trainCC {tot_cc/nb:.4f} | "
              f"val r={r:.4f} 肢体={ccs[1:6].mean():.3f} 胸导={ccs[6:].mean():.3f} "
              f"RMSE缺={rmse_m:.0f}µV", flush=True)
        if r > best_r:
            best_r, best_ep, no_imp = r, ep + 1, 0
            torch.save(model.state_dict(),
                       os.path.join(WEIGHTS,
                                    f"vcg_wavenet_ptb_{args.tag}_{args.seed}.pt"))
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"早停 ep {ep+1}")
                break

    txt = os.path.join(RESULTS, f"vcg_wavenet_ptb_{args.tag}_{args.seed}.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write(f"PTB-XL 预训练（I→12，19601 段 mV，memmap 惰性）| 最佳 ep {best_ep}\n")
        f.write(f"全导联平均 CC (r): {best_r:.4f}\n")
        f.write(f"肢体导平均 CC: {ccs[1:6].mean():.4f} | "
                f"胸导平均 CC: {ccs[6:].mean():.4f}\n")
        f.write(f"缺失导联 RMSE: {rmse_m:.2f} µV\n每导联 CC:\n")
        for i, l in enumerate(LEAD_NAMES):
            f.write(f"  {l}: {ccs[i]:.4f}\n")
    print(f"\n最佳 val r={best_r:.4f} @ ep{best_ep} | "
          f"已保存 → {os.path.basename(txt)}")


if __name__ == "__main__":
    main()