# -*- coding: utf-8 -*-
"""train_s4d_whole.py — 方案二 step2：S4D 整段训练（20000 / 60000 点）。

数据：research_mamba/data/whole_d12.npz（d12-I → 12 导，60000 点 @500Hz）。
验证：官方口径——整段逐导 Pearson（同 official_cc），seed42 20% 被试划分。

用法：
  python train_s4d_whole.py --win 20000 --tag s4d_w20 --epochs 30 --batch 4
  python train_s4d_whole.py --win 60000 --tag s4d_w60 --epochs 20 --batch 2

对照：切段拼接交付版官方 0.7988 / S 协议 0.7948——整段若 ≥0.79 级即证明
"口径缝由范式消除"（质量潜力 4/5 兑现）；若大幅低于 0.75 → LTI 长程建模
在 7261 段数据上不敌小窗+拼接，转方案一拍级调度。
"""
import os
import sys
import argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(os.path.dirname(HERE), "submission")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, SUB)

from train import train_step_loss, cc_rmse_report, INPUT_SCALE, WEIGHTS, RESULTS, LEAD_NAMES
from s4d import VCGS4D

DATA = os.path.join(HERE, "data", "whole_d12.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=int, default=20000, choices=[20000, 60000])
    ap.add_argument("--tag", default="s4d_w20")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(WEIGHTS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    # ---- 整段数据 + seed42 20% 被试验证（与 mix1s 同一 seed 划分惯例）----
    d = np.load(DATA)
    X, Y, sids = d["X"], d["Y"], d["sids"]                 # µV
    rng = np.random.RandomState(42)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * 0.2))
    val_sids = set(uniq[:n_val])
    vm = np.array([s in val_sids for s in sids])
    ti = np.where(~vm)[0]
    L = args.win
    # 整段固定窗口：取每段前 L 点（60000 窗则全段）
    Xtr = torch.from_numpy(np.ascontiguousarray(X[ti][:, :, :L])) / INPUT_SCALE
    Ytr = torch.from_numpy(np.ascontiguousarray(Y[ti][:, :, :L])) / INPUT_SCALE
    Xva = torch.from_numpy(np.ascontiguousarray(X[vm][:, :, :L])) / INPUT_SCALE
    Yva = torch.from_numpy(np.ascontiguousarray(Y[vm][:, :, :L])) / INPUT_SCALE
    n_in = Xtr.shape[1]
    print(f"设备 {device} | 窗 {L} 点 @500Hz（{L/500:.0f}s）| 训练 {len(Xtr)} 段 / 验证 {len(Xva)} 段")

    model = VCGS4D(n_in, d=128, n_layers=12).to(device)
    print(f"模型 VCGS4D 参数 {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    def lr_at(ep):
        if ep < args.warmup:
            return (ep + 1) / args.warmup
        t = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    best_r, best_ep, no_imp = -1.0, 0, 0
    for ep in range(args.epochs):
        model.train()
        tot_loss, tot_cc, nb = 0.0, 0.0, 0
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb = Xtr[idx].to(device); yb = Ytr[idx].to(device)
            opt.zero_grad()
            with torch.autocast("cuda"):
                yp = model(xb).float()
                loss, cc = train_step_loss(yp, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item(); tot_cc += cc.item(); nb += 1
        sched.step()

        model.eval()
        yp_list = []
        with torch.no_grad():
            for i in range(0, len(Xva), args.batch):
                with torch.autocast("cuda"):
                    yp_list.append(model(Xva[i:i + args.batch].to(device)).float().cpu())
        yp_all = torch.cat(yp_list, dim=0).numpy()
        r, ccs, rmse_m, bonus = cc_rmse_report(yp_all, Yva.numpy(), "single2twelve")
        print(f"ep {ep+1:02d} loss {tot_loss/nb:.4f} trainCC {tot_cc/nb:.4f} | "
              f"val r={r:.4f} 肢体={ccs[1:6].mean():.3f} 胸导={ccs[6:].mean():.3f} "
              f"RMSE缺={rmse_m:.0f}µV", flush=True)
        if r > best_r:
            best_r, best_ep, no_imp = r, ep + 1, 0
            torch.save(model.state_dict(),
                       os.path.join(WEIGHTS, f"vcg_s4d_whole_{args.win}_{args.tag}_{args.seed}.pt"))
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"早停 ep {ep+1}")
                break

    txt = os.path.join(RESULTS, f"vcg_s4d_whole_{args.win}_{args.tag}_{args.seed}.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write(f"VCGS4D 整段 {args.win} 点（{args.win/500:.0f}s）| 训练 {len(Xtr)} 段\n")
        f.write(f"验证 {len(Xva)} 段 | 最佳 epoch {best_ep}\n")
        f.write(f"全导联平均 CC (r): {best_r:.4f}\n")
        f.write(f"肢体导平均 CC: {ccs[1:6].mean():.4f} | 胸导平均 CC: {ccs[6:].mean():.4f}\n")
        f.write(f"缺失导联 RMSE: {rmse_m:.2f} µV\n每导联 CC:\n")
        for i, l in enumerate(LEAD_NAMES):
            f.write(f"  {l}: {ccs[i]:.4f}\n")
    print(f"\n最佳 val r={best_r:.4f} @ ep{best_ep}（交付版 S 0.7948 / 官方 0.7988）")
    print(f"已保存 → {os.path.basename(txt)}")


if __name__ == "__main__":
    main()
