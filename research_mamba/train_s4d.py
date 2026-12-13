# -*- coding: utf-8 -*-
"""train_s4d.py — 方案二阶梯实验 step1：S4D@5000 切段，同 mix1s 配方。

对照基线：VCGWaveNetE（mixs1_0）切段 val r = 0.3843（results txt）。
裁决线：噪声地板 0.005——S4D@5000 需 ≥0.3843 打平/胜出，才有资格上 step2 整段。

用法：
  python train_s4d.py --task mixsingle2twelve --tag s4d1 --seed 0 --epochs 60
产出（对齐 train.py 命名约定）：
  weights/vcg_s4d_{task}_{tag}_{seed}.pt / results/vcg_s4d_{task}_{tag}_{seed}.txt
"""
import os
import sys
import argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(os.path.dirname(HERE), "submission")
sys.path.insert(0, SUB)
sys.path.insert(0, HERE)

from train import (load_task, augment_batch, train_step_loss, cc_rmse_report,
                   INPUT_SCALE, WEIGHTS, RESULTS, LEAD_NAMES)
from s4d import VCGS4D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="mixsingle2twelve")
    ap.add_argument("--tag", default="s4d1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-augment", action="store_true",
                    help="关闭输入增强（对照敏感性用）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(WEIGHTS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    # ---- 数据：与 mixs1 完全同配方（seed=42 同划分，验证集可比）----
    Xtr, Ytr, Xva, Yva = load_task(args.task, seed=42)
    n_in = Xtr.shape[1]
    from torch.utils.data import DataLoader

    class _LazyDS(torch.utils.data.Dataset):
        def __init__(self, xs, ys):
            self.xs, self.ys = xs, ys

        def __len__(self):
            return len(self.xs)

        def __getitem__(self, i):
            return (torch.from_numpy(np.ascontiguousarray(self.xs[i])),
                    torch.from_numpy(np.ascontiguousarray(self.ys[i])))

    lazy = not torch.is_tensor(Xtr)
    train_loader = DataLoader(_LazyDS(Xtr, Ytr), batch_size=args.batch,
                              shuffle=True, num_workers=0) if lazy else None
    Xva_t = Xva if torch.is_tensor(Xva) else torch.from_numpy(np.ascontiguousarray(Xva))
    Yva_t = Yva if torch.is_tensor(Yva) else torch.from_numpy(np.ascontiguousarray(Yva))

    model = VCGS4D(n_in, d=128, n_layers=12).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"设备 {device} | 任务 {args.task} | 模型 VCGS4D（d=128, 12 层）| "
          f"输入 {n_in} 导 | 参数 {n_params:,}")
    print(f"训练 {len(Xtr)} 段 / 验证 {len(Xva_t)} 段 | 对照基线 mixs1_0 val r=0.3843")
    print(f"τ 谱：25→2500 点（50ms→5s），LTI 软记忆；FFT 并行，无外部依赖")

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
        if lazy:
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                if not args.no_augment:
                    xb = augment_batch(xb, args.task)
                opt.zero_grad()
                with torch.autocast("cuda"):
                    yp = model(xb).float()
                    loss, cc = train_step_loss(yp, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot_loss += loss.item(); tot_cc += cc.item(); nb += 1
        else:
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm), args.batch):
                idx = perm[i:i + args.batch]
                xb = torch.stack([torch.from_numpy(np.ascontiguousarray(Xtr[j]))
                                  for j in idx]).to(device)
                yb = torch.stack([torch.from_numpy(np.ascontiguousarray(Ytr[j]))
                                  for j in idx]).to(device)
                if not args.no_augment:
                    xb = augment_batch(xb, args.task)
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
            for i in range(0, len(Xva_t), args.batch):
                with torch.autocast("cuda"):
                    yp_list.append(model(
                        Xva_t[i:i + args.batch].to(device)).float().cpu())
        yp_all = torch.cat(yp_list, dim=0).numpy()
        r, ccs, rmse_m, bonus = cc_rmse_report(yp_all, Yva_t.numpy(), args.task)
        print(f"ep {ep+1:02d} loss {tot_loss/nb:.4f} trainCC {tot_cc/nb:.4f} | "
              f"val r={r:.4f} 肢体={ccs[1:6].mean():.3f} 胸导={ccs[6:].mean():.3f} "
              f"RMSE缺={rmse_m:.0f}µV", flush=True)
        if r > best_r:
            best_r, best_ep, no_imp = r, ep + 1, 0
            torch.save(model.state_dict(),
                       os.path.join(WEIGHTS,
                                    f"vcg_s4d_{args.task}_{args.tag}_{args.seed}.pt"))
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"早停 ep {ep+1}")
                break

    txt = os.path.join(RESULTS, f"vcg_s4d_{args.task}_{args.tag}_{args.seed}.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write(f"VCGS4D（S4D-Lin 主干，FFT 并行）| task={args.task}\n")
        f.write(f"验证段 {len(Xva_t)} | 最佳 epoch {best_ep}\n")
        f.write(f"全导联平均 CC (r): {best_r:.4f}（WaveNet 基线 0.3843，"
                f"Δ{best_r - 0.3843:+.4f}）\n")
        f.write(f"肢体导平均 CC: {ccs[1:6].mean():.4f} | 胸导平均 CC: {ccs[6:].mean():.4f}\n")
        f.write(f"缺失导联 RMSE: {rmse_m:.2f} µV\n每导联 CC:\n")
        for i, l in enumerate(LEAD_NAMES):
            f.write(f"  {l}: {ccs[i]:.4f}\n")
    print(f"\n最佳 val r={best_r:.4f} @ ep{best_ep}（基线 0.3843，Δ{best_r-0.3843:+.4f}）")
    print(f"已保存 → {os.path.basename(txt)}")


if __name__ == "__main__":
    main()
