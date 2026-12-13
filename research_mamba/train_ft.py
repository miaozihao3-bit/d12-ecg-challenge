# -*- coding: utf-8 -*-
"""train_ft.py — 两阶段第二阶段：PTB 预训练主干 → 华为 mix1s 微调

架构依据（研究报告方案三 + 夜间结论修订）：v13 直接混合 PTB+华为进一个训练失败
（分布冲突→切段赢整段输）；两阶段隔离 = 架构化解——第一阶段 PTB-XL 学通用形态
（train_ptb.py，19601 段），第二阶段华为 mix1s（7261 段，含 2886 真实手表异步段）
微调做域适配。整段路线三个根因之一即"缺真实手表域"，mix1s 正是补它的。
与交付 v15 的工作流差：主干不 from-scratch，而是 PTB 预训练权重接力。

数据：mix1s_npy（华为 µV，I导→12导，5000 点，7261 段）+ PTB-XL 已有权重
模型：VCGWaveNetE（同交付主干，strict 加载 PTB 权重）
蓝屏防御：memmap 惰性（train.load_task 已是 npy memmap 惰性）+ --safe 纯 fp32

产出：weights/vcg_wavenet_mix_ft_{tag}_{seed}.pt
用法：
  python train_ft.py --init weights/vcg_wavenet_ptb_ptb1_0.pt --epochs 30 --safe
"""
import os
import sys
import argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(os.path.dirname(HERE), "submission")
sys.path.insert(0, SUB)

from train import (load_task, train_step_loss, cc_rmse_report,
                   WEIGHTS, RESULTS)
from models import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="PTB 预训练权重路径")
    ap.add_argument("--tag", default="ft1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--safe", action="store_true",
                    help="安全模式：禁 cuDNN + 纯 float32（蓝屏防御）")
    ap.add_argument("--no-autocast", action="store_true",
                    help="禁用混合精度（纯 float32，防 fp16 驱动路径；保留 cuDNN 提速）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.safe:
        torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(WEIGHTS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    Xtr, Ytr, Xva, Yva = load_task("mixsingle2twelve", seed=42)
    print(f"设备 {device} | 华为 mix1s 微调（PTB 预训练接力）| 训练 {len(Xtr)} / "
          f"验证 {len(Xva)}", flush=True)

    # load_task 对 mix1s 返回 _MmapLazy 惰性视图（numpy，µV 需 /1000）。
    # 与 train.py 主脚本同款：DataLoader + numpy→tensor 包装，杜绝整阵物化。
    lazy = not torch.is_tensor(Xtr)
    if lazy:
        from torch.utils.data import DataLoader

        class _LazyDS(torch.utils.data.Dataset):
            def __init__(self, xs, ys):
                self.xs, self.ys = xs, ys

            def __len__(self):
                return len(self.xs)

            def __getitem__(self, i):
                return (torch.from_numpy(np.ascontiguousarray(self.xs[i])),
                        torch.from_numpy(np.ascontiguousarray(self.ys[i])))

        train_loader = DataLoader(_LazyDS(Xtr, Ytr), batch_size=args.batch,
                                  shuffle=True, num_workers=0, drop_last=False)
    else:
        class _ArrDS(torch.utils.data.Dataset):
            def __init__(self, xs, ys):
                self.xs, self.ys = xs, ys

            def __len__(self):
                return len(self.xs)

            def __getitem__(self, i):
                return self.xs[i], self.ys[i]

        train_loader = DataLoader(_ArrDS(Xtr, Ytr), batch_size=args.batch,
                                  shuffle=True, num_workers=0, drop_last=False)
    n_batches_per_ep = len(train_loader)

    model = build_model("vcg_wavenet_e", 1, hidden=128, n_layers=12).to(device)
    sd = torch.load(args.init, map_location="cpu")
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"加载 {args.init} | missing {len(miss)} / unexpected {len(unexp)} "
          f"({miss[:3]})", flush=True)
    print(f"参数 {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    def ctx():
        return (__import__("contextlib").nullcontext()
                if (args.safe or args.no_autocast) else torch.autocast("cuda"))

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
        for xb, yb in train_loader:
            xb = xb.to(device); yb = yb.to(device)
            opt.zero_grad()
            with ctx():
                yp = model(xb).float()
                loss, cc = train_step_loss(yp, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item(); tot_cc += cc.item(); nb += 1
            if nb % 50 == 0:
                print(f"  ep{ep+1} b{nb}/{n_batches_per_ep} loss {tot_loss/nb:.4f}", flush=True)
        sched.step()

        model.eval()
        yp_list = []
        with torch.no_grad():
            for i in range(0, len(Xva), args.batch):
                with ctx():
                    yp_list.append(model(Xva[i:i + args.batch].to(device)).float().cpu())
        yp_all = torch.cat(yp_list, dim=0).numpy()
        r, ccs, rmse_m, _ = cc_rmse_report(yp_all, Yva.numpy(), "single2twelve")
        print(f"ep {ep+1:02d} loss {tot_loss/nb:.4f} trainCC {tot_cc/nb:.4f} | "
              f"val r={r:.4f} 肢体={ccs[1:6].mean():.3f} 胸导={ccs[6:].mean():.3f} "
              f"RMSE缺={rmse_m:.0f}µV", flush=True)
        if r > best_r:
            best_r, best_ep, no_imp = r, ep + 1, 0
            torch.save(model.state_dict(),
                       os.path.join(WEIGHTS, f"vcg_wavenet_mix_ft_{args.tag}_{args.seed}.pt"))
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"早停 ep {ep+1}")
                break

    txt = os.path.join(RESULTS, f"vcg_wavenet_mix_ft_{args.tag}_{args.seed}.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write(f"华为 mix1s 微调（PTB 预训练接力 init={os.path.basename(args.init)}）"
                f"| 最佳 ep {best_ep}\n全导联平均 CC (r): {best_r:.4f}\n")
        f.write(f"肢体导平均 CC: {ccs[1:6].mean():.4f} | "
                f"胸导平均 CC: {ccs[6:].mean():.4f}\n"
                f"缺失导联 RMSE: {rmse_m:.2f} µV\n")
    print(f"\n最佳 val r={best_r:.4f} @ ep{best_ep} | 已保存")


if __name__ == "__main__":
    main()