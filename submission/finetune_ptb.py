"""finetune_ptb.py — 两阶段迁移：PTB-XL 预训练 → 华为数据微调

阶段路线（2026-09-29 实验设计）：
  Phase 1（ptbxl-only 预训练）：纯 PTB-XL 同步采集数据学「6导→12导 形态映射」
      → 3 epoch 即 r=0.81（华为数据只有 0.43）——证明架构上限被华为数据伪影压制
  Phase 2（本脚本）：加载 PTB 预训练权重 → 华为训练集微调（小 lr）
      → 预期：形态先验 + 华为域对齐，突破 0.4271

用法：
  python finetune_ptb.py --task six2twelve --kind vcg_wavenet_e \
      --pretrained weights/vcg_wavenet_e_six2twelve_ptbpre_0.pt --tag ptbft1
  python finetune_ptb.py --task six2twelve --kind vcg_wavenet_e \
      --pretrained weights/vcg_wavenet_e_six2twelve_ptbpre_0.pt --tag ptbft1 \
      --extra-ptbxl   # 也可联合微调（华为 + PTB 混合）
"""
import os
import sys
import argparse
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from models import build_model, LEAD_NAMES  # noqa: E402
from train import (load_task, augment_batch, cc_rmse_report,
                   train_step_loss, LOSS_TERMS, INPUT_SCALE)  # noqa: E402

HERE = os.path.dirname(__file__)
WEIGHTS = os.path.join(HERE, "weights")
RESULTS = os.path.join(HERE, "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["six2twelve", "single2twelve", "watch2twelve"],
                    required=True)
    ap.add_argument("--kind", required=True)
    ap.add_argument("--pretrained", required=True, help="PTB 预训练权重路径")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4, help="微调学习率（小于预训练）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="ptbft1")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--extra-ptbxl", action="store_true",
                    help="联合微调（华为 + PTB 混合数据）")
    ap.add_argument("--ptbxl-ratio", type=float, default=2.0,
                    help="每 epoch PTB 段数 = 华为段数 × ratio（双 loader 路径）")
    ap.add_argument("--loss", choices=["cc_only", "cc_mse", "cc_var", "full"],
                    default="cc_only")
    ap.add_argument("--n_dict", type=int, default=8)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--tf_layers", type=int, default=6)
    ap.add_argument("--downsample", type=int, default=10)
    args = ap.parse_args()
    LOSS_TERMS["mse"] = args.loss in ("full", "cc_mse")
    LOSS_TERMS["var"] = args.loss in ("full", "cc_var")

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(WEIGHTS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    Xtr, Ytr, Xva, Yva = load_task(args.task, seed=42, extra_ptbxl=args.extra_ptbxl)
    n_in = Xtr.shape[1]
    lazy = not torch.is_tensor(Xtr)

    if lazy:
        from torch.utils.data import DataLoader

        class _ArrayDS(torch.utils.data.Dataset):
            def __init__(self, xs, ys, scale=1.0):
                self.xs, self.ys = xs, ys
                self.scale = scale
            def __len__(self):
                return len(self.xs)
            def __getitem__(self, i):
                return (torch.from_numpy(np.ascontiguousarray(self.xs[i] * self.scale)),
                        torch.from_numpy(np.ascontiguousarray(self.ys[i] * self.scale)))

        hu_x, hu_y = Xtr.inner.a, Ytr.inner.a      # 华为段（µV）
        ptb_x, ptb_y = Xtr.inner.b, Ytr.inner.b    # PTB 段（mV memmap）
        # 华为 µV→mV（scale=1/1000）；PTB 已是 mV（scale=1）
        # ⚠️ memmap 的 fancy 索引会全量物化 → Subset+DataLoader 按标量取安全
        class _StdArray:
            """标准下标视图：兼容 Dataset 标量访问与 len()。"""
            def __init__(self, arr):
                self.arr = arr
            def __len__(self):
                return len(self.arr)
            def __getitem__(self, i):
                return self.arr[i]
            @property
            def shape(self):
                return self.arr.shape
        hu_ds = _ArrayDS(_StdArray(hu_x), _StdArray(hu_y), scale=1.0 / 1000.0)
        ptb_ds = _ArrayDS(_StdArray(ptb_x), _StdArray(ptb_y), scale=1.0)
        hu_loader = DataLoader(hu_ds, batch_size=args.batch, shuffle=True, num_workers=0)
        n_ptb_per_ep = min(len(ptb_ds), int(len(hu_ds) * args.ptbxl_ratio))
        print(f"双 loader：华为 {len(hu_ds)} 段/epoch + PTB {n_ptb_per_ep} 段/epoch（比例 {args.ptbxl_ratio}）")
        train_iter_factory = lambda: DataLoader(
            torch.utils.data.Subset(ptb_ds, np.random.choice(len(ptb_ds), n_ptb_per_ep, replace=False).tolist()),
            batch_size=args.batch, shuffle=True, num_workers=0)
    else:
        hu_loader = None

    # 模型（按 kind 构建并加载预训练权重）
    if args.kind in ("dyn_vcg_wavenet",):
        model = build_model(args.kind, n_in, hidden=128, n_layers=12, n_dict=args.n_dict)
    elif args.kind in ("dyn_vcg_transformer", "vcg_transformer", "transformer"):
        model = build_model(args.kind, n_in, hidden=128, d_model=args.d_model,
                            nhead=args.nhead, num_layers=args.tf_layers,
                            downsample=args.downsample)
    else:
        model = build_model(args.kind, n_in, hidden=128, n_layers=12,
                            skip_from_input=False)
    state = torch.load(args.pretrained, map_location=device, weights_only=True)
    model.load_state_dict(state)          # 严格加载（同任务同结构）
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"设备 {device} | {args.kind} | 预训练: {os.path.basename(args.pretrained)}")
    print(f"参数 {n_params:,} | 训练 {len(Xtr)} 段{'（惰性）' if lazy else ''} / 验证 {len(Xva)} 段")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)

    def lr_at(ep):
        if ep < args.warmup:
            return (ep + 1) / args.warmup
        t = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1 + np.cos(np.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    best_r, best_ep, no_imp = -1.0, 0, 0
    ckpt = os.path.join(WEIGHTS, f"{args.kind}_{args.task}_{args.tag}_{args.seed}.pt")
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        tot_loss, tot_cc, nb = 0.0, 0.0, 0
        if lazy:
            # 双 loader 交替：华为一遍 + PTB 子采样一遍（每 epoch 重新采样）
            for xb, yb in hu_loader:
                xb, yb = xb.to(device), yb.to(device)
                xb = augment_batch(xb, args.task)
                opt.zero_grad()
                with torch.autocast("cuda"):
                    yp = model(xb).float()
                    loss, cc = train_step_loss(yp, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot_loss += loss.item(); tot_cc += cc.item(); nb += 1
            for xb, yb in train_iter_factory():
                xb, yb = xb.to(device), yb.to(device)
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
            Xtr_t = Xtr if torch.is_tensor(Xtr) else torch.from_numpy(np.ascontiguousarray(Xtr))
            Ytr_t = Ytr if torch.is_tensor(Ytr) else torch.from_numpy(np.ascontiguousarray(Ytr))
            perm = torch.randperm(len(Xtr_t))
            for i in range(0, len(perm), args.batch):
                idx = perm[i:i + args.batch]
                xb = Xtr_t[idx].to(device); yb = Ytr_t[idx].to(device)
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

        # 验证（华为验证集，赛题口径）
        model.eval()
        Xva_t = Xva if torch.is_tensor(Xva) else torch.from_numpy(np.ascontiguousarray(Xva))
        Yva_np = Yva.numpy() if torch.is_tensor(Yva) else np.asarray(Yva)
        yp_list = []
        with torch.no_grad():
            for i in range(0, len(Xva_t), args.batch):
                with torch.autocast("cuda"):
                    yp_list.append(model(Xva_t[i:i + args.batch].to(device)).float().cpu())
        yp_all = torch.cat(yp_list, dim=0).numpy()
        r, ccs, rmse_m, bonus = cc_rmse_report(yp_all, Yva_np, args.task)
        print(f"ep {ep:02d} loss {tot_loss/nb:.4f} trainCC {tot_cc/nb:.4f} | "
              f"val r={r:.4f} 肢体={ccs[:6].mean():.3f} 胸导={ccs[6:].mean():.3f} "
              f"RMSE缺={rmse_m:.0f}µV 加分={bonus:.2f}  {time.time()-t0:.0f}s")

        if r > best_r:
            best_r, best_ep, no_imp = r, ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"早停 ep {ep}")
                break

    # 复评 + 写结果
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.eval()
    yp_list = []
    with torch.no_grad():
        for i in range(0, len(Xva_t), args.batch):
            with torch.autocast("cuda"):
                yp_list.append(model(Xva_t[i:i + args.batch].to(device)).float().cpu())
    yp_all = torch.cat(yp_list, dim=0).numpy()
    r, ccs, rmse_m, bonus = cc_rmse_report(yp_all, Yva_np, args.task)
    lines = [
        f"模型 {args.kind} | 任务 {args.task} | seed {args.seed} | 参数 {n_params:,}",
        f"预训练 {os.path.basename(args.pretrained)} | 最佳 epoch {best_ep}",
        f"全导联平均 CC (r): {r:.4f}",
        f"肢体导平均 CC: {ccs[:6].mean():.4f} | 胸导平均 CC: {ccs[6:].mean():.4f}",
        f"缺失导联 RMSE: {rmse_m:.2f} µV | RMSE 加分: {bonus:.2f}",
        "每导联 CC:",
    ] + [f"  {n}: {c:.4f}" for n, c in zip(LEAD_NAMES, ccs)]
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(RESULTS, f"{args.kind}_{args.task}_{args.tag}_{args.seed}.txt"),
              "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print("已保存权重与结果")


if __name__ == "__main__":
    main()
