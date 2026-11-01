# -*- coding: utf-8 -*-
"""train_res.py — v15 残差头训练（冻结主干，只训零初始化 MLP 残差）

用法：
  python train_res.py --task mixsingle2twelve --base-tag mixs1 --base-seed 0 --tag v15
  python train_res.py --task mixsingle2twelve --base-tag mixs1 --base-seed 1 --tag v15

设计（2026-10-21 方案，研究报告_VCG瓶颈迁移与架构演进 方向 1）：
  - 模型：VCGWaveNetER（固定 A + 零初始化 MLP 残差头，models.py）
  - 加载 v14 权重（mixs1_{base_seed}）strict=False，冻结全部非 res 参数
  - 数据：与 mixs1 完全同配方（load_task 同 seed=42 同划分，验证集可比）
  - 损失：cc_only（同 train.py 默认，LOSS_TERMS 保持全 False）
  - 不用输入增强：残差头仅 ~524 参数，过拟合风险低，贴近真实分布更重要
  - 零初始化自检：训练开始前跑一次验证，r 应≈基线验证数字（0.3843/0.3831）
    ——加载正确性的运行时证明

产出（与 train.py 命名约定一致，评估链免改）：
  weights/vcg_wavenet_er_{task}_{tag}_{seed}.pt
  results/vcg_wavenet_er_{task}_{tag}_{seed}.txt
"""
import os
import argparse
import numpy as np
import torch

import models
from models import build_model
from train import (load_task, train_step_loss, cc_rmse_report, INPUT_SCALE,
                   LEAD_NAMES, WEIGHTS, RESULTS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="mixsingle2twelve")
    ap.add_argument("--base-tag", default="mixs1", help="v14 基线权重的 tag")
    ap.add_argument("--base-kind", default="vcg_wavenet_e",
                    help="v14 基线权重的 kind")
    ap.add_argument("--base-seed", type=int, default=0, help="基于哪个 seed 初始化")
    ap.add_argument("--tag", default="v15")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0,
                    help="默认 0：wd 会把零初始化残差往零拉，与起点叠加学不动")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=1)
    args = ap.parse_args()

    seed = args.base_seed          # 产出文件名的 seed = base-seed（对齐文件名惯例）
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(WEIGHTS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    # ---- 数据（同 mixs1 配方：seed=42 划分，验证集与银行基线完全可比）----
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
    if lazy:
        train_loader = DataLoader(_LazyDS(Xtr, Ytr), batch_size=args.batch,
                                  shuffle=True, num_workers=0)
    else:
        train_loader = None
    Xva_t = Xva if torch.is_tensor(Xva) else torch.from_numpy(np.ascontiguousarray(Xva))
    Yva_t = Yva if torch.is_tensor(Yva) else torch.from_numpy(np.ascontiguousarray(Yva))

    # ---- 模型：VCGWaveNetER 加载 v14 主干，冻结非 res ----
    model = build_model("vcg_wavenet_er", n_in, hidden=128, n_layers=12)
    base_path = os.path.join(
        WEIGHTS, f"{args.base_kind}_{args.task}_{args.base_tag}_{args.base_seed}.pt")
    missing = model.load_state_dict(
        torch.load(base_path, weights_only=True, map_location="cpu"), strict=False)
    assert all(k.startswith("res.") for k in missing.missing_keys), \
        f"意外缺失键（应只有 res.*）：{missing.missing_keys}"
    assert not missing.unexpected_keys, f"意外多余键：{missing.unexpected_keys}"
    model.to(device)
    n_frozen = 0
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("res.")
        if not p.requires_grad:
            n_frozen += p.numel()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"设备 {device} | 任务 {args.task} | 基线 {os.path.basename(base_path)}")
    print(f"冻结 {n_frozen:,} 参数 | 可训练 {n_train:,}（res.*）")

    # ---- 零初始化自检：训练前验证 r 应≈基线历史数字 ----
    model.eval()
    yp_list = []
    with torch.no_grad():
        for i in range(0, len(Xva_t), args.batch):
            with torch.autocast("cuda"):
                yp_list.append(model(
                    Xva_t[i:i + args.batch].to(device)).float().cpu())
    yp_all = torch.cat(yp_list, dim=0).numpy()
    r0, _, _, _ = cc_rmse_report(yp_all, Yva_t.numpy(), args.task)
    print(f"[零初始化自检] ep0 val r={r0:.4f}（应≈基线 0.3843/0.3831）")

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.wd)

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
                                    f"vcg_wavenet_er_{args.task}_{args.tag}_{seed}.pt"))
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"早停 ep {ep+1}")
                break

    # ---- 保存结果 txt（对齐 train.py 输出习惯）----
    txt = os.path.join(RESULTS, f"vcg_wavenet_er_{args.task}_{args.tag}_{seed}.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write(f"v15 残差头（冻结主干 {args.base_kind}_{args.task}_"
                f"{args.base_tag}_{args.base_seed}）| 可训练参数 {n_train}\n")
        f.write(f"验证段 {len(Xva_t)} | 最佳 epoch {best_ep}\n")
        f.write(f"全导联平均 CC (r): {best_r:.4f}（零初始化起点 {r0:.4f}）\n")
        f.write(f"肢体导平均 CC: {ccs[1:6].mean():.4f} | 胸导平均 CC: {ccs[6:].mean():.4f}\n")
        f.write(f"缺失导联 RMSE: {rmse_m:.2f} µV\n每导联 CC:\n")
        for i, l in enumerate(LEAD_NAMES):
            f.write(f"  {l}: {ccs[i]:.4f}\n")
    print(f"最佳 val r={best_r:.4f}（起点 {r0:.4f}，Δ{best_r - r0:+.4f}）@ ep{best_ep}")
    print(f"已保存权重与结果 → {os.path.basename(txt)}")


if __name__ == "__main__":
    main()
