# -*- coding: utf-8 -*-
"""train_win.py — 整段窗口训练：S4D / WaveNet 双主干，窗口可配。

数据：research_mamba/data/whole_d12.npz（d12-I → 12 导，60000 点 @500Hz）。
切窗：每被试固定取前 --win 点（--win 60000 即整段）。
验证：官方口径整段逐导 Pearson，seed42 20% 被试划分。

主干对照（唯一变量 = 窗口长度 × 主干）：
  --kind s4d      VCGS4D（FFT 并行 SSM）——方案二主路径
  --kind wavenet  VCGWaveNetE（现有主干）——备选 pivot（顾问建议：口径缝
                  假设的最便宜测试，主干已验证、只变窗口，一晚可出结果）

用法：
  python train_win.py --kind s4d --win 20000 --tag s4d_w20 --epochs 30 --batch 4
  python train_win.py --kind wavenet --win 20000 --tag wn_w20 --epochs 30 --batch 4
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

from train import (train_step_loss, cc_rmse_report, INPUT_SCALE, WEIGHTS,
                   RESULTS, LEAD_NAMES)
from s4d import VCGS4D
from models import build_model

DATA = os.path.join(HERE, "data", "whole_d12.npz")


def make_model(kind, n_in):
    if kind == "s4d":
        return VCGS4D(n_in, d=128, n_layers=12)
    if kind == "wavenet":
        return build_model("vcg_wavenet_e", n_in, hidden=128, n_layers=12)
    if kind == "wavenet_res":
        # 长窗主干 + v15 零初始化残差头：冻结主干只训 res（0.82 冲刺件）
        return build_model("vcg_wavenet_er", n_in, hidden=128, n_layers=12)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["s4d", "wavenet", "wavenet_res"],
                    required=True)
    ap.add_argument("--win", type=int, default=20000, choices=[5000, 20000, 60000])
    ap.add_argument("--tag", default="win")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--overlap", type=float, default=0.5,
                    help="训练切窗重叠率（0.5 = 50%% 重叠）")
    ap.add_argument("--base-win", type=int, default=0,
                    help="wavenet_res：冻结主干的训练窗（加载其权重）")
    ap.add_argument("--base-tag", default="",
                    help="wavenet_res：冻结主干的 tag")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(WEIGHTS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    d = np.load(DATA)
    X, Y, sids = d["X"], d["Y"], d["sids"]
    rng = np.random.RandomState(42)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * 0.2))
    val_sids = set(uniq[:n_val])
    vm = np.array([s in val_sids for s in sids])
    ti = np.where(~vm)[0]
    L = args.win
    stride = max(1, int(L * (1.0 - args.overlap)))
    N = X.shape[2]

    def window(arr, idxs):
        """训练：按 stride 切窗；评估：整段 N 点单次前向（口径缝检验的关键）"""
        if L >= N:
            return (torch.from_numpy(np.ascontiguousarray(arr[idxs][:, :, :L]))
                    / INPUT_SCALE)
        starts = range(0, N - L + 1, stride)
        xs = np.stack([arr[i][:, s:s + L] for i in idxs for s in starts]).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(xs)) / INPUT_SCALE

    Xtr = window(X, ti)
    Ytr = window(Y, ti)
    Xva = torch.from_numpy(np.ascontiguousarray(X[vm])) / INPUT_SCALE
    Yva = torch.from_numpy(np.ascontiguousarray(Y[vm])) / INPUT_SCALE
    n_in = Xtr.shape[1]
    print(f"设备 {device} | 主干 {args.kind} | 训练窗 {L} 点（stride {stride}）| "
          f"训练 {len(Xtr)} 窗 / 验证 {len(Xva)} 段（整段 {N} 点评估）")

    model = make_model(args.kind, n_in).to(device)
    if args.kind == "wavenet_res":
        # 冻结主干：加载长窗 VCGWaveNetE 权重（strict=False，缺 res.* 即可）
        assert args.base_win, "wavenet_res 需 --base-win（冻结主干训练窗）"
        base_path = os.path.join(
            WEIGHTS, f"vcg_wavenet_win{args.base_win}_{args.base_tag}_{args.seed}.pt")
        assert os.path.exists(base_path), f"缺冻结主干权重 {base_path}"
        missing = model.load_state_dict(
            torch.load(base_path, weights_only=True, map_location="cpu"), strict=False)
        assert all(k.startswith("res.") for k in missing.missing_keys), missing.missing_keys
        assert not missing.unexpected_keys, missing.unexpected_keys
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("res.")
        print(f"[res] 冻结主干 {os.path.basename(base_path)} | 只训 res.*")
    print(f"参数 {sum(p.numel() for p in model.parameters()):,} | "
          f"可训练 {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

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
                       os.path.join(WEIGHTS,
                                    f"vcg_{args.kind}_win{args.win}_{args.tag}_{args.seed}.pt"))
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"早停 ep {ep+1}")
                break

    txt = os.path.join(RESULTS,
                       f"vcg_{args.kind}_win{args.win}_{args.tag}_{args.seed}.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write(f"{args.kind} 主干 | 窗 {args.win} 点（{args.win/500:.0f}s）| "
                f"训练 {len(Xtr)} 段\n")
        f.write(f"验证 {len(Xva)} 段 | 最佳 epoch {best_ep}\n")
        f.write(f"全导联平均 CC (r): {best_r:.4f}\n")
        f.write(f"肢体导平均 CC: {ccs[1:6].mean():.4f} | "
                f"胸导平均 CC: {ccs[6:].mean():.4f}\n")
        f.write(f"缺失导联 RMSE: {rmse_m:.2f} µV\n每导联 CC:\n")
        for i, l in enumerate(LEAD_NAMES):
            f.write(f"  {l}: {ccs[i]:.4f}\n")
    print(f"\n最佳 val r={best_r:.4f} @ ep{best_ep}（交付版 S 0.7948 / 官方 0.7988）")
    print(f"已保存 → {os.path.basename(txt)}")


if __name__ == "__main__":
    main()
