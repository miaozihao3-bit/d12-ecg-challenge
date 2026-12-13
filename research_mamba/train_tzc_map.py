# -*- coding: utf-8 -*-
"""train_tzc_map.py — 体脂秤六导可学习映射头（方案 B，LeadBridge 式）

背景（研究报告_单导体脂秤突破边界 §3.4）：
  tzc1（体脂秤→12导，从零训练）切段仅 0.071——根因是体脂秤 6 通道
  （足-足阻抗投影）与 12 导的通道→导联映射从未被学习（6×12 全交叉相关
  ≤0.17）。文献（CogAdapt LeadBridge arXiv 2605.22774）用可学习映射
  A_φ 把源域多导转成目标域兼容表示。

设计：
  冻结 res6 主干（VCGWaveNetER，mix1 主干+残差头，六导同步域 0.38–0.88 级
  生成能力），前置零初始化残差式投影 φ：out = x + MLP(x)。
   - 零初始化 → 初始行为 ≡ res6 直吃体脂秤输入（下界无损）
   - 只训 φ（≈130 参数），主干/残差头冻结 → 域适配集中在前端
   - 与 v15 残差头同哲学：零初始化下界无损结构

数据：tzc2twelve（2194 段/134 被试，体脂秤 X6 µV → 12 导 Y，seed=42 划分
      与 tzc1 完全一致 → 验证集可比）
模型：LeadMapVCGWaveNetER = φ(6→16→6) + VCGWaveNetER(6→12)
产出：weights/vcg_wavenet_er_tzc2twelve_tzcmap_{seed}.pt
用法：
  python train_tzc_map.py --tag tzcmap --seed 0
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(os.path.dirname(HERE), "submission")
sys.path.insert(0, SUB)

from train import (load_task, train_step_loss, cc_rmse_report,
                   INPUT_SCALE, LEAD_NAMES, WEIGHTS, RESULTS)
from models import VCGWaveNetER


class LeadMap(nn.Module):
    """可学习通道投影：out = x + MLP(x)，MLP 末层零初始化 → 初始 ≡ 恒等。

    6→16→6 逐时刻 1×1 卷积（保持序列结构），学习体脂秤 6 通道 → 肢体导语义。
    """

    def __init__(self, n_in=6, hidden=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(n_in, hidden, 1), nn.GELU(),
            nn.Conv1d(hidden, n_in, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        return x + self.mlp(x)


class LeadMapVCGWaveNetER(nn.Module):
    """φ + 冻结 VCGWaveNetER（res6）。映射头 φ 可训练，主干/残差头冻结。"""

    def __init__(self, n_leads_in, hidden=128, n_layers=12, res_hidden=32):
        super().__init__()
        self.map = LeadMap(n_in=n_leads_in)
        self.trunk = VCGWaveNetER(n_leads_in, hidden=hidden,
                                  n_layers=n_layers, res_hidden=res_hidden)

    def forward(self, x):
        return self.trunk(self.map(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tzcmap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--init-trunk",
                    default=os.path.join(WEIGHTS,
                                         "vcg_wavenet_er_mix2twelve_res6_0.pt"),
                    help="res6 主干权重（冻结或热启动初始化）")
    ap.add_argument("--finetune-all", action="store_true",
                    help="热启动微调：res6 初始化 + 全参数可训练（默认只训 map）")
    ap.add_argument("--hp", type=float, default=0.0,
                    help="输入高通去漂移截止频率 Hz（0=关；体脂秤漂移占方差98.5pct）")
    ap.add_argument("--no-autocast", action="store_true",
                    help="纯 float32（防 fp16 驱动路径，蓝屏防御）")
    args = ap.parse_args()

    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(WEIGHTS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    Xtr, Ytr, Xva, Yva = load_task("tzc2twelve", seed=42)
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

    def _hp(x):
        """输入高通去漂移（scipy butter 0.5Hz，体脂秤漂移占方差 98.5%）。"""
        if args.hp <= 0:
            return x
        from scipy.signal import butter, sosfilt
        sos = butter(4, args.hp, btype="high", fs=500.0, output="sos")
        return sosfilt(sos, x, axis=-1)

    class _LazyDS(torch.utils.data.Dataset):
        def __init__(self, xs, ys):
            self.xs, self.ys = xs, ys

        def __len__(self):
            return len(self.xs)

        def __getitem__(self, i):
            x = np.ascontiguousarray(self.xs[i])
            if args.hp > 0:
                x = _hp(x)
            return (torch.from_numpy(x.astype(np.float32, copy=False)),
                    torch.from_numpy(np.ascontiguousarray(self.ys[i])))

    train_loader = (DataLoader(_LazyDS(Xtr, Ytr), batch_size=args.batch,
                               shuffle=True, num_workers=0, drop_last=False)
                    if lazy else None)
    Xva_np = np.ascontiguousarray(Xva)
    if args.hp > 0:
        Xva_np = _hp(Xva_np)
    Xva_t = torch.from_numpy(Xva_np.astype(np.float32, copy=False))
    Yva_t = Yva if torch.is_tensor(Yva) else torch.from_numpy(np.ascontiguousarray(Yva))
    mode = "热启动微调（全参加训练）" if args.finetune_all else "映射头冻结微调"
    print(f"设备 {device} | 体脂秤 {mode}（高通={args.hp}Hz）| 训练 {len(Xtr)} / "
          f"验证 {len(Xva)}", flush=True)

    model = LeadMapVCGWaveNetER(6, hidden=128, n_layers=12).to(device)
    # 加载 res6 主干权重
    sd = torch.load(args.init_trunk, map_location="cpu", weights_only=True)
    miss, unexp = model.trunk.load_state_dict(sd, strict=False)
    assert not miss and not unexp, f"主干加载异常 missing={miss} unexp={unexp}"
    if args.finetune_all:
        # 热启动：全参数可训练（含 map 与 trunk），lr 降为全微调常规值
        for p in model.parameters():
            p.requires_grad = True
        args.lr = min(args.lr, 3e-4)
    else:
        # 冻结 trunk 全部（含残差头），只训 map
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("map.")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"可训练 {n_train:,} 参数 | 冻结 {n_frozen:,}", flush=True)

    # 零初始化自检：φ 恒等 → 行为 ≡ res6 直吃体脂秤输入
    model.eval()
    yp_list = []
    with torch.no_grad():
        for i in range(0, len(Xva_t), args.batch):
            yp_list.append(model(Xva_t[i:i + args.batch].to(device)).float().cpu())
    yp_all = torch.cat(yp_list, dim=0).numpy()
    r0, _, rmse0, _ = cc_rmse_report(yp_all, Yva_t.numpy(), "tzc2twelve")
    print(f"[零初始化自检] ep0 val r={r0:.4f} RMSE={rmse0:.0f}µV（对照 tzc1 0.071）",
          flush=True)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.wd)

    def lr_at(ep):
        if ep < args.warmup:
            return (ep + 1) / args.warmup
        t = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    ctx_ = (__import__("contextlib").nullcontext()
            if args.no_autocast else torch.autocast("cuda"))

    best_r, best_ep, no_imp = -1.0, 0, 0
    def run_epoch_train():
        model.train()
        tot, tcc, nb = 0.0, 0.0, 0
        if train_loader:
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                with ctx_:
                    yp = model(xb).float()
                    loss, cc = train_step_loss(yp, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item(); tcc += cc.item(); nb += 1
        else:
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm), args.batch):
                idx = perm[i:i + args.batch]
                xb = torch.stack([torch.from_numpy(np.ascontiguousarray(Xtr[j]))
                                  for j in idx]).to(device)
                yb = torch.stack([torch.from_numpy(np.ascontiguousarray(Ytr[j]))
                                  for j in idx]).to(device)
                opt.zero_grad()
                with ctx_:
                    yp = model(xb).float()
                    loss, cc = train_step_loss(yp, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item(); tcc += cc.item(); nb += 1
        return tot / max(1, nb), tcc / max(1, nb)

    for ep in range(args.epochs):
        tl, tcc = run_epoch_train()
        sched.step()
        model.eval()
        yp_list = []
        with torch.no_grad():
            for i in range(0, len(Xva_t), args.batch):
                with ctx_:
                    yp_list.append(model(Xva_t[i:i + args.batch].to(device)).float().cpu())
        yp_all = torch.cat(yp_list, dim=0).numpy()
        r, ccs, rmse_m, _ = cc_rmse_report(yp_all, Yva_t.numpy(), "tzc2twelve")
        print(f"ep {ep+1:02d} loss {tl:.4f} trainCC {tcc:.4f} | "
              f"val r={r:.4f} 肢体={ccs[:6].mean():.3f} 胸导={ccs[6:].mean():.3f} "
              f"RMSE缺={rmse_m:.0f}µV", flush=True)
        if r > best_r:
            best_r, best_ep, no_imp = r, ep + 1, 0
            torch.save(model.state_dict(),
                       os.path.join(WEIGHTS,
                                    f"vcg_wavenet_er_tzc2twelve_{args.tag}_{seed}.pt"))
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"早停 ep {ep+1}")
                break

    txt = os.path.join(RESULTS, f"vcg_wavenet_er_tzc2twelve_{args.tag}_{seed}.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write(f"体脂秤映射头（φ+冻结 res6，init={os.path.basename(args.init_trunk)}）"
                f"| 最佳 ep {best_ep}\n")
        f.write(f"全导联平均 CC (r): {best_r:.4f}（零初始化起点 {r0:.4f}，对照 tzc1 0.071）\n")
        f.write(f"肢体导平均 CC: {ccs[:6].mean():.4f} | 胸导平均 CC: {ccs[6:].mean():.4f}\n"
                f"缺失导联 RMSE: {rmse_m:.2f} µV\n每导联 CC:\n")
        for i, l in enumerate(LEAD_NAMES):
            f.write(f"  {l}: {ccs[i]:.4f}\n")
    print(f"\n最佳 val r={best_r:.4f} @ ep{best_ep}（对照 tzc1 0.071）| 已保存")


if __name__ == "__main__":
    main()
