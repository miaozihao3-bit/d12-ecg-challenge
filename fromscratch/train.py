"""train.py — Step4：训练循环（从零手搓版）

用法：
    python train.py --epochs 60                # 完整训练
    python train.py --epochs 5                 # 快速冒烟测试

## 损失函数怎么设计（这是本赛题最容易踩坑的地方）

赛题评分主指标是 **CC（相关系数）**，但还有个 RMSE 加分项。两者对模型的要求不同：
    CC   只关心**波形形状**是否相似（对幅度、基线完全不敏感）
    RMSE 关心**绝对幅值**是否准确

直觉上「用 MSE 照顾 RMSE，用 (1-CC) 照顾形状」就够了，但实际会失败：

    失败的机制 —— **幅度塌缩**：
    (1-CC) 是尺度不变的：把输出整体乘 0.01，CC 完全不变，损失不涨。
    而 Adam 优化器是**按梯度相对大小**更新的，CC 项的梯度会把 MSE 项的
    幅值梯度淹没。于是模型发现「输出接近 0」既不影响 CC、又不用学幅值，
    就收敛到输出 ≈ 0 —— 形状看着还行，但 RMSE 几百上千 µV，加分项全丢。

所以本实现用**三项损失**：

    L = (1 - CC)                      ← 主指标，管波形形状
      + MSE / var(Y)                  ← 管幅值，除以标签方差做尺度归一（否则
                                         MSE(~10^5) 会把 (1-CC)(~1) 完全淹没）
      + 0.5 · mean[(log var(Ŷ) - log var(Y))²]   ← 对数方差匹配，专门治幅度塌缩

    第三项的作用：var 是「信号能量」。用 log 比较是因为幅值差 10 倍只应是
    固定惩罚量，而不是随幅值线性放大。它给模型一个**明确的、尺度敏感的**
    信号：「你的输出能量得和标签一个量级」。这一项是 RMSE 加分项能拿到的关键。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import split_by_subject        # noqa: E402
from evaluate import score                  # noqa: E402
from model import ECGCNN, count_params      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MV = 1000.0                                  # µV → mV：把数据缩放到 ~1 量级，
                                             # 否则输出层要放大 1000 倍，梯度病态

# 消融开关：由 --loss 控制（见 main）。默认三项全开 = 原行为。
LOSS_TERMS = {"mse": True, "var": True}


def loss_fn(yp: torch.Tensor, yt: torch.Tensor):
    """返回 (总损失, CC)。三项构成见模块 docstring。"""
    # ---- ① CC：逐段逐导联算，再平均 ----
    yp_m = yp - yp.mean(dim=-1, keepdim=True)
    yt_m = yt - yt.mean(dim=-1, keepdim=True)
    cc = (yp_m * yt_m).sum(dim=-1) / (yp_m.norm(dim=-1) * yt_m.norm(dim=-1) + 1e-8)
    cc_mean = cc.mean()

    # ---- ② 尺度归一化的 MSE ----
    mse_norm = ((yp - yt) ** 2).mean() / (yt.var() + 1e-8)

    # ---- ③ 对数方差匹配（治幅度塌缩）----
    var_p = yp.var(dim=-1, unbiased=False).clamp_min(1e-8)
    var_t = yt.var(dim=-1, unbiased=False).clamp_min(1e-8)
    lvar = ((var_p.log() - var_t.log()) ** 2).mean()

    total = 1 - cc_mean
    if LOSS_TERMS["mse"]:
        total = total + mse_norm
    if LOSS_TERMS["var"]:
        total = total + 0.5 * lvar
    return total, cc_mean


@torch.no_grad()
def predict(model, X: torch.Tensor, batch: int = 16, device: str = "cpu") -> np.ndarray:
    """分批前向。为什么要分批：验证集一次全喂进去会 OOM（8GB 显存扛不住 592×12×5000）。"""
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        out.append(model(X[i:i + batch].to(device)).float().cpu().numpy())
    return np.concatenate(out)


def main():
    sys.stdout.reconfigure(encoding="utf-8") if hasattr(sys.stdout, "reconfigure") else None
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--patience", type=int, default=20, help="验证分多少轮不涨就早停")
    ap.add_argument("--quick", action="store_true", help="冒烟测试：只跑前几轮")
    ap.add_argument("--cc-mode", choices=["segment", "merged"], default="segment",
                    help="模型选择用哪个 CC 口径：segment=逐段后平均(默认)，"
                         "merged=每导联合并")
    ap.add_argument("--loss", choices=["full", "cc_only", "cc_mse", "cc_var"],
                    default="full", help="消融哪几项损失：full=三项全开(默认)，"
                    "cc_only=只留(1-cc)，cc_mse=(1-cc)+mse，cc_var=(1-cc)+lvar")
    ap.add_argument("--task", choices=["six2twelve", "single2twelve"],
                    default="six2twelve",
                    help="six2twelve=六导→12导(默认)，single2twelve=单导(手表)→12导")
    args = ap.parse_args()
    LOSS_TERMS["mse"] = args.loss in ("full", "cc_mse")
    LOSS_TERMS["var"] = args.loss in ("full", "cc_var")
    if args.quick:
        args.epochs = 3

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- 数据 ----
    d = np.load(os.path.join(HERE, "data", "d6_d12.npz"))
    xkey = "X6" if args.task == "six2twelve" else "X1"
    X, Y, sids = d[xkey], d["Y"], d["sids"]
    tr, va = split_by_subject(sids, seed=42)          # 按被试划分（防数据泄漏）
    Xtr = torch.from_numpy(X[tr].astype(np.float32) / MV)
    Ytr = torch.from_numpy(Y[tr].astype(np.float32) / MV)
    Xva = torch.from_numpy(X[va].astype(np.float32) / MV)
    Yva_np = Y[va].astype(np.float32) / MV
    print(f"设备 {device} | 训练 {Xtr.shape} / 验证 {Xva.shape}")

    model = ECGCNN(in_leads=X.shape[1], width=args.width).to(device)
    print(f"模型参数量 {count_params(model):,}  感受野 {model.receptive_field} 点")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_r, best_ep, bad = -1.0, 0, 0
    ckpt = os.path.join(HERE, "out", f"cnn_{args.task}.pt")
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, seen = 0.0, 0
        t0 = time.time()
        for i in range(0, len(Xtr), args.batch):
            idx = perm[i:i + args.batch]
            xb, yb = Xtr[idx].to(device), Ytr[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=(device == "cuda")):
                loss, _ = loss_fn(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)   # 防梯度爆炸
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(idx)
            seen += len(idx)
        sched.step()

        # ---- 每轮用**赛题口径**评估验证集 ----
        # loss 里的 CC 本来就是「逐段平均」（cc.mean()），所以
        # --cc-mode segment 时训练目标与评估口径**完全一致**；
        # merged 则存在口径差（见 evaluate.py 说明），用来看「选错口径的代价」。
        yp = predict(model, Xva, device=device)
        res = score(yp, Yva_np, args.task, cc_mode=args.cc_mode)
        r = res["r"]

        flag = ""
        if r > best_r:
            best_r, best_ep, bad = r, ep, 0
            torch.save(model.state_dict(), ckpt)
            flag = "  ← 保存最佳"
        else:
            bad += 1
        print(f"ep {ep:3d}/{args.epochs}  loss {tot/seen:.4f}  "
              f"val_r {r:.4f}  rmse {res['rmse_missing_uV']:6.1f}µV  "
              f"加分 {res['bonus']:.2f}  {time.time()-t0:.1f}s{flag}")

        if bad >= args.patience:
            print(f"验证分连续 {args.patience} 轮未提升，早停于 ep {ep}")
            break

    print(f"\n最佳验证 r = {best_r:.4f}（ep {best_ep}，口径 {args.cc_mode}），"
          f"权重存于 {ckpt}")
    print(f"提示：本目录默认口径是『逐段算 CC 后平均』，与训练损失里的 CC 算法一致；"
          f"\n      若改用 --cc-mode merged（每导联拼段后算），分数会明显更低。")


if __name__ == "__main__":
    main()