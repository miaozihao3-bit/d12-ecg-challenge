# CNN V3 实施计划：U-Net skip + 每导联独立解码器 + Dower 残差基线

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建 CNN V3 模型（U-Net 跳跃连接 + 12 个独立解码器 + 线性残差基线），在单导任务上 CC ≥ 0.20、六导任务上 CC ≥ 0.35，与 v2 完全隔离。

**Architecture:** 共享 3 层 Conv1d 编码器下采样到 625 点；12 个独立 ConvTranspose1d 解码器各学一个目标导的残差，U-Net 标准 concat skip（E2→D1, E1→D2）；训练集最小二乘拟合的固定线性矩阵 W 作为残差基线，输出 = 基线 + 残差。单导输入扩为 4 通道 [I, dI, d²I, 包络]，六导用原 6 通道。

**Tech Stack:** PyTorch (CPU/CUDA 自动检测), NumPy, SciPy (build_dataset_aligned 依赖), Matplotlib (loss 曲线)

**Spec:** `竞赛/docs/designs/2026-09-02-cnn-v3-design.md`

## Global Constraints

- Python 环境：`E:\Users\miao\anaconda3\python.exe`（系统默认 python 无 numpy），运行前设 `$env:KMP_DUPLICATE_LIB_OK="TRUE"`
- 工作目录：`D:\obsidian\obsidian\竞赛\baseline\scripts`
- 数据根目录：`..\..\数据集\华为官方数据`（含 d12/、d6/）
- v3 文件全部隔离：不 import v2 的 models/train/evaluate，仅共享 `load_ecg.py` 的 `build_dataset_aligned`
- v2 代码（models.py / train.py / evaluate.py / load_ecg.py）一行不动
- 训练配置：RTX 4090 24G，batch 64 / 20 epoch / lr 1e-3 / Adam / λ=1.0
- 验收标准：单导全导联平均 CC ≥ 0.20；六导全导联平均 CC ≥ 0.35
- 每次 task 完成后 git commit
- 输入输出形状：`forward(x) → (batch, 12, 5000)`，x 为 `(batch, C_in, 5000)`，C_in=4（单导）或 6（六导）

---

### Task 1: models_v3.py — CNNBaselineV3 模型类

**Files:**
- Create: `竞赛/baseline/scripts/models_v3.py`

**Interfaces:**
- Consumes: `torch`, `torch.nn`, `numpy`
- Produces: `CNNBaselineV3(n_leads_in, hidden=128)` 类，`forward(x) → (B, 12, 5000)`；`set_linear_baseline(W)` 方法设置固定线性基线矩阵 W (12, n_leads_in)

**设计说明（对 spec 的技术调整）：** spec 中六导写"标准 Dower 变换"，但六导输入只有肢体导（无胸导），标准 Dower 的 Z 轴（前后方向）无法从肢体导推导。因此**单导和六导统一用训练集最小二乘拟合的固定线性矩阵 W** 作为残差基线（单导 W 形状 (12,1)，六导 W 形状 (12,6)），这是数据驱动的最优线性映射，比不完整的 Dower 更准确，且实现统一。W 在训练前由 train_v3.py 拟合好，通过 `set_linear_baseline` 存入模型 buffer。

- [ ] **Step 1: 创建 models_v3.py，写入完整模型类**

```python
"""models_v3.py —— 阶段③ CNN V3（U-Net skip + 每导联独立解码器 + 线性残差基线）

与 v2 完全隔离，不 import models.py。
- 共享编码器：3 层 Conv1d + ReLU + MaxPool（5000→625）
- 12 个独立解码器：每个学一个目标导的残差（625→5000）
- U-Net 标准 concat skip：E2(64,1250)→D1, E1(32,2500)→D2
- 线性残差基线：固定矩阵 W (12, C_in)，输出 = W·X + 残差
"""
import torch
import torch.nn as nn


class CNNBaselineV3(nn.Module):
    """V3: 共享编码器 + 12 独立解码器 + U-Net skip + 线性残差基线"""

    def __init__(self, n_leads_in, hidden=128):
        super().__init__()
        self.n_leads_in = n_leads_in

        # ---- 共享编码器（3 层下采样）----
        self.enc1 = nn.Sequential(
            nn.Conv1d(n_leads_in, 32, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )  # (B, 32, 2500)
        self.enc2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )  # (B, 64, 1250)
        self.enc3 = nn.Sequential(
            nn.Conv1d(64, hidden, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )  # (B, hidden, 625)

        # ---- 12 个独立解码器（每个学一个目标导的残差）----
        # 每个解码器：D1(128→64, up×2) → concat E2 → D2(128→32, up×2) → concat E1 → D3(64→1, up×2)
        self.decoders = nn.ModuleList()
        for _ in range(12):
            self.decoders.append(nn.ModuleDict({
                'd1': nn.Sequential(
                    nn.ConvTranspose1d(hidden, 64, kernel_size=4, stride=2, padding=1),
                    nn.ReLU(),
                ),  # (B, 64, 1250)
                'd2': nn.Sequential(
                    nn.ConvTranspose1d(128, 32, kernel_size=4, stride=2, padding=1),
                    nn.ReLU(),
                ),  # 输入 128 = 64(D1) + 64(E2) concat, (B, 32, 2500)
                'd3': nn.ConvTranspose1d(64, 1, kernel_size=4, stride=2, padding=1),
                # 输入 64 = 32(D2) + 32(E1) concat, (B, 1, 5000)
            }))

        # ---- 线性残差基线（固定，register_buffer，不可训练）----
        # W 形状 (12, n_leads_in)，由 train_v3.py 拟合后通过 set_linear_baseline 存入
        self.register_buffer('W_baseline', torch.zeros(12, n_leads_in))

    def set_linear_baseline(self, W):
        """设置固定线性基线矩阵 W (12, n_leads_in)，转为 tensor 存入 buffer"""
        self.W_baseline.copy_(torch.from_numpy(W).float())

    def forward(self, x):
        # x: (B, n_leads_in, 5000)
        # ---- 编码器 ----
        e1 = self.enc1(x)   # (B, 32, 2500)
        e2 = self.enc2(e1)  # (B, 64, 1250)
        h = self.enc3(e2)   # (B, hidden, 625)

        # ---- 线性基线：Y_base = W · X（逐点矩阵乘法）----
        # W_baseline: (12, C_in), x: (B, C_in, T) → (B, 12, T)
        y_base = torch.einsum('oc,bct->bot', self.W_baseline, x)

        # ---- 12 个独立解码器，各学一个残差 ----
        residuals = []
        for dec in self.decoders:
            d1 = dec['d1'](h)                          # (B, 64, 1250)
            d1_cat = torch.cat([d1, e2], dim=1)       # concat skip → (B, 128, 1250)
            d2 = dec['d2'](d1_cat)                     # (B, 32, 2500)
            d2_cat = torch.cat([d2, e1], dim=1)       # concat skip → (B, 64, 2500)
            d3 = dec['d3'](d2_cat)                     # (B, 1, 5000)
            residuals.append(d3)
        delta = torch.cat(residuals, dim=1)            # (B, 12, 5000)

        # ---- 输出 = 基线 + 残差 ----
        return y_base + delta
```

- [ ] **Step 2: 验证单导 forward 形状正确**

Run（PowerShell，在 `竞赛\baseline\scripts` 目录下）：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" -c "import torch; from models_v3 import CNNBaselineV3; m=CNNBaselineV3(4); x=torch.randn(2,4,5000); y=m(x); print('单导输出形状:', y.shape); assert y.shape==(2,12,5000), '形状错误'; print('PASS')"
```
Expected: 输出 `torch.Size([2, 12, 5000])` 和 `PASS`

- [ ] **Step 3: 验证六导 forward 形状正确**

Run：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" -c "import torch; from models_v3 import CNNBaselineV3; m=CNNBaselineV3(6); x=torch.randn(2,6,5000); y=m(x); print('六导输出形状:', y.shape); assert y.shape==(2,12,5000), '形状错误'; print('PASS')"
```
Expected: 输出 `torch.Size([2, 12, 5000])` 和 `PASS`

- [ ] **Step 4: 验证参数量约 68 万 + 基线 buffer 不可训练**

Run：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" -c "import torch; from models_v3 import CNNBaselineV3; m=CNNBaselineV3(4); n_params=sum(p.numel() for p in m.parameters()); n_buffers=sum(b.numel() for b in m.buffers()); print(f'可训练参数: {n_params:,}'); print(f'buffer(基线): {n_buffers:,}'); print(f'buffer名: {[n for n,_ in m.named_buffers()]}'); assert 600000 < n_params < 700000, f'参数量应在60-70万, 实际{n_params}'; assert 'W_baseline' in [n for n,_ in m.named_buffers()]; print('PASS')"
```
Expected: 可训练参数约 684,000；buffer 48（12×4）；buffer 名含 `W_baseline`；输出 `PASS`

- [ ] **Step 5: 验证 set_linear_baseline 后 forward 不报错且基线生效**

Run：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" -c "import torch,numpy as np; from models_v3 import CNNBaselineV3; m=CNNBaselineV3(4); W=np.random.randn(12,4).astype(np.float32); m.set_linear_baseline(W); x=torch.randn(2,4,5000); y=m(x); print('设置基线后输出形状:', y.shape); assert y.shape==(2,12,5000); print('PASS')"
```
Expected: 输出 `torch.Size([2, 12, 5000])` 和 `PASS`

- [ ] **Step 6: Commit**

```powershell
cd "D:\obsidian\obsidian\竞赛"
git add baseline/scripts/models_v3.py
git commit -m "feat: models_v3.py CNNBaselineV3（U-Net skip + 12独立解码器 + 线性残差基线）"
```

---

### Task 2: train_v3.py — 训练循环（含派生通道 + 线性基线拟合）

**Files:**
- Create: `竞赛/baseline/scripts/train_v3.py`

**Interfaces:**
- Consumes: `load_ecg.build_dataset_aligned`, `models_v3.CNNBaselineV3`, `torch`, `numpy`, `matplotlib`
- Produces: `train_v3.py` 脚本，CLI 参数 `--task {single2twelve,six2twelve}` `--epochs` `--batch` `--lr` `--lambda_mse` `--quick`；产出 `results/cnn_v3_{task}_best.pt` + `loss.png`

- [ ] **Step 1: 创建 train_v3.py，写入完整训练循环**

```python
"""train_v3.py —— 阶段③ V3 训练循环（与 v2 完全隔离）

- 数据：调用 build_dataset_aligned，单导加派生通道 [I,dI,d²I,包络]，六导原信号
- 切分：按被试 80/20（防同一被试段泄漏）
- 线性残差基线：训练集最小二乘拟合 W (12, C_in)，存入模型 buffer
- loss：(1 - CC) + λ·MSE_norm（MSE_norm = RMSE² / 标签方差）
- 配置：RTX 4090，batch 64 / 20 epoch / lr 1e-3（--quick 模式降配）
- 产出：results/cnn_v3_{task}_best.pt + loss.png
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import build_dataset_aligned
from models_v3 import CNNBaselineV3

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
OUT_DIR = os.path.join(HERE, "..", "results")


# ---------------- 评估函数 ----------------
def pearson_cc(y_pred, y_true):
    """全导联平均 Pearson CC。输入 (batch, n_leads, T)"""
    yp = y_pred - y_pred.mean(dim=-1, keepdim=True)
    yt = y_true - y_true.mean(dim=-1, keepdim=True)
    denom = yp.norm(dim=-1) * yt.norm(dim=-1)
    cc = (yp * yt).sum(dim=-1) / (denom + 1e-8)
    return cc.mean()


def rmse(y_pred, y_true):
    """全导联平均 RMSE（µV）"""
    return torch.sqrt(((y_pred - y_true) ** 2).mean())


# ---------------- 派生特征通道（仅单导）----------------
def add_derived_channels(X):
    """
    单导 X: (N, 1, 5000) → 4 通道 (N, 4, 5000)
    通道: [I, dI(一阶差分), d²I(二阶差分), 包络(滑动绝对值均值, 窗口50点=50ms)]
    """
    I = X[:, 0, :]  # (N, 5000)
    dI = np.diff(I, axis=1, prepend=I[:, :1])  # (N, 5000)
    d2I = np.diff(dI, axis=1, prepend=dI[:, :1])  # (N, 5000)
    # 包络：滑动绝对值均值
    kernel = np.ones(50, dtype=np.float32) / 50.0
    envelope = np.apply_along_axis(
        lambda m: np.convolve(np.abs(m), kernel, mode='same'),
        axis=1, arr=I
    ).astype(np.float32)
    return np.stack([I, dI, d2I, envelope], axis=1)  # (N, 4, 5000)


# ---------------- 线性残差基线拟合 ----------------
def fit_linear_baseline(X_train, Y_train):
    """
    最小二乘拟合固定线性映射 W: 输入导 → 12 导
    X_train: (N, C_in, T)  训练集输入
    Y_train: (N, 12, T)    训练集标签
    返回 W: (12, C_in)  每目标导对每输入导的线性系数
    """
    N, C_in, T = X_train.shape
    # 展开时间维: (N*T, C_in) 和 (N*T, 12)
    X_flat = X_train.transpose(0, 2, 1).reshape(-1, C_in)
    Y_flat = Y_train.transpose(0, 2, 1).reshape(-1, 12)
    # 最小二乘: Y = X @ W.T  =>  W.T = lstsq(X, Y)
    W_T, _, _, _ = np.linalg.lstsq(X_flat, Y_flat, rcond=None)
    W = W_T.T.astype(np.float32)  # (12, C_in)
    # 验证基线质量（训练集上的 CC）
    Y_base_flat = X_flat @ W_T
    base_cc = np.corrcoef(Y_flat.flatten(), Y_base_flat.flatten())[0, 1]
    print(f"线性基线拟合完成: W 形状 {W.shape}, 训练集基线 CC = {base_cc:.4f}")
    return W


# ---------------- 数据 ----------------
def make_data_v3(task, quick=False):
    """
    返回 (X, Y, sids)；task: 'single2twelve' | 'six2twelve'
    单导 X 加派生通道 → (N, 4, 5000)；六导原信号 → (N, 6, 5000)
    """
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"),
        os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000,
        max_subjects=3 if quick else None,
    )
    d = res["six2twelve"] if task == "six2twelve" else res["single2twelve"]
    if d is None:
        raise RuntimeError(f"build_dataset_aligned 未产出 {task}")
    X = d["X"].astype(np.float32)  # (N, C_in, 5000)
    Y = d["Y"].astype(np.float32)  # (N, 12, 5000)
    sids = res["subject_ids"].copy()

    # 单导加派生通道
    if task == "single2twelve":
        X = add_derived_channels(X)
        print(f"单导派生通道: X 形状 {X.shape}（通道: I, dI, d²I, 包络）")

    if quick:
        X, Y, sids = X[:50], Y[:50], sids[:50]
    return torch.from_numpy(X), torch.from_numpy(Y), sids


def split_by_subject(X, Y, sids, val_frac=0.2, seed=42):
    """按被试切训练/验证：同一被试所有段只落一侧（防泄漏）"""
    rng = np.random.RandomState(seed)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])
    if val_mask.all():
        val_mask[0] = False
    if not val_mask.any():
        val_mask[0] = True
    return (X[~val_mask], Y[~val_mask]), (X[val_mask], Y[val_mask])


# ---------------- 训练 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="single2twelve")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambda_mse", type=float, default=1.0)
    ap.add_argument("--quick", action="store_true", help="前50段×2epoch 验证链路")
    args = ap.parse_args()

    if args.quick:
        args.epochs = 2
        args.batch = 8

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    X, Y, sids = make_data_v3(args.task, quick=args.quick)
    (Xtr, Ytr), (Xva, Yva) = split_by_subject(X, Y, sids)
    print(f"数据集 {args.task}: 总 {len(X)} 段（{len(set(sids.tolist()))} 被试）"
          f"→ 训练 {len(Xtr)} 段 / 验证 {len(Xva)} 段")
    print(f"输入通道数: {X.shape[1]}（单导=4派生通道, 六导=6原通道）")

    os.makedirs(OUT_DIR, exist_ok=True)
    n_in = X.shape[1]
    model = CNNBaselineV3(n_in)

    # 拟合线性残差基线（仅用训练集）
    W = fit_linear_baseline(Xtr.numpy(), Ytr.numpy())
    model.set_linear_baseline(W)
    model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    losses, val_ccs = [], []
    best_cc = -1.0
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            xb = Xtr[idx].to(device); yb = Ytr[idx].to(device)
            opt.zero_grad()
            yp = model(xb)
            mse_norm = rmse(yp, yb) ** 2 / (yb.var() + 1e-8)
            loss = (1 - pearson_cc(yp, yb)) + args.lambda_mse * mse_norm
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        losses.append(tot / nb)

        # 验证：全局 CC
        model.eval()
        with torch.no_grad():
            yp_all = model(Xva.to(device))
            yp_c = yp_all - yp_all.mean(dim=-1, keepdim=True)
            yt_c = Yva.to(device) - Yva.to(device).mean(dim=-1, keepdim=True)
            denom = yp_c.norm(dim=-1) * yt_c.norm(dim=-1)
            cc = ((yp_c * yt_c).sum(dim=-1) / (denom + 1e-8)).mean().item()
        val_ccs.append(cc)
        print(f"epoch {ep + 1}/{args.epochs}: loss={losses[-1]:.4f}  val_CC={cc:.4f}")
        if cc > best_cc:
            best_cc = cc
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"cnn_v3_{args.task}_best.pt"))

    # loss 曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(losses, marker="o", label="train loss")
        plt.plot(val_ccs, marker="s", label="val CC")
        plt.title(f"cnn_v3 {args.task}")
        plt.xlabel("epoch"); plt.ylabel("value"); plt.legend()
        plt.savefig(os.path.join(OUT_DIR, f"cnn_v3_{args.task}_loss.png"))
        plt.close()
        print(f"已保存 loss 曲线: cnn_v3_{args.task}_loss.png")
    except Exception as e:
        print(f"[提示] matplotlib 画图跳过: {e}")

    print(f"最佳验证 CC: {best_cc:.4f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 验证 --quick 单导模式跑通（loss 下降 + 输出形状正确）**

Run（PowerShell，在 `竞赛\baseline\scripts` 目录下）：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" train_v3.py --task single2twelve --quick
```
Expected: 输出包含"单导派生通道: X 形状 (50, 4, 5000)"、"线性基线拟合完成"、2 个 epoch 的 loss 和 val_CC，loss 应下降或 val_CC 应上升，最后保存 best.pt 和 loss.png。若报错则根据错误信息修复。

- [ ] **Step 3: 验证 --quick 六导模式跑通**

Run：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" train_v3.py --task six2twelve --quick
```
Expected: 输出包含"输入通道数: 6（单导=4派生通道, 六导=6原通道）"、2 个 epoch 的 loss 和 val_CC，保存 best.pt 和 loss.png。

- [ ] **Step 4: Commit**

```powershell
cd "D:\obsidian\obsidian\竞赛"
git add baseline/scripts/train_v3.py
git commit -m "feat: train_v3.py V3训练循环（派生通道 + 线性基线拟合 + U-Net skip模型）"
```

---

### Task 3: evaluate_v3.py — 评估脚本

**Files:**
- Create: `竞赛/baseline/scripts/evaluate_v3.py`

**Interfaces:**
- Consumes: `train_v3.make_data_v3`, `train_v3.split_by_subject`, `models_v3.CNNBaselineV3`, `torch`, `numpy`
- Produces: `evaluate_v3.py` 脚本，CLI `--task {single2twelve,six2twelve}`；产出 `results/cnn_v3_{task}_evaluate.txt`（每导联 CC + 全导联平均 + RMSE + RMSE 加分）

- [ ] **Step 1: 创建 evaluate_v3.py，写入完整评估脚本**

```python
"""evaluate_v3.py —— V3 评估（与 v2 完全隔离）

- 复用 train_v3.py 的 make_data_v3 / split_by_subject（同一 seed=42）
- 加载 cnn_v3_{task}_best.pt，推理验证集
- 输出：每导联 CC、全导联平均 CC（r）、RMSE、RMSE 加分
- 用法：python evaluate_v3.py --task single2twelve
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train_v3 import make_data_v3, split_by_subject, fit_linear_baseline
from models_v3 import CNNBaselineV3

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "..", "results")

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]


def per_lead_cc_numpy(yp, yt):
    """每导联 Pearson CC。yp/yt: (N, leads, T) numpy"""
    leads = []
    for i in range(yp.shape[1]):
        a, b = yp[:, i], yt[:, i]
        a = a - a.mean(); b = b - b.mean()
        r = float((a * b).sum() / (np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum()) + 1e-8))
        leads.append(r)
    return np.array(leads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="single2twelve")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    X, Y, sids = make_data_v3(args.task, quick=False)
    (Xtr, Ytr), (Xva, Yva) = split_by_subject(X, Y, sids, val_frac=0.2, seed=42)
    print(f"验证集: {len(Xva)} 段")

    n_in = X.shape[1]
    model = CNNBaselineV3(n_in)

    # 重新拟合线性基线（与训练时一致，仅用训练集）
    W = fit_linear_baseline(Xtr.numpy(), Ytr.numpy())
    model.set_linear_baseline(W)

    ckpt = os.path.join(OUT_DIR, f"cnn_v3_{args.task}_best.pt")
    if not os.path.exists(ckpt):
        print(f"[错误] 找不到 {ckpt}，先运行 train_v3.py")
        return
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    model.to(device).eval()

    with torch.no_grad():
        yp = model(Xva.to(device)).cpu().numpy()
    yt = Yva.numpy()

    cc_per = per_lead_cc_numpy(yp, yt)
    r_mean = float(cc_per.mean())
    rmse_val = float(np.sqrt(((yp - yt) ** 2).mean()))
    bonus = 10.0 if rmse_val <= 70.0 else 10.0 / (rmse_val / 70.0)

    lines = [
        f"== cnn_v3 {args.task}（验证集 {len(Xva)} 段）==",
        f"全导联平均 CC（r）: {r_mean:.4f}",
        f"RMSE (uV): {rmse_val:.2f}    RMSE 加分: {bonus:.2f}",
        "每导联 CC:",
    ]
    lines += [f"  {name}: {c:.4f}" for name, c in zip(LEAD_NAMES, cc_per)]
    txt = "\n".join(lines)
    print(txt)
    out = os.path.join(OUT_DIR, f"cnn_v3_{args.task}_evaluate.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 验证对 --quick 单导 checkpoint 跑评估（输出格式正确）**

Run：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" evaluate_v3.py --task single2twelve
```
Expected: 输出包含"全导联平均 CC（r）"、"RMSE"、"RMSE 加分"、12 行每导联 CC（I/II/III/aVR/aVL/aVF/V1-V6），并保存 evaluate.txt。CC 值可能较低（因为用的是 --quick 的 2 epoch checkpoint），但格式必须正确。

- [ ] **Step 3: Commit**

```powershell
cd "D:\obsidian\obsidian\竞赛"
git add baseline/scripts/evaluate_v3.py
git commit -m "feat: evaluate_v3.py V3评估脚本（每导联CC + RMSE + 加分，与v2隔离）"
```

---

### Task 4: 六导 v2 baseline 补跑（前置依赖）

**Files:**
- 无新建/修改（用 v2 现有代码）
- Produces: `results/cnn_six2twelve_best.pt` + `evaluate.txt` + `loss.png`

**说明：** 六导 v2 当前完全空白，必须先补跑 baseline 才能对比 v3 增益。用 v2 的 train.py 和 evaluate.py，不改任何代码。

- [ ] **Step 1: 用 v2 train.py 跑六导全量训练**

Run（在 `竞赛\baseline\scripts` 目录下）：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" train.py --model cnn --task six2twelve --epochs 5 --batch 8 --lr 1e-3
```
Expected: 5 个 epoch，loss 下降，val_CC 上升，保存 `cnn_six2twelve_best.pt` 和 `loss.png`。此任务在 4090 上预计几分钟。

- [ ] **Step 2: 用 v2 evaluate.py 跑六导评估**

Run：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" evaluate.py --model cnn --task six2twelve
```
Expected: 输出六导 v2 baseline 的全导联平均 CC、RMSE、每导联 CC，保存 `cnn_six2twelve_evaluate.txt`。记录 baseline CC 值（用于 Task 6 对比）。

- [ ] **Step 3: Commit results**

```powershell
cd "D:\obsidian\obsidian\竞赛"
git add baseline/results/cnn_six2twelve_best.pt baseline/results/cnn_six2twelve_evaluate.txt baseline/results/cnn_six2twelve_loss.png
git commit -m "results: 六导v2 baseline（cnn_six2twelve，补跑，用于v3对比）"
```

---

### Task 5: 单导 v3 全量训练 + 评估

**Files:**
- 无新建/修改（用 Task 1-3 创建的 v3 代码）
- Produces: `results/cnn_v3_single2twelve_best.pt` + `evaluate.txt` + `loss.png`

- [ ] **Step 1: 单导 v3 全量训练（20 epoch / batch 64）**

Run（在 `竞赛\baseline\scripts` 目录下）：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" train_v3.py --task single2twelve --epochs 20 --batch 64 --lr 1e-3
```
Expected: 20 个 epoch，loss 持续下降，val_CC 上升。在 4090 上预计 10-20 分钟（数据加载+R波检测首次较慢）。最佳 val_CC 应 ≥ 0.15（20 epoch 后应接近或超过 0.20）。保存 best.pt 和 loss.png。

- [ ] **Step 2: 单导 v3 评估**

Run：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" evaluate_v3.py --task single2twelve
```
Expected: 输出全导联平均 CC、RMSE、12 导联逐导联 CC，保存 evaluate.txt。

- [ ] **Step 3: 检查验收标准（单导 CC ≥ 0.20）**

Run：
```powershell
Get-Content "D:\obsidian\obsidian\竞赛\baseline\results\cnn_v3_single2twelve_evaluate.txt" | Select-String "全导联平均"
```
Expected: 读取全导联平均 CC 值。若 ≥ 0.20 则单导验收通过。若 < 0.20，记录实际值，检查 loss 曲线是否收敛（是否需要加 epoch），并在 Task 7 记录差距。

- [ ] **Step 4: Commit results**

```powershell
cd "D:\obsidian\obsidian\竞赛"
git add baseline/results/cnn_v3_single2twelve_best.pt baseline/results/cnn_v3_single2twelve_evaluate.txt baseline/results/cnn_v3_single2twelve_loss.png
git commit -m "results: 单导v3全量训练+评估（cnn_v3_single2twelve，20epoch）"
```

---

### Task 6: 六导 v3 全量训练 + 评估

**Files:**
- 无新建/修改
- Produces: `results/cnn_v3_six2twelve_best.pt` + `evaluate.txt` + `loss.png`

- [ ] **Step 1: 六导 v3 全量训练（20 epoch / batch 64）**

Run：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" train_v3.py --task six2twelve --epochs 20 --batch 64 --lr 1e-3
```
Expected: 20 个 epoch，loss 下降，val_CC 上升。六导输入信息更丰富，CC 应显著高于单导。最佳 val_CC 应 ≥ 0.30（目标 0.35）。保存 best.pt 和 loss.png。

- [ ] **Step 2: 六导 v3 评估**

Run：
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
& "E:\Users\miao\anaconda3\python.exe" evaluate_v3.py --task six2twelve
```
Expected: 输出全导联平均 CC、RMSE、12 导联逐导联 CC，保存 evaluate.txt。

- [ ] **Step 3: 检查验收标准（六导 CC ≥ 0.35）+ 与 v2 baseline 对比**

Run：
```powershell
Write-Output "=== 六导 v2 baseline ==="; Get-Content "D:\obsidian\obsidian\竞赛\baseline\results\cnn_six2twelve_evaluate.txt" | Select-String "全导联平均"
Write-Output "=== 六导 v3 ==="; Get-Content "D:\obsidian\obsidian\竞赛\baseline\results\cnn_v3_six2twelve_evaluate.txt" | Select-String "全导联平均"
```
Expected: 对比 v2 和 v3 的六导 CC。v3 应高于 v2。若 v3 ≥ 0.35 则六导验收通过。若 < 0.35，记录实际值和与 v2 的增益，在 Task 7 记录。

- [ ] **Step 4: Commit results**

```powershell
cd "D:\obsidian\obsidian\竞赛"
git add baseline/results/cnn_v3_six2twelve_best.pt baseline/results/cnn_v3_six2twelve_evaluate.txt baseline/results/cnn_v3_six2twelve_loss.png
git commit -m "results: 六导v3全量训练+评估（cnn_v3_six2twelve，20epoch）"
```

---

### Task 7: 结果对比 + 验收记录

**Files:**
- Create: `竞赛/docs/results/2026-09-02-cnn-v3-results.md`（若目录不存在则创建）

**Interfaces:**
- Consumes: `results/cnn_single2twelve_evaluate.txt`, `results/cnn_six2twelve_evaluate.txt`, `results/cnn_v3_single2twelve_evaluate.txt`, `results/cnn_v3_six2twelve_evaluate.txt`
- Produces: 结果对比文档，含 v2 vs v3 并排对比表、每导联 CC 对比、验收标准检查

- [ ] **Step 1: 收集四个 evaluate.txt 的关键数据**

Run：
```powershell
Write-Output "=== 单导 v2 ==="; Get-Content "D:\obsidian\obsidian\竞赛\baseline\results\cnn_single2twelve_evaluate.txt"
Write-Output "=== 单导 v3 ==="; Get-Content "D:\obsidian\obsidian\竞赛\baseline\results\cnn_v3_single2twelve_evaluate.txt"
Write-Output "=== 六导 v2 ==="; Get-Content "D:\obsidian\obsidian\竞赛\baseline\results\cnn_six2twelve_evaluate.txt"
Write-Output "=== 六导 v3 ==="; Get-Content "D:\obsidian\obsidian\竞赛\baseline\results\cnn_v3_six2twelve_evaluate.txt"
```
Expected: 输出四个评估文件的完整内容，用于填写对比表。

- [ ] **Step 2: 创建结果对比文档**

创建 `竞赛/docs/results/2026-09-02-cnn-v3-results.md`，内容包含：
1. **总览对比表**：单导 v2 vs v3（CC、RMSE、加分）、六导 v2 vs v3（CC、RMSE、加分）
2. **每导联 CC 对比表**：12 导联 × 4 列（单导v2、单导v3、六导v2、六导v3）
3. **验收标准检查**：单导 CC ≥ 0.20（通过/未通过+实际值）、六导 CC ≥ 0.35（通过/未通过+实际值）
4. **关键发现**：哪些导联提升最大、哪些仍困难（V1/V2 预期最低）、派生通道和 skip 的效果分析
5. **后续建议**：若未达标，下一步优化方向（加 epoch / 调 λ / 频域分支 / Transformer v3）

所有数值从 Step 1 的输出中据实填写，不编造。

- [ ] **Step 3: Commit 结果文档 + 实施计划**

```powershell
cd "D:\obsidian\obsidian\竞赛"
git add docs/results/2026-09-02-cnn-v3-results.md docs/plans/2026-09-02-cnn-v3-implementation.md
git commit -m "docs: CNN V3结果对比 + 实施计划（v2 vs v3，单导+六导）"
```

---

## 自检记录

**1. Spec 覆盖检查：**
- ✅ U-Net skip concat（E2→D1, E1→D2）：Task 1 models_v3.py
- ✅ 每导联独立解码器 ×12：Task 1 ModuleList(12)
- ✅ 线性残差基线：Task 1 register_buffer + Task 2 fit_linear_baseline
- ✅ 单导派生通道 [I,dI,d²I,包络]：Task 2 add_derived_channels
- ✅ 六导原信号：Task 2 make_data_v3 六导不加派生
- ✅ 全部隔离（不 import v2）：Task 1/2/3 均独立文件，仅共享 load_ecg
- ✅ 训练配置 batch64/20epoch/lr1e-3：Task 2 默认参数
- ✅ 验收标准单导≥0.20/六导≥0.35：Task 5/6/7
- ✅ 六导 v2 baseline 补跑：Task 4
- ✅ 结果对比文档：Task 7

**2. Placeholder 扫描：** 无 TBD/TODO/"implement later"/"add appropriate error handling"。所有代码步骤均有完整可复制代码，所有验证步骤均有具体命令和预期输出。

**3. 类型一致性检查：**
- `CNNBaselineV3(n_leads_in, hidden=128)` 在 Task 1 定义，Task 2/3 一致使用
- `set_linear_baseline(W)` 在 Task 1 定义，Task 2/3 一致调用
- `fit_linear_baseline(X_train, Y_train) → W (12, C_in)` 在 Task 2 定义，Task 3 一致 import
- `add_derived_channels(X) → (N,4,5000)` 在 Task 2 定义
- `make_data_v3(task, quick) → (X,Y,sids)` 在 Task 2 定义，Task 3 一致 import
- 输入输出形状 `(B, C_in, 5000) → (B, 12, 5000)` 全局一致
- CLI 参数名 `--task`/`--epochs`/`--batch`/`--lr`/`--quick` 在 Task 2/3 一致
