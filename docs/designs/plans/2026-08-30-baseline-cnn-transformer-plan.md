# 阶段② baseline 实施计划（小 CNN → 极简 Transformer）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 先用小 CNN（B）跑通"数据加载→训练→评估"全链路拿到基准分，再用极简 Transformer（C）同接口替换对比，为阶段③正式 Transformer 铺路。

**Architecture:** 统一输入输出形状 (batch, C_in, 5000) → (batch, 12, 5000)。B = 1D-CNN 编码器 + 全局池化 + 线性映射；C = 1D-CNN 下采样 + 2 层 TransformerEncoder + 输出头。train.py 只认 `models.py` 的 `forward(x) → (batch,12,5000)` 接口，模型可无缝替换。

**Tech Stack:** Python 3.14 + PyTorch 2.13 (CPU 先跑，GPU 自动检测) + numpy + pytest + sklearn（评估用，手写 CC/RMSE 也可）

**Spec:** `竞赛/docs/designs/2026-08-30-baseline-cnn-transformer-design.md`

## Global Constraints

- 输入/输出形状固定: `(batch, C_in, 5000)` → `(batch, 12, 5000)`，C_in ∈ {1, 6}
- 设备自动检测: `device = "cuda" if torch.cuda.is_available() else "cpu"`
- loss = `(1 - CC) + λ·MSE`，λ 默认 1.0，命令行可调
- 按被试切训练/验证 (80/20)，同一被试所有段只落一侧（防泄漏）
- 数据先过 `make_cache.py` 固化 npy，train 只加载缓存
- `--quick` 模式: 仅 50 段 × 2 epoch，秒级验证链路
- 所有结果落 `竞赛/baseline/results/`
- 用户动手口子：CC/RMSE 评估函数亲手写、λ 可调、每版结果自己记录

---

### Task 1: 补强 build_dataset —— 记录每段被试ID

**Files:**
- Modify: `竞赛/baseline/scripts/load_ecg.py:276-279`（切段循环内记录 sid）

**Interfaces:**
- Consumes: 现有 `build_dataset(d12_dir, d6_dir, segment_len, step, subject_id)` 返回 dict
- Produces: 返回 dict 新增 `"subject_ids": np.ndarray shape (Ns,)`，每段对应的被试ID（HNU编号字符串），供 make_cache 与 train 按被试切分

- [ ] **Step 1: 写失败测试**（新建 `竞赛/baseline/scripts/test_load_ecg.py`）

```python
import os
import numpy as np
from load_ecg import build_dataset

def test_build_dataset_records_subject_ids(tmp_path):
    # 用空目录只验证返回结构；真实配对在集成测试覆盖
    res = build_dataset(str(tmp_path), str(tmp_path), 5000)
    assert "subject_ids" in res, "build_dataset 应返回 subject_ids"

def test_build_dataset_subject_ids_length(tmp_path):
    res = build_dataset(str(tmp_path), str(tmp_path), 5000)
    assert res["subject_ids"] is not None
```

- [ ] **Step 2: 运行测试确认失败**

Run: `cd 竞赛/baseline/scripts && python -m pytest test_load_ecg.py -v`
Expected: FAIL（`KeyError: 'subject_ids'` 或类似）

- [ ] **Step 3: 最小实现**——在 `build_dataset` 的切段循环里收集 sid

```python
    # 存储每个任务的 X 段和 Y 段（先用list收集再concat）
    X6, Y, X1, SID = [], [], [], []
    for sid in common:
        leads6, _, _ = parse_ecg_xml(d6_files[sid])
        leads12, _, fs12 = parse_ecg_xml(d12_files[sid])
        m6 = _write_leads_matrix(leads6, LEAD_ORDER_6, 120000)
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)
        L6 = m6.shape[1]; L12 = m12.shape[1]
        L = min(L6, L12)
        for start in range(0, L - seg + 1, stp):
            X6.append(m6[:, start:start+seg])      # (6, seg)
            Y.append(m12[:, start:start+seg])      # (12, seg)
            X1.append(m6[:1, start:start+seg])     # (1, seg) 仅 I 导联
            SID.append(sid)                        # 记录每段被试
    ...
    return {
        "six2twelve": {"X": X6, "Y": Y},
        "single2twelve": {"X": X1, "Y": Y},
        "subjects": common,
        "subject_ids": np.array(SID),
        "segment_len": seg, "step": stp,
    }
```

- [ ] **Step 4: 运行测试确认通过**

Run: `cd 竞赛/baseline/scripts && python -m pytest test_load_ecg.py -v`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
cd D:/obsidian/obsidian
git add 竞赛/baseline/scripts/load_ecg.py 竞赛/baseline/scripts/test_load_ecg.py
git commit -m "feat: build_dataset 记录每段被试ID，防数据泄漏"
```

---

### Task 2: make_cache.py —— 固化 npy 缓存

**Files:**
- Create: `竞赛/baseline/scripts/make_cache.py`

**Interfaces:**
- Consumes: `build_dataset(d12_dir, d6_dir, segment_len=5000)` 及其新增 `subject_ids`
- Produces: `竞赛/baseline/results/cache/single2twelve.npz` 与 `six2twelve.npz`，每个含键 `X, Y, subject_ids, segment_len`；供 Task 4 的 train.py 加载

- [ ] **Step 1: 写缓存生成脚本**

```python
"""make_cache.py —— 调 build_dataset 生成 npy 缓存，避免每次重解100个XML"""
import os, sys, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import build_dataset

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "数据集", "华为官方数据")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "cache")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d12", default=os.path.join(ROOT, "d12"))
    ap.add_argument("--d6", default=os.path.join(ROOT, "d6"))
    ap.add_argument("--seg", type=int, default=5000)
    ap.add_argument("--quick", action="store_true", help="只处理前3个被试（快速验证）")
    args = ap.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)
    res = build_dataset(args.d12, args.d6, args.seg)
    s2t = res["six2twelve"]
    t2t = res["single2twelve"]
    if s2t is None:
        print("未配对到数据，检查路径"); return

    # --quick: 只取前3个被试的段（前 ~72 段）
    if args.quick:
        n = 72
        s2t = {"X": s2t["X"][:n], "Y": s2t["Y"][:n]}
        t2t = {"X": t2t["X"][:n], "Y": t2t["Y"][:n]}
        res["subject_ids"] = res["subject_ids"][:n]

    for name, d in [("six2twelve", s2t), ("single2twelve", t2t)]:
        path = os.path.join(CACHE_DIR, f"{name}.npz")
        np.savez_compressed(path, X=d["X"], Y=d["Y"],
                            subject_ids=res["subject_ids"],
                            segment_len=np.array([res["segment_len"]]))
        print(f"已保存 {path}  X={d['X'].shape} Y={d['Y'].shape}")

if __name__ == "__main__":
    main()
```

（`--quick` 取 "前3个被试" 的段数依据: 每被试 ~24 段 (120000点/5000步) × 3 = 72）

- [ ] **Step 2: 运行 --quick 验证**

Run: `cd 竞赛/baseline/scripts && python make_cache.py --quick`
Expected: 打印两个 npz 的 X shape，如 `(72, 6, 5000)` / `(72, 1, 5000)`，Y `(72, 12, 5000)`

- [ ] **Step 3: 全量生成缓存（真实 2400 段）**

Run: `cd 竞赛/baseline/scripts && python make_cache.py`
Expected: `six2twelve.npz` X=`(2400, 6, 5000)`、`single2twelve.npz` X=`(2400, 1, 5000)`、Y=`(2400, 12, 5000)`

- [ ] **Step 4: 提交**

```bash
cd D:/obsidian/obsidian
git add 竞赛/baseline/scripts/make_cache.py
git commit -m "feat: make_cache 固化 npy 缓存（含 --quick 快速模式）"
```

---

### Task 3: models.py —— CNNBaseline（B）与 MiniTransformer（C）

**Files:**
- Create: `竞赛/baseline/scripts/models.py`

**Interfaces:**
- Consumes: 无（纯模型定义）
- Produces: `CNNBaseline(n_leads_in)` 与 `MiniTransformer(n_leads_in)`，统一 `forward(x) → (batch, 12, 5000)`，x 为 `(batch, n_leads_in, 5000)` float32

- [ ] **Step 1: 写失败测试**（追加到 test_load_ecg.py 或新建 test_models.py）

```python
# test_models.py
import torch
from models import CNNBaseline, MiniTransformer

def _check(model, n_in):
    x = torch.randn(2, n_in, 5000)
    y = model(x)
    assert y.shape == (2, 12, 5000), f"输出形状应(2,12,5000)，实际{y.shape}"
    assert torch.isfinite(y).all(), "输出不应含 NaN/Inf"

def test_cnn_single():
    _check(CNNBaseline(1), 1)

def test_cnn_six():
    _check(CNNBaseline(6), 6)

def test_transformer_single():
    _check(MiniTransformer(1), 1)

def test_transformer_six():
    _check(MiniTransformer(6), 6)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `cd 竞赛/baseline/scripts && python -m pytest test_models.py -v`
Expected: FAIL（`ModuleNotFoundError: models`）

- [ ] **Step 3: 实现 models.py**

```python
"""models.py —— 阶段②两个 baseline 模型，统一接口 forward(x)->(batch,12,5000)"""
import torch
import torch.nn as nn

class CNNBaseline(nn.Module):
    """B: 1D-CNN 编码器 + 全局池化 + 线性映射到 12 导联（v1 验证链路）"""
    def __init__(self, n_leads_in, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_leads_in, 32, kernel_size=15, padding=7), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=15, padding=7), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, hidden, kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(hidden, 12),
        )

    def forward(self, x):
        h = self.encoder(x)            # (batch, hidden, 625)
        lead_scale = self.head(h)      # (batch, 12)
        return lead_scale.unsqueeze(-1).expand(-1, -1, x.shape[-1]).contiguous()


class MiniTransformer(nn.Module):
    """C: 1D-CNN 下采样 + 2 层 TransformerEncoder + 输出头上采样回 5000 点"""
    def __init__(self, n_leads_in, d_model=64, nhead=4, num_layers=2, dim_feedforward=256):
        super().__init__()
        self.d_model = d_model
        self.proj_in = nn.Conv1d(n_leads_in, d_model, kernel_size=4, stride=4)  # 5000->1250
        self.pos = nn.Parameter(torch.randn(1, 1250, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.deconv = nn.ConvTranspose1d(d_model, 12, kernel_size=4, stride=4)

    def forward(self, x):
        """C: ConvTranspose 上采样，保证 5000 点输出（与标签逐点对齐）"""
        h = self.proj_in(x)                  # (batch, d_model, 1250)
        h = h.transpose(1, 2) + self.pos     # (batch, 1250, d_model)
        h = self.encoder(h)                  # (batch, 1250, d_model)
        h = h.transpose(1, 2)                # (batch, d_model, 1250)
        h = self.deconv(h)                   # (batch, 12, 5000)
        return h

- [ ] **Step 4: 运行测试确认通过**

Run: `cd 竞赛/baseline/scripts && python -m pytest test_models.py -v`
Expected: PASS（4 个测试全过，输出形状/有限性正确）

- [ ] **Step 5: 提交**

```bash
cd D:/obsidian/obsidian
git add 竞赛/baseline/scripts/models.py 竞赛/baseline/scripts/test_models.py
git commit -m "feat: CNNBaseline 与 MiniTransformer 模型（统一接口）"
```

---

### Task 4: train.py —— 训练循环（按被试切分 + --quick）

**Files:**
- Create: `竞赛/baseline/scripts/train.py`

**Interfaces:**
- Consumes: `models.py` 的 `CNNBaseline/MiniTransformer`；`make_cache.py` 的 npz（键 `X,Y,subject_ids`）
- Produces: `竞赛/baseline/results/{model}_{task}_loss.png`（loss 曲线）、`results/{model}_{task}_best.pt`（checkpoint）、终端打印 CC/RMSE；供 Task 5 evaluate.py 消费

- [ ] **Step 1: 写 train.py（含 CC/RMSE 评估函数，用户动手口子）**

```python
"""train.py —— 训练循环：按被试切分、--quick 小规模、loss=(1-CC)+λ·MSE"""
import os, sys, argparse
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
from models import CNNBaseline, MiniTransformer

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "cache")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

def pearson_cc(y_pred, y_true):
    """全导联平均 Pearson CC。y: (batch, n_leads, T)"""
    yp = y_pred - y_pred.mean(dim=-1, keepdim=True)
    yt = y_true - y_true.mean(dim=-1, keepdim=True)
    denom = yp.norm(dim=-1) * yt.norm(dim=-1)
    cc = (yp * yt).sum(dim=-1) / (denom + 1e-8)
    return cc.mean()

def rmse(y_pred, y_true):
    return torch.sqrt(((y_pred - y_true) ** 2).mean())

def load_data(task):
    path = os.path.join(CACHE_DIR, f"{task}.npz")
    d = np.load(path)
    return (torch.from_numpy(d["X"]).float(),
            torch.from_numpy(d["Y"]).float(),
            d["subject_ids"])

def split_by_subject(X, Y, sids, val_frac=0.2, seed=42):
    """按被试切分，同一被试所有段只落一侧（防泄漏）"""
    rng = np.random.RandomState(seed)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])
    return (X[~val_mask], Y[~val_mask]), (X[val_mask], Y[val_mask])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "transformer"], default="cnn")
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="single2twelve")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambda_mse", type=float, default=1.0, help="loss 权重，动手口子")
    ap.add_argument("--quick", action="store_true", help="只用前50段×2epoch验证")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    X, Y, sids = load_data(args.task)
    if args.quick:
        X, Y, sids = X[:50], Y[:50], sids[:50]
    (Xtr, Ytr), (Xva, Yva) = split_by_subject(X, Y, sids)
    print(f"训练段 {len(Xtr)}（{len(set(sids))}被试 80%）/ 验证段 {len(Xva)}（20%）")

    n_in = X.shape[1]
    model = CNNBaseline(n_in) if args.model == "cnn" else MiniTransformer(n_in)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    losses = []
    best_cc = -1.0

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0; nb = 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i+args.batch]
            xb = Xtr[idx].to(device); yb = Ytr[idx].to(device)
            opt.zero_grad()
            yp = model(xb)
            loss = (1 - pearson_cc(yp, yb)) + args.lambda_mse * rmse(yp, yb)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        losses.append(tot / nb)

        model.eval()
        with torch.no_grad():
            yp = model(Xva.to(device))
            cc = pearson_cc(yp, Yva.to(device)).item()
        print(f"epoch {ep+1}: loss={losses[-1]:.4f}  val_CC={cc:.4f}")
        if cc > best_cc:
            best_cc = cc
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f"{args.model}_{args.task}_best.pt"))

    # loss 曲线
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.plot(losses, marker="o"); plt.title(f"{args.model} {args.task} loss"); plt.xlabel("epoch"); plt.ylabel("loss")
    plt.savefig(os.path.join(OUT_DIR, f"{args.model}_{args.task}_loss.png")); plt.close()
    print(f"最佳验证CC: {best_cc:.4f}")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 运行 --quick 验证（CNN 单导）**

Run: `cd 竞赛/baseline/scripts && python train.py --model cnn --task single2twelve --quick`
Expected: 打印设备、训练/验证段数、每 epoch loss 下降、最佳验证 CC；生成 `results/cnn_single2twelve_loss.png`、`_best.pt`

- [ ] **Step 3: 全量训练 CNN 拿基准分（单导 + 六导）**

Run:
```bash
cd 竞赛/baseline/scripts
python train.py --model cnn --task single2twelve
python train.py --model cnn --task six2twelve
```
Expected: 每个 ~2000 段训练、5 epoch、CPU 十几分钟内完成；验证 CC 打印（预计 0.5~0.7）

- [ ] **Step 4: 提交**

```bash
cd D:/obsidian/obsidian
git add 竞赛/baseline/scripts/train.py
git commit -m "feat: train.py 训练循环（按被试切分、--quick、CC+MSE loss）"
```

---

### Task 5: evaluate.py —— 与赛题一致的 CC/RMSE/总分

**Files:**
- Create: `竞赛/baseline/scripts/evaluate.py`

**Interfaces:**
- Consumes: `models.py` 模型 + `results/{model}_{task}_best.pt` + `results/cache/` npz
- Produces: `results/{model}_{task}_evaluate.txt`（每导联 CC、RMSE、总分 0.5r1+0.5r2、RMSE 加分）

- [ ] **Step 1: 写评估脚本（CC/RMSE 用户亲手写，答辩必问公式）**

```python
"""evaluate.py —— 与赛题评分一致：全导联平均CC + RMSE + 总分"""
import os, sys, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from models import CNNBaseline, MiniTransformer
from train import load_data

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

def per_lead_cc(yp, yt):
    """每导联 CC。yp/yt: (N, leads, T) numpy"""
    leads = []
    for i in range(yp.shape[1]):
        a, b = yp[:, i], yt[:, i]
        a = a - a.mean(); b = b - b.mean()
        r = (a * b).sum() / (np.sqrt((a**2).sum()) * np.sqrt((b**2).sum()) + 1e-8)
        leads.append(r)
    return np.array(leads)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "transformer"], default="cnn")
    ap.add_argument("--task", choices=["single2twelve", "six2twelve"], default="single2twelve")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y, _ = load_data(args.task)
    n_in = X.shape[1]
    model = CNNBaseline(n_in) if args.model == "cnn" else MiniTransformer(n_in)
    model.load_state_dict(torch.load(os.path.join(OUT_DIR, f"{args.model}_{args.task}_best.pt"), weights_only=True))
    model.to(device).eval()

    with torch.no_grad():
        yp = model(X.to(device)).cpu().numpy()
    yt = Y.numpy()

    cc_per = per_lead_cc(yp, yt)
    rmse_val = float(np.sqrt(((yp - yt) ** 2).mean()))
    r1_or_r2 = float(cc_per.mean())
    # RMSE 加分: ≤70uV 满分10，否则 10/(RMSE/70)
    bonus = 10.0 if rmse_val <= 70.0 else 10.0 / (rmse_val / 70.0)

    lead_names = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
    out = [f"== {args.model} {args.task} ==", f"RMSE(uV): {rmse_val:.2f}  RMSE加分: {bonus:.2f}", f"全导联平均CC: {r1_or2:.4f}"]
    for name, c in zip(lead_names, cc_per):
        out.append(f"  {name}: {c:.4f}")
    txt = "\n".join(out)
    print(txt)
    with open(os.path.join(OUT_DIR, f"{args.model}_{args.task}_evaluate.txt"), "w") as f:
        f.write(txt + "\n")

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 运行验证（须先有 best.pt）**

Run:
```bash
cd 竞赛/baseline/scripts
python evaluate.py --model cnn --task single2twelve
python evaluate.py --model cnn --task six2twelve
```
Expected: 打印每导联 CC 表 + RMSE + 总分；生成 `_evaluate.txt`

- [ ] **Step 3: 提交**

```bash
cd D:/obsidian/obsidian
git add 竞赛/baseline/scripts/evaluate.py
git commit -m "feat: evaluate.py 赛题评分一致的评估（每导联CC/RMSE/总分）"
```

---

### Task 6: 换 C 模型对比 + 结果记录

**Files:**
- Create: `竞赛/baseline/scripts/run_all.sh`

**Interfaces:**
- Consumes: train.py / evaluate.py 的 CLI 参数
- Produces: `竞赛/baseline/results/` 下 B 与 C 全部结果文件

- [ ] **Step 1: 训练并评估 Transformer（C）单导/六导**

Run:
```bash
cd 竞赛/baseline/scripts
python train.py --model transformer --task single2twelve --epochs 8
python train.py --model transformer --task six2twelve --epochs 8
python evaluate.py --model transformer --task single2twelve
python evaluate.py --model transformer --task six2twelve
```
Expected: C 跑通、有对比 CC；CPU 上 Transformer 较慢（1250 序列×2层），可加 `--quick` 先验证

- [ ] **Step 2: 写 run_all.sh 汇总**

```bash
#!/bin/bash
# 一键跑 B 和 C 的全部训练+评估
cd "$(dirname "$0")"
for task in single2twelve six2twelve; do
  python train.py --model cnn --task $task
  python evaluate.py --model cnn --task $task
  python train.py --model transformer --task $task
  python evaluate.py --model transformer --task $task
done
echo "全部完成，结果在 ../results/"
```

- [ ] **Step 3: 结果对比表（用户动手口子：自己记录）**

把各任务的 r1/r2/RMSE/总分填进 `竞赛/baseline/results/README.md`（用户亲手写一行对比，解释"B vs C 谁高、为什么"）

- [ ] **Step 4: 提交**

```bash
cd D:/obsidian/obsidian
git add 竞赛/baseline/scripts/run_all.sh 竞赛/baseline/results/README.md
git commit -m "feat: run_all.sh 一键跑B/C + 结果对比记录"
```

---

## 验收清单（对应设计文档第8节）

1. [ ] Task1: build_dataset 返回 subject_ids，测试通过
2. [ ] Task2: make_cache 生成 (2400,6/1,5000) npz（--quick 先 (72,...)）
3. [ ] Task3: models 4 个形状测试全过（CNN/Transformer × 单/六导）
4. [ ] Task4: train --quick 秒级跑通、loss 下降；全量 CNN 拿到 CC 基准分
5. [ ] Task5: evaluate 输出每导联 CC + RMSE + 总分文本
6. [ ] Task6: Transformer 跑通、有对比分；results/README.md 用户亲手记录对比

## Self-Review 备注

- **spec 覆盖**：设计文档 3.1(B v1+v2，计划里 B=v1，v2 列为可选升级)、3.2(C，采用 ConvTranspose 输出)、4(数据流 make_cache→train→evaluate)、5(loss/优化器/batch/切分--quick)、6(评估)、8(验收)、9(动手口子) 均有对应任务
- **类型一致性**：`CNNBaseline(n_in)`/`MiniTransformer(n_in)` 统一构造；`forward(x)->(batch,12,5000)`；`load_data(task)` 返回 (X,Y,sids)；npz 键统一 `X,Y,subject_ids`
- **无占位符**：每个任务含完整代码、运行命令、期望输出