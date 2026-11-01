"""train.py — 训练入口（官方口径损失：逐导联合并 CC + 归一化 MSE）

用法：
  python train.py --task six2twelve --kind wavenet_se --epochs 60 --tag v1
  python train.py --task single2twelve --kind wavenet_e --epochs 60 --tag v1
  python train.py --task tzc2twelve --kind wavenet_se --epochs 60 --tag v1

产出：
  weights/{kind}_{task}_{tag}_{seed}.pt    最佳验证 CC 权重
  results/{kind}_{task}_{tag}_{seed}.txt   每导联 CC / r / RMSE 加分
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from models import build_model, LEAD_NAMES

HERE = os.path.dirname(__file__)
WEIGHTS = os.path.join(HERE, "weights")
RESULTS = os.path.join(HERE, "results")
INPUT_SCALE = 1000.0          # µV -> mV，固定缩放（训练与推理一致）


# ==================== 数据 ====================
def load_task(task, seed=42, val_frac=0.2, extra_ptbxl=False, ptbxl_only=False):
    """加载缓存 npz 并按被试划分。输入输出统一缩放到 mV（/1000），
    保持尺度平衡（避免输出层需放大千倍导致的梯度病态）；评估时再转回 µV。

    extra_ptbxl=True：额外加载 PTB-XL 六导数据（19601 段，同步采集无伪影）
    作为辅助训练集（只进训练不进验证，按被试无泄漏）。
    ptbxl_only=True：纯 PTB-XL（训练+验证都在 PTB，用于「无伪影上限」对照实验）。"""
    # —— npy memmap 惰性加载（16GB 机器必需；npy 为非压缩 µV，按页加载，RSS 受页缓存约束）——
    _NPY = {"six2twelve": ("d6_d12_npy", "X6"),
            "single2twelve": ("d6_d12_npy", "X1"),
            "tzc2twelve": ("tzc_d12_npy", "X6"),
            "syn2twelve": ("syn_npy", "X6"),
            "synsingle2twelve": ("syn1_npy", "X1"),
            "mixsingle2twelve": ("mix1s_npy", "X1"),
            "mix2twelve": ("mix_npy", "X6")}
    if task in _NPY and os.path.isdir(os.path.join(HERE, "data", _NPY[task][0])):
        ndir = os.path.join(HERE, "data", _NPY[task][0])
        X = np.load(os.path.join(ndir, _NPY[task][1] + ".npy"), mmap_mode="r")
        Y = np.load(os.path.join(ndir, "Y.npy"), mmap_mode="r")
        sids = np.load(os.path.join(ndir, "sids.npy"))
        rng = np.random.RandomState(seed)
        uniq = sorted(set(sids.tolist()))
        rng.shuffle(uniq)
        n_val = max(1, int(len(uniq) * val_frac))
        val_sids = set(uniq[:n_val])
        vm = np.array([s in val_sids for s in sids])
        ti = np.where(~vm)[0]

        # —— v13：npy 单导任务联合 PTB-XL 单导（I 导）辅助训练（只进训练不进验证）——
        # 与 npz 分支同规则：PTB 为同步采集无伪影数据，单位 mV；华为 npy 为 µV。
        # 拼接视图整表 µV 语义（PTB 段 ×1000），_ToMv 统一 /1000 → mV 训练尺度。
        # 验证集保持华为 mix1s 原划分（与银行基线同 seed 同口径，早停可比）。
        if (extra_ptbxl and task in ("mixsingle2twelve", "synsingle2twelve")
                and os.path.exists(os.path.join(HERE, "data", "ptbxl_d6.npz"))):
            dp = np.load(os.path.join(HERE, "data", "ptbxl_d6.npz"), mmap_mode="r")
            Xp = np.ascontiguousarray(dp["X6"][:, :1])   # I 导 (19601,1,5000) mV，物化 ~390MB
            Yp = dp["Y"]                                  # memmap (19601,12,5000) mV

            class _IdxUvLazy:
                """memmap npy（µV）训练索引视图，按需取段。"""
                def __init__(self, arr, idx):
                    self.arr, self.idx = arr, idx
                def __len__(self):
                    return len(self.idx)
                def __getitem__(self, i):
                    return self.arr[self.idx[i]]
                @property
                def shape(self):
                    return (len(self),) + tuple(self.arr.shape[1:])

            class _ConcatUv:
                """索引 < na → 华为（µV）；否则 → PTB（mV×1000=µV）。整表 µV。"""
                def __init__(self, a_uV, b_mV):
                    self.a, self.b = a_uV, b_mV
                    self.na, self.nb = len(a_uV), len(b_mV)
                def __len__(self):
                    return self.na + self.nb
                def __getitem__(self, i):
                    if i < self.na:
                        return self.a[i]
                    return np.asarray(self.b[i - self.na], dtype=np.float32) * 1000.0
                @property
                def shape(self):
                    return (len(self),) + tuple(self.a.shape[1:])

            class _ToMv:
                """µV → mV（/1000），统一训练尺度。"""
                def __init__(self, inner):
                    self.inner = inner
                def __len__(self):
                    return len(self.inner)
                def __getitem__(self, i):
                    return self.inner[i] / 1000.0
                @property
                def shape(self):
                    return self.inner.shape

            return (_ToMv(_ConcatUv(_IdxUvLazy(X, ti), Xp)),
                    _ToMv(_ConcatUv(_IdxUvLazy(Y, ti), Yp)),
                    torch.from_numpy(np.ascontiguousarray(X[vm]).astype(np.float32)) / INPUT_SCALE,
                    torch.from_numpy(np.ascontiguousarray(Y[vm]).astype(np.float32)) / INPUT_SCALE)

        class _MmapLazy:
            """索引视图 → mV（/1000）。仅按需取段；与 npz 路径同 seed 同切分。"""
            def __init__(self, arr, idx):
                self.arr, self.idx = arr, idx
            def __len__(self):
                return len(self.idx)
            def __getitem__(self, i):
                return self.arr[self.idx[i]] / 1000.0
            @property
            def shape(self):
                return (len(self),) + tuple(self.arr.shape[1:])

        return (_MmapLazy(X, ti), _MmapLazy(Y, ti),
                torch.from_numpy(np.ascontiguousarray(X[vm]).astype(np.float32)) / INPUT_SCALE,
                torch.from_numpy(np.ascontiguousarray(Y[vm]).astype(np.float32)) / INPUT_SCALE)

    if task == "tzc2twelve":
        d = np.load(os.path.join(HERE, "data", "tzc_d12.npz"))
        X, Y, sids = d["X6"], d["Y"], d["sids"]
    elif task == "syn2twelve":
        d = np.load(os.path.join(HERE, "data", "syn_d6_d12.npz"))
        X, Y, sids = d["X6"], d["Y"], d["sids"]
    elif task == "mix2twelve":
        d = np.load(os.path.join(HERE, "data", "mix_d6_d12.npz"))
        X, Y, sids = d["X6"], d["Y"], d["sids"]
    elif task == "watch2twelve":
        d = np.load(os.path.join(HERE, "data", "watch_d12.npz"))
        X, Y, sids = d["X"], d["Y"], d["sids"]
    else:
        d = np.load(os.path.join(HERE, "data", "d6_d12.npz"))
        sids = d["sids"]
        if task == "single2twelve":
            X, Y = d["X1"], d["Y"]
        else:
            X, Y = d["X6"], d["Y"]

    rng = np.random.RandomState(seed)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])

    if ptbxl_only:
        # 纯 PTB-XL 对照实验：按被试划分训练/验证（惰性 memmap 同样适用）
        p = os.path.join(HERE, "data", "ptbxl_d6.npz")
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        dp = np.load(p, mmap_mode="r")
        Xp, Yp, sids_p = dp["X6"], dp["Y"], dp["sids"]
        rng_p = np.random.RandomState(seed)
        uniq_p = sorted(set(sids_p.tolist()))
        rng_p.shuffle(uniq_p)
        n_val_p = max(1, int(len(uniq_p) * val_frac))
        val_sids_p = set(uniq_p[:n_val_p])
        vm = np.array([s in val_sids_p for s in sids_p])
        X_tr = np.ascontiguousarray(Xp[~vm])
        Y_tr = np.ascontiguousarray(Yp[~vm])
        return (X_tr, Y_tr,
                np.ascontiguousarray(Xp[vm]), np.ascontiguousarray(Yp[vm]))

    if extra_ptbxl:
        p = os.path.join(HERE, "data", "ptbxl_d6.npz")
        if task in ("six2twelve", "single2twelve") and os.path.exists(p):
            # ⚠️ 内存设计（2026-09-28 实测死机教训）：
            # PTB-XL 19601 段 × (6+12) 通道 × float32 ≈ 7.1 GB；原版 np.concatenate
            # 拼接物化 → 与 GPU 训练争内存导致 16GB 机器死机。
            # 对策：PTB-XL 用 memmap 只读映射（np.load mmap_mode="r"），
            # 训练集返回「惰性拼接视图」_ConcatLazy（不物化，按需取段），
            # 内存占用从 ~9 GB 降到 ~1.3 GB（华为部分 + 页缓存）。
            dp = np.load(p, mmap_mode="r")
            Xp = dp["X6"]                                        # memmap (19601,6,5000) mV
            Yp = dp["Y"]                                         # memmap (19601,12,5000) mV

            # ⚠️ 单位统一（bug 修复 2026-09-29）：
            # 华为 npz 是 µV，PTB-XL npz 是 mV。若直接拼接，PTB 段被当 µV 用
            # （小 1000 倍）→ loss 异常。修复：_ConcatLazy_uV 内 PTB 段乘 1000
            # 恢复 µV 语义，_LazyScaler 统一 /1000 → mV 训练尺度。
            X_hu_tr_uV = X[~val_mask].astype(np.float32)          # µV
            Y_hu_tr_uV = Y[~val_mask].astype(np.float32)          # µV
            if task == "single2twelve":
                Xp = np.ascontiguousarray(Xp[:, :1])              # I 导（mV，物化 390MB）
                X_hu_tr_uV = X_hu_tr_uV[:, :1] if X_hu_tr_uV.shape[1] != 1 else X_hu_tr_uV

            class _ConcatLazy_uV:
                """索引 < na → 华为（µV）；否则 → PTB（mV×1000=µV）。整表 µV 语义。"""
                def __init__(self, a_uV, b_mV):
                    self.a, self.b = a_uV, b_mV
                    self.na = len(a_uV)
                    self.nb = len(b_mV)
                def __len__(self):
                    return self.na + self.nb
                def __getitem__(self, i):
                    if i < self.na:
                        return self.a[i]
                    return (np.asarray(self.b[i - self.na], dtype=np.float32)) * 1000.0
                @property
                def shape(self):
                    return (len(self),) + tuple(self.a.shape[1:])

            Xtr_raw = _ConcatLazy_uV(X_hu_tr_uV, Xp)              # µV 语义
            Ytr_raw = _ConcatLazy_uV(Y_hu_tr_uV, Yp)              # µV 语义

            class _LazyScaler:
                """µV → mV（/1000），统一训练尺度。"""
                def __init__(self, inner):
                    self.inner = inner
                def __len__(self):
                    return len(self.inner)
                def __getitem__(self, i):
                    return self.inner[i] / 1000.0
                @property
                def shape(self):
                    return self.inner.shape
            return (_LazyScaler(Xtr_raw), _LazyScaler(Ytr_raw),
                    torch.from_numpy(X[val_mask].astype(np.float32)) / INPUT_SCALE,
                    torch.from_numpy(Y[val_mask].astype(np.float32)) / INPUT_SCALE)

    Xtr = torch.from_numpy(X[~val_mask].astype(np.float32)) / INPUT_SCALE
    Ytr = torch.from_numpy(Y[~val_mask].astype(np.float32)) / INPUT_SCALE
    Xva = torch.from_numpy(X[val_mask].astype(np.float32)) / INPUT_SCALE
    Yva = torch.from_numpy(Y[val_mask].astype(np.float32)) / INPUT_SCALE
    return Xtr, Ytr, Xva, Yva


# ==================== 增强 ====================
def augment_batch(x, task):
    """输入增强（v4 策略，轻度相对幅度增强）"""
    B, C, L = x.shape
    std = x.std(dim=2, keepdim=True).clamp(min=1e-3)
    if np.random.random() < 0.3:
        noise_std = np.random.uniform(0.01, 0.03)
        x = x + torch.randn_like(x) * (noise_std * std)
    if np.random.random() < 0.4:
        s = torch.empty(B, 1, 1, device=x.device).uniform_(0.92, 1.08)
        x = x * s
    if np.random.random() < 0.25:
        t = torch.linspace(0, 2 * np.pi, L, device=x.device).view(1, 1, L)
        freq = torch.empty(B, 1, 1, device=x.device).uniform_(0.5, 2.0)
        phase = torch.empty(B, 1, 1, device=x.device).uniform_(0, 2 * np.pi)
        amp = np.random.uniform(0.02, 0.06)
        x = x + amp * std * torch.sin(freq * t + phase)
    return x


# ==================== 指标 ====================
def per_lead_cc_global(yp, yt):
    """赛题口径：每导联所有段合并后算 Pearson CC。yp/yt: (N, 12, L) numpy"""
    N, C, L = yp.shape
    ccs = np.zeros(C)
    for i in range(C):
        a = yp[:, i].reshape(-1).astype(np.float64)
        b = yt[:, i].reshape(-1).astype(np.float64)
        a = a - a.mean(); b = b - b.mean()
        denom = np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum())
        ccs[i] = float((a * b).sum() / (denom + 1e-8))
    return ccs


def cc_rmse_report(yp, yt, task):
    """返回 (r, per_lead_cc, missing_rmse, bonus)。输入为 mV 尺度，RMSE 转回 µV。"""
    ccs = per_lead_cc_global(yp, yt)                # CC 尺度不变
    r = float(ccs.mean())
    if task in ("six2twelve", "tzc2twelve", "syn2twelve", "mix2twelve"):
        miss = np.arange(6, 12)            # V1~V6
    else:
        miss = np.arange(1, 12)            # 除 I 外全部
    yp_uV, yt_uV = yp * INPUT_SCALE, yt * INPUT_SCALE
    rmse_m = float(np.sqrt(((yp_uV[:, miss] - yt_uV[:, miss]) ** 2).mean()))
    bonus = 10.0 if rmse_m <= 70.0 else 10.0 / (rmse_m / 70.0)
    return r, ccs, rmse_m, bonus


# loss 消融开关：由 --loss 控制（见 main）。默认 cc_only
# 依据：2026-09 消融实验（fromscratch/out/abl*.log）——去掉 mse/lvar 后
#       六导逐段 r 0.4029→0.4454（3 seed），单导 0.3945→0.4325，且 seed 波动收窄 10 倍以上。
#       机理：mse/lvar 逼模型拟合「不可从输入推断的采集伪影」（段基线 R²≈0.045），
#       而 RMSE 加分满分需 ≤70µV（永远够不到，边际价值≈0）——为它牺牲 CC 是纯亏。
LOSS_TERMS = {"mse": False, "var": False}


def train_step_loss(yp, yt):
    """训练损失：逐段逐导联 CC 平均 + 归一化 MSE + 对数方差匹配

    动机：仅用 (1-CC)+归一化MSE 时，CC 梯度（尺度不变）在 Adam 归一化下
    会把 MSE 的幅度梯度淹没，模型收敛到"幅度塌缩"（输出≈0.4µV 但仍保形），
    导致 RMSE 加分项几乎拿不到。对数方差项以相对梯度直接驱动幅度匹配，
    使输出恢复生理尺度（≈数百 µV），RMSE 大幅下降且不牺牲 CC。
    """
    B, C, L = yp.shape
    yp_m = yp - yp.mean(dim=-1, keepdim=True)
    yt_m = yt - yt.mean(dim=-1, keepdim=True)
    cc = (yp_m * yt_m).sum(dim=-1) / (yp_m.norm(dim=-1) * yt_m.norm(dim=-1) + 1e-8)
    cc = cc.mean()                                   # 逐段逐导联 CC 平均
    mse = ((yp - yt) ** 2).mean()
    mse_norm = mse / (yt.var() + 1e-8)
    # 对数方差匹配：逐导联 log(var) 的均方误差（幅度/能量尺度的"亲和"约束）
    var_y = yp.var(dim=-1, unbiased=False).clamp_min(1e-8)
    var_t = yt.var(dim=-1, unbiased=False).clamp_min(1e-8)
    lvar = ((var_y.log() - var_t.log()) ** 2).mean()
    total = 1 - cc
    if LOSS_TERMS["mse"]:
        total = total + mse_norm
    if LOSS_TERMS["var"]:
        total = total + 0.5 * lvar
    return total, cc


# ==================== 训练 ====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["six2twelve", "single2twelve", "watch2twelve", "tzc2twelve", "syn2twelve", "synsingle2twelve", "mixsingle2twelve", "mix2twelve"], required=True)
    ap.add_argument("--kind", choices=["wavenet", "wavenet_e", "wavenet_se", "transformer", "vcg_wavenet_e", "vcg_transformer", "dyn_vcg_wavenet", "dyn_vcg_transformer"], default="wavenet_e")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--d_model", type=int, default=256, help="Transformer d_model")
    ap.add_argument("--nhead", type=int, default=8, help="Transformer 注意力头数")
    ap.add_argument("--tf_layers", type=int, default=6, help="Transformer Encoder 层数")
    ap.add_argument("--downsample", type=int, default=10, help="Transformer 下采样倍率")
    ap.add_argument("--n_dict", type=int, default=8, help="动态投影字典大小 K")
    ap.add_argument("--extra-ptbxl", action="store_true",
                    help="联合训练：加入 PTB-XL 六导数据（19601 段，同步采集）")
    ap.add_argument("--ptbxl-only", action="store_true",
                    help="对照实验：纯 PTB-XL 训练+验证（无伪影上限）")
    ap.add_argument("--mask", type=float, default=0.0,
                    help="导联遮蔽比例（0-1）：随机遮蔽输入导联，训练统一稀疏导联生成模型")
    ap.add_argument("--loss", choices=["cc_only", "cc_mse", "cc_var", "full"],
                    default="cc_only",
                    help="损失项：cc_only=(1-cc)【默认,消融证实最优】；full=三项全开(旧行为)")
    args = ap.parse_args()
    LOSS_TERMS["mse"] = args.loss in ("full", "cc_mse")
    LOSS_TERMS["var"] = args.loss in ("full", "cc_var")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(WEIGHTS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    Xtr, Ytr, Xva, Yva = load_task(args.task, seed=42,
                                   extra_ptbxl=args.extra_ptbxl,
                                   ptbxl_only=args.ptbxl_only)
    n_in = Xtr.shape[1]
    if args.ptbxl_only:
        # numpy（PTB 对照实验）→ 转张量走统一训练/评估路径；单位已是 mV
        Xtr = torch.from_numpy(np.ascontiguousarray(Xtr))
        Ytr = torch.from_numpy(np.ascontiguousarray(Ytr))
        Xva = torch.from_numpy(np.ascontiguousarray(Xva))
        Yva = torch.from_numpy(np.ascontiguousarray(Yva))
    # 惰性拼接训练集（extra_ptbxl）需要 DataLoader；普通张量路径保持不变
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
        train_ds = _LazyDS(Xtr, Ytr)
        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                                  num_workers=0, drop_last=False)
        n_batches_per_ep = len(train_loader)
    # 设备打印移到模型构建后

    if args.kind == "transformer":
        model = build_model(args.kind, n_in, hidden=args.hidden,
                            d_model=args.d_model, nhead=args.nhead,
                            num_layers=args.tf_layers, downsample=args.downsample,
                            skip_from_input=(args.task in ("six2twelve", "tzc2twelve", "syn2twelve", "mix2twelve")))
    elif args.kind in ("dyn_vcg_transformer",):
        model = build_model(args.kind, n_in, hidden=args.hidden,
                            d_model=args.d_model, nhead=args.nhead,
                            num_layers=args.tf_layers, downsample=args.downsample,
                            n_dict=args.n_dict)
    elif args.kind in ("dyn_vcg_wavenet",):
        model = build_model(args.kind, n_in, hidden=args.hidden, n_layers=args.layers,
                            n_dict=args.n_dict)
    else:
        model = build_model(args.kind, n_in, hidden=args.hidden, n_layers=args.layers,
                            skip_from_input=(args.task in ("six2twelve", "tzc2twelve", "syn2twelve", "mix2twelve")))
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    rf = model.receptive_field() if hasattr(model, "receptive_field") else "N/A(Transformer)"
    print(f"设备 {device} | 任务 {args.task} | 模型 {args.kind} | 输入 {n_in} 导")
    print(f"参数量 {n_params:,} | 感受野 {rf}")
    if lazy:
        print(f"训练 {len(Xtr)} 段（惰性 memmap，含 PTB-XL）/ 验证 {len(Xva)} 段")
    else:
        print(f"训练 {len(Xtr)} 段 / 验证 {len(Xva)} 段")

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
            # 惰性路径：DataLoader 按批从 memmap 取段（内存安全）
            for xb, yb in train_loader:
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
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm), args.batch):
                idx = perm[i:i + args.batch]
                xb = Xtr[idx].to(device); yb = Ytr[idx].to(device)
                xb = augment_batch(xb, args.task)
                # 导联遮蔽（六导任务）：以 mask 概率随机只保留 1~n_in-1 个导联
                # → 训练"统一稀疏导联生成模型"，可同时服务单导与六导任务
                if args.mask > 0 and xb.shape[1] > 1:
                    for b in range(xb.shape[0]):
                        if np.random.random() < args.mask:
                            n_keep = int(np.random.randint(1, xb.shape[1]))
                            drop = np.random.choice(xb.shape[1], xb.shape[1] - n_keep, replace=False)
                            xb[b, drop] = 0.0
                opt.zero_grad()
                with torch.autocast("cuda"):
                    yp = model(xb).float()
                    loss, cc = train_step_loss(yp, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot_loss += loss.item(); tot_cc += cc.item(); nb += 1
        sched.step()

        # 验证（赛题口径）
        model.eval()
        yp_list = []
        Xva_t = Xva if torch.is_tensor(Xva) else torch.from_numpy(np.ascontiguousarray(Xva))
        Yva_t = Yva if torch.is_tensor(Yva) else torch.from_numpy(np.ascontiguousarray(Yva))
        with torch.no_grad():
            for i in range(0, len(Xva_t), args.batch):
                with torch.autocast("cuda"):
                    yp_list.append(model(Xva_t[i:i + args.batch].to(device)).float().cpu())
        yp_all = torch.cat(yp_list, dim=0).numpy()
        yt_all = Yva_t.numpy()
        r, ccs, rmse_m, bonus = cc_rmse_report(yp_all, yt_all, args.task)
        print(f"ep {ep+1:02d} loss {tot_loss/nb:.4f} trainCC {tot_cc/nb:.4f} | "
              f"val r={r:.4f} 肢体={ccs[:6].mean():.3f} 胸导={ccs[6:].mean():.3f} "
              f"RMSE缺={rmse_m:.0f}µV 加分={bonus:.2f}")

        if r > best_r:
            best_r, best_ep, no_imp = r, ep + 1, 0
            torch.save(model.state_dict(),
                       os.path.join(WEIGHTS, f"{args.kind}_{args.task}_{args.tag}_{args.seed}.pt"))
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"早停 ep {ep+1}")
                break

    # 用最佳权重复评一次，写结果文件
    model.load_state_dict(torch.load(
        os.path.join(WEIGHTS, f"{args.kind}_{args.task}_{args.tag}_{args.seed}.pt"),
        weights_only=True))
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

    lines = [
        f"模型 {args.kind} | 任务 {args.task} | seed {args.seed} | 参数 {n_params:,}",
        f"验证段 {len(Xva)} | 最佳 epoch {best_ep}",
        f"全导联平均 CC (r): {r:.4f}",
        f"肢体导平均 CC: {ccs[:6].mean():.4f} | 胸导平均 CC: {ccs[6:].mean():.4f}",
        f"缺失导联 RMSE: {rmse_m:.2f} µV | RMSE 加分: {bonus:.2f}",
        "每导联 CC:",
    ]
    lines += [f"  {n}: {c:.4f}" for n, c in zip(LEAD_NAMES, ccs)]
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(RESULTS, f"{args.kind}_{args.task}_{args.tag}_{args.seed}.txt"),
              "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print("已保存权重与结果")


if __name__ == "__main__":
    main()
