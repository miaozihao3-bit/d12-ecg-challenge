"""evaluate.py — Step5：赛题口径评分（从零手搓版）

## 官方原文（赛题一 PDF · 五、评估指标）

    （1）单导联重构十二导联：全导联平均相关系数 r1
    （2）六导联重构十二导联：全导联平均相关系数 r2；加分项（10 分）：缺失导联平均 RMSE
    得分规则：0.5×r1 + 0.5×r2
    加分项规则：RMSE ≤ 70 μV 时 10 分；否则按 10 / (RMSE / 70)

## 口径歧义（必须自己定清楚，否则分数没有可比性）

官方只说「全导联平均相关系数」，**没说清每个导联的 CC 是「逐段算」还是「合并算」**。
两种都自洽，但结果差很多：

    口径 A「逐段平均」（本文件默认）
        每段（每条记录）每个导联算一次 Pearson CC → 再对所有段、所有导联取平均。
        对应组委会逐条记录评分的自然实现：拿 N 条测试记录，逐条出分，再平均。
        倾向让分数更高 —— 因为段内自比，不受段间基线/幅度跳变影响。

    口径 B「每导联合并」
        同一导联把所有段的点首尾拼成一条长序列 → 再算一次 Pearson CC。
        段与段之间的跳变、各段均值差异都会计入分母，分数偏低。

    d6_d12 验证集实测差异约 +0.04（0.29 vs 0.25 量级），**不是可以忽略的零头**。

本实现同时算出两种口径并都返回，主口径由 cc_mode 控制（默认 "segment"）。

## 另外两个易错细节

- **缺失导联**：六导任务的缺失导联是 V1~V6（输入已有 I~aVF）；单导任务则是除 I 外的 11 个。
- **RMSE 单位**：训练常把数据缩放成 mV，算 RMSE 时**必须乘回 1000**，
  否则会得出「RMSE=0.75 → 满分」这种荒谬结论。
"""
from __future__ import annotations

import os
import sys
from typing import Literal

import numpy as np

# 注意：这里**不要**在顶层 import torch / model。
# 评分逻辑是纯 numpy 的，保持它无 torch 依赖有两个好处：
#   ① 口径校验脚本可以单独运行，不会触发 OpenMP/MKL 双份运行时冲突
#      （OMP: Error #15 libiomp5md.dll already initialized）
#   ② 评估逻辑可被独立复用/测试
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]
MV_TO_UV = 1000.0
MISSING_SIX = np.arange(6, 12)     # 六导任务缺失 V1~V6
MISSING_SINGLE = np.arange(1, 12)  # 单导任务缺失 II~V6（11 个）

CCMode = Literal["segment", "merged"]


# ----------------------------------------------------------------------
# 两种 CC 口径
# ----------------------------------------------------------------------
def per_segment_cc(yp: np.ndarray, yt: np.ndarray) -> np.ndarray:
    """口径 A：每段每导联算一次 Pearson CC。

    yp, yt : (N, 12, L)
    返回   : (N, 12) 每段每导联的 CC
    """
    yp = np.asarray(yp, dtype=np.float64)
    yt = np.asarray(yt, dtype=np.float64)
    a = yp - yp.mean(axis=-1, keepdims=True)
    b = yt - yt.mean(axis=-1, keepdims=True)
    num = (a * b).sum(axis=-1)
    den = np.sqrt((a * a).sum(axis=-1)) * np.sqrt((b * b).sum(axis=-1))
    return num / (den + 1e-8)


def per_lead_cc_merged(yp: np.ndarray, yt: np.ndarray) -> np.ndarray:
    """口径 B：每导联把所有段拼接后算一次 Pearson CC。

    yp, yt : (N, 12, L)
    返回   : (12,) 每导联一个 CC
    """
    n, c, _ = yp.shape
    ccs = np.zeros(c)
    for i in range(c):
        a = yp[:, i].reshape(-1).astype(np.float64)
        b = yt[:, i].reshape(-1).astype(np.float64)
        a -= a.mean()
        b -= b.mean()
        denom = np.sqrt((a * a).sum()) * np.sqrt((b * b).sum())
        ccs[i] = float((a * b).sum() / (denom + 1e-8))
    return ccs


def _rmse_missing(yp: np.ndarray, yt: np.ndarray, miss: np.ndarray,
                  mode: CCMode) -> float:
    """缺失导联 RMSE（µV）。mode 与 CC 口径保持一致：
       segment → 每段算 RMSE 再平均；merged → 所有点一起算。"""
    yp_uv = np.asarray(yp, dtype=np.float64) * MV_TO_UV
    yt_uv = np.asarray(yt, dtype=np.float64) * MV_TO_UV
    if mode == "segment":
        per_seg = ((yp_uv[:, miss] - yt_uv[:, miss]) ** 2).mean(axis=-1)  # (N, n_miss)
        return float(np.sqrt(per_seg.mean()))
    return float(np.sqrt(((yp_uv[:, miss] - yt_uv[:, miss]) ** 2).mean()))


def score(yp: np.ndarray, yt: np.ndarray, task: str = "six2twelve",
          cc_mode: CCMode = "segment") -> dict:
    """完整赛题口径评分。

    yp, yt : (N, 12, L)，单位 **mV**（与训练保持一致）
    cc_mode: "segment"（逐段后平均，默认）| "merged"（每导联合并）

    返回 dict 里同时含两种口径的 r，便于对照追溯。
    """
    seg = per_segment_cc(yp, yt)                 # (N, 12)
    r_segment = float(seg.mean())
    per_lead_segment = seg.mean(axis=0)          # (12,)

    merged = per_lead_cc_merged(yp, yt)          # (12,)
    r_merged = float(merged.mean())

    r = r_segment if cc_mode == "segment" else r_merged
    per_lead = per_lead_segment if cc_mode == "segment" else merged

    miss = MISSING_SIX if task in ("six2twelve", "tzc2twelve") else MISSING_SINGLE
    rmse_uv = _rmse_missing(yp, yt, miss, cc_mode)
    bonus = 10.0 if rmse_uv <= 70.0 else 10.0 / (rmse_uv / 70.0)

    return {"r": r, "per_lead_cc": per_lead, "rmse_missing_uV": rmse_uv,
            "bonus": bonus, "task": task, "cc_mode": cc_mode,
            "r_segment": r_segment, "r_merged": r_merged,
            "per_lead_segment": per_lead_segment, "per_lead_merged": merged}


def report(res: dict, title: str = "") -> str:
    lines = []
    if title:
        lines.append(f"\n=== {title} ===")
    lines.append(f"  全导联平均 CC (r) = {res['r']:.4f}   [口径: "
                 f"{'逐段后平均' if res['cc_mode'] == 'segment' else '每导联合并'}]")
    lines.append(f"  对照另一口径: 逐段 {res['r_segment']:.4f} / "
                 f"合并 {res['r_merged']:.4f}  (差 {res['r_segment']-res['r_merged']:+.4f})")
    lines.append("  逐导联 CC: " + "  ".join(
        f"{n}={c:.3f}" for n, c in zip(LEAD_NAMES, res["per_lead_cc"])))
    lines.append(f"  缺失导联 RMSE = {res['rmse_missing_uV']:.1f} µV  "
                 f"→ 加分 {res['bonus']:.2f}/10")
    return "\n".join(lines)


# ----------------------------------------------------------------------
def _demo_with_trained_ckpt():
    """若有训练好的权重，直接评估看分数。"""
    import torch                                    # 延迟导入：见文件头说明
    from model import ECGCNN

    here = os.path.dirname(os.path.abspath(__file__))
    ckpt = os.path.join(here, "out", "cnn_six2twelve.pt")
    if not os.path.exists(ckpt):
        print(f"（还没训练，先运行 train.py 生成 {ckpt}）")
        return
    import dataset as ds_mod
    d = np.load(os.path.join(here, "data", "d6_d12.npz"))
    _, va = ds_mod.split_by_subject(d["sids"])
    X = torch.from_numpy(d["X6"][va].astype(np.float32)) / MV_TO_UV
    Y = d["Y"][va].astype(np.float32) / MV_TO_UV

    m = ECGCNN(in_leads=6)
    m.load_state_dict(torch.load(ckpt, weights_only=True))
    m.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m.to(dev)
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 16):
            preds.append(m(X[i:i + 16].to(dev)).float().cpu().numpy())
    yp = np.concatenate(preds)
    print(report(score(yp, Y, "six2twelve", cc_mode="segment"), "六导→12导 验证集"))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    _demo_with_trained_ckpt()