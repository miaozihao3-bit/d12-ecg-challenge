"""_rmse_ceiling.py — 战略核查：RMSE 加分项（10分）理论上能不能拿到？

背景：我之前说「RMSE 加分项是最有性价比的提分点，潜在 9 分」。这个说法需要验证。
      如果它错了，整个 14 天的规划都要改。

核查方法（纯数学，用实测 CC 反推 RMSE 的理论下限）：

  对每一段、每一导联，预测 p 与真值 t 的关系可以写成：
      p = a·t  的信号部分  +  与 t 无关的误差部分
  Pearson CC 的定义告诉我们：
      MSE 的最小可能值（对所有 a、b 做仿射对齐后取最优）= σ_t² · (1 - CC²)
  即：
      RMSE_min = σ_t · sqrt(1 - CC²)

  也就是说：**即使做最完美的线性校准，RMSE 也被 CC 锁死。**
  想拿到 10 分加分需要 RMSE ≤ 70 µV，那么这个条件等价于：
      CC ≥ sqrt(1 - (70/σ_t)²)

本脚本用实测数据验证这个关系，算出「要拿满分需要多高的 CC」。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import LEAD_NAMES, load_val_set, load_trained_model, predict  # noqa: E402

MISSING = np.arange(6, 12)      # 六导任务缺失的是 V1~V6


def cc_vec(p: np.ndarray, t: np.ndarray) -> float:
    """逐段拉平后算一个 CC（只用于本脚本的战略估算）"""
    p = p.ravel().astype(np.float64)
    t = t.ravel().astype(np.float64)
    p = p - p.mean()
    t = t - t.mean()
    return float((p * t).sum() / (np.sqrt((p * p).sum()) * np.sqrt((t * t).sum()) + 1e-9))


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    X_val, Y_val, _ = load_val_set()
    model, device = load_trained_model()
    print("推理中...")
    yp = predict(model, X_val, device)

    # ---- 当前状态（赛题口径：跨所有段合并）----
    p_m = yp[:, MISSING]
    t_m = Y_val[:, MISSING]
    rmse_now = float(np.sqrt(((p_m - t_m) ** 2).mean()))
    sigma_t = float(t_m.std())            # 同一口径下的真值标准差
    cc_merged = cc_vec(p_m, t_m)

    print(f"\n{'='*66}")
    print("现状（缺失导联 V1~V6，赛题口径：所有点合并算）")
    print("=" * 66)
    print(f"  当前 RMSE          = {rmse_now:8.1f} µV")
    print(f"  真值标准差 σ_t     = {sigma_t:8.1f} µV")
    print(f"  当前 CC（合并口径） = {cc_merged:8.4f}")
    print(f"  RMSE / σ_t         = {rmse_now/sigma_t:8.3f}")

    # ---- 理论下限 ----
    rmse_floor = sigma_t * np.sqrt(max(1 - cc_merged ** 2, 0))
    print(f"\n{'='*66}")
    print("线性校准的理论下限（做最优的 a·p+b 对齐后，RMSE 最小能到多少）")
    print("=" * 66)
    print(f"  公式: RMSE_min = σ_t · sqrt(1 - CC²)")
    print(f"  RMSE_min = {sigma_t:.1f} · sqrt(1 - {cc_merged:.4f}²) "
          f"= {rmse_floor:8.1f} µV")
    print(f"  相比当前 {rmse_now:.1f} µV，最多再降 "
          f"{(1 - rmse_floor/rmse_now)*100:.1f}%")

    # ---- 实测验证：真的做一次最优仿射校准，看能否达到理论下限 ----
    print(f"\n{'='*66}")
    print("实测验证：真做一次最优仿射校准（每段每导联各自拟合 a,b）")
    print("=" * 66)
    B, C, L = yp.shape
    pm = p_m.reshape(B, len(MISSING), L).astype(np.float64)
    tm = t_m.reshape(B, len(MISSING), L).astype(np.float64)
    a = (pm * tm).sum(-1) / ((pm * pm).sum(-1) + 1e-9)         # 最优斜率
    b = tm.mean(-1) - a * pm.mean(-1)                          # 最优截距
    cal = a[..., None] * pm + b[..., None]                     # 校准后的预测
    rmse_cal = float(np.sqrt(((cal - tm) ** 2).mean()))
    ratio_now = float((yp[:, MISSING].std() / t_m.std()))
    print(f"  校准前 RMSE = {rmse_now:8.1f} µV   (预测/真值 std 比 = {ratio_now:.3f})")
    print(f"  校准后 RMSE = {rmse_cal:8.1f} µV   (降低了 {(1-rmse_cal/rmse_now)*100:.1f}%)")
    print(f"  理论下限    = {rmse_floor:8.1f} µV   (实测已{'达到' if abs(rmse_cal-rmse_floor)/rmse_floor < 0.05 else '偏离'}下限)")
    print(f"  平均最优缩放 a = {a.mean():.3f}  平均偏移 b = {b.mean():.1f} µV")

    # ---- 决定性结论：拿满分需要多高的 CC ----
    print(f"\n{'='*66}")
    print("★ 决定性结论：要拿到 RMSE 加分满分（≤70 µV），CC 需要多高？")
    print("=" * 66)
    need_cc = np.sqrt(max(1 - (70.0 / sigma_t) ** 2, 0))
    print(f"  条件: σ_t·sqrt(1-CC²) ≤ 70")
    print(f"  代入 σ_t = {sigma_t:.1f} µV:")
    print(f"      sqrt(1-CC²) ≤ 70/{sigma_t:.1f} = {70/sigma_t:.4f}")
    print(f"      CC² ≥ {1 - (70/sigma_t)**2:.4f}")
    print(f"  →   需要 CC ≥ {need_cc:.4f}")
    print(f"\n  当前 CC = {cc_merged:.4f}（实际最好的口径下约 0.4）")
    print(f"  →  差距：{need_cc - cc_merged:.4f}")
    print(f"\n  按加分公式，当前能拿的分 = 10/({rmse_now:.0f}/70) = {10/(rmse_now/70):.2f} / 10")
    print(f"  即使做到线性校准的理论极限 = 10/({rmse_floor:.0f}/70) = {10/(rmse_floor/70):.2f} / 10")


if __name__ == "__main__":
    main()