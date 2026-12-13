"""_gap_decomp.py — 分解「段间不一致」损失的来源（本轮核心诊断）

已有链条：
  · 训练 loss 的 CC 在【段内】算（dim=-1），且每段各减自己的均值
    → 训练目标里没有"段间连贯"这一项
  · 结果：逐段口径 0.32，合并口径 0.097（V3），落差 0.22

本实验要回答【落差从哪来】。把信号的方差拆成两部分：
  · 段内方差  = 每段自己算 std，再取中位数   → 反映"波形起伏"
  · 段间方差  = 每段先算均值，再对这些均值取 std → 反映"段与段的基线漂移"
  两者合成 ≈ ravel 后的总 std（合并口径的分母来源）

若「落差」与「段间/段内 比值」单调相关，则结论是：
  真值的段间变化越大 → 模型越难匹配（因为它不知道这一段该多大/该偏到哪）
  → 合并口径损失越大 → 又一次指向「信息缺失」，而非可校正偏差
"""
from __future__ import annotations

import os
import sys

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from loader import LEAD_NAMES, load_val_set, load_trained_model, predict  # noqa: E402
from my_cc import my_cc                                                    # noqa: E402


def main():
    X_val, Y_val, _ = load_val_set()
    model, device = load_trained_model()
    print(f"验证集 {X_val.shape}，推理中...")
    yp = predict(model, X_val, device)

    print()
    print("=" * 96)
    print("胸导 V1~V6：段内/段间方差分解 vs 合并口径损失")
    print("=" * 96)
    print(f"{'导联':5s} {'逐段CC':>8s} {'合并CC':>8s} {'落差':>8s} | "
          f"{'预测段内std':>11s} {'预测段间std':>11s} {'预测比值':>9s} | "
          f"{'真值段间/段内':>13s}")
    print("-" * 96)

    rows = []
    for j in range(6, 12):
        P = yp[:, j].astype(np.float64)      # (N, L)
        T = Y_val[:, j].astype(np.float64)

        # 逐段口径
        seg = np.array([my_cc(P[i], T[i]) for i in range(len(P))])
        seg_mean = seg.mean()
        # 合并口径
        merged = my_cc(P.ravel(), T.ravel())
        gap = seg_mean - merged

        # 方差分解（预测 & 真值）
        p_within = np.median(P.std(axis=1))        # 段内：每段 std 的中位数
        p_between = P.mean(axis=1).std()           # 段间：各段均值的 std
        t_within = np.median(T.std(axis=1))
        t_between = T.mean(axis=1).std()

        rows.append((LEAD_NAMES[j], gap, t_between / t_within))
        print(f"{LEAD_NAMES[j]:5s} {seg_mean:8.4f} {merged:8.4f} {gap:8.4f} | "
              f"{p_within:11.1f} {p_between:11.1f} {p_between/p_within:9.3f} | "
              f"{t_between/t_within:13.3f}")

    print()
    print("=" * 96)
    print("相关性检验：落差 与 真值段间/段内 比值 是否单调？")
    print("=" * 96)
    gaps = np.array([r[1] for r in rows])
    ratios = np.array([r[2] for r in rows])
    order = np.argsort(ratios)
    print("  按「真值段间/段内 比值」从大到小排列：")
    print(f"  {'导联':5s} {'真值段间/段内':>13s} {'落差':>10s}")
    for i in order[::-1]:
        print(f"  {rows[i][0]:5s} {ratios[i]:13.3f} {gaps[i]:10.4f}")
    c = np.corrcoef(ratios, gaps)[0, 1]
    print(f"\n  皮尔逊相关 = {c:+.4f}")
    if c > 0.7:
        print("  ✅ 强正相关：『真值段间变化越大 → 合并口径损失越大』")
        print("     → 落差来源是【模型无法预知该段的基线/幅值】，即信息缺失")
    elif c > 0.3:
        print("  ⚠️ 中等相关：段间变化是主因之一，但不是全部")
    else:
        print("  ❌ 弱相关：落差不主要由段间变化解释，需另找原因")

    print()
    print("  附：预测 vs 真值的『段间std』对比（模型有没有复现出段间漂移）")
    print(f"  {'导联':5s} {'预测段间std':>12s} {'真值段间std':>12s} {'能否复现':>10s}")
    for j in range(6, 12):
        P, T = yp[:, j].astype(np.float64), Y_val[:, j].astype(np.float64)
        pb, tb = P.mean(axis=1).std(), T.mean(axis=1).std()
        print(f"  {LEAD_NAMES[j]:5s} {pb:12.1f} {tb:12.1f} {pb/tb:10.3f}")


if __name__ == "__main__":
    main()