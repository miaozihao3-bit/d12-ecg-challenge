"""_gap_corr.py — 关键实验：输入幅值能不能预测真值幅值？

背景（已由你的诊断链确立）：
  模型输出幅值被压成常数（预测std≈260，与真值无关）→ 幅值塌缩
  → 逐导联/逐段尺度都不匹配 → 合并口径剧烈跳变 → 段间不一致吃分
  而「固定缩放」已被证伪（只 +0.0021），必须做「按段」的缩放。
  但按段缩放需要知道"这段该多大"——提交时没有真值。

本实验要回答：
  能否用【输入】（提交时有）预测【该段的真值幅值】？
  如果能 → 可以在推理端做「输入条件化的幅值校正」，无需真值 → 可提交！

三个相关系数（都按段算）：
  ① corr(输入幅值, 真值幅值)  ← 高 = 这条路可行
  ② corr(输入幅值, 预测幅值)  ← 低 = 模型没利用输入的幅值信息（浪费了）
  ③ corr(预测幅值, 真值幅值)  ← 低 = 证实幅值塌缩
"""
from __future__ import annotations

import os
import sys

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from loader import LEAD_NAMES, load_val_set, load_trained_model, predict  # noqa: E402


def corr(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    X_val, Y_val, _ = load_val_set()
    model, device = load_trained_model()
    print(f"验证集 {X_val.shape}，推理中...")
    yp = predict(model, X_val, device)     # µV

    # 每个段的「输入幅值」= 该段 6 个输入导联 std 的平均（一个标量/段）
    in_std = X_val.astype(np.float64).std(axis=2).mean(axis=1)      # (N,)
    print(f"\n输入幅值(段级) 范围 [{in_std.min():7.1f}, {in_std.max():7.1f}] µV, "
          f"std={in_std.std():6.1f}   ← 有波动（你已观察到）")

    print()
    print("=" * 82)
    print("逐导联：三个相关系数（都在【段级】上算，N=582）")
    print("=" * 82)
    print(f"{'导联':5s} {'①输入↔真值':>12s} {'②输入↔预测':>12s} {'③预测↔真值':>12s}"
          f" {'真值std':>9s} {'预测std':>9s}")
    print("-" * 82)

    rows = {}
    for j in range(6, 12):          # 胸导 V1~V6（失分重灾区）
        t_std = Y_val[:, j].astype(np.float64).std(axis=1)   # 每段真值幅值
        p_std = yp[:, j].astype(np.float64).std(axis=1)      # 每段预测幅值
        c1, c2, c3 = corr(in_std, t_std), corr(in_std, p_std), corr(p_std, t_std)
        rows[LEAD_NAMES[j]] = (c1, c2, c3)
        print(f"{LEAD_NAMES[j]:5s} {c1:12.3f} {c2:12.3f} {c3:12.3f} "
              f" {np.median(t_std):9.1f} {np.median(p_std):9.1f}")

    # 也看肢体导做对照（输入里就有，模型应该直接抄）
    print("-" * 82)
    print("对照·肢体导（输入里已有，模型的'抄写能力'）")
    for j in (0, 1):
        t_std = Y_val[:, j].astype(np.float64).std(axis=1)
        p_std = yp[:, j].astype(np.float64).std(axis=1)
        print(f"{LEAD_NAMES[j]:5s} {corr(in_std, t_std):12.3f} "
              f"{corr(in_std, p_std):12.3f} {corr(p_std, t_std):12.3f} "
              f" {np.median(t_std):9.1f} {np.median(p_std):9.1f}")

    print()
    print("=" * 82)
    print("判读")
    print("=" * 82)
    c1s = [v[0] for k, v in rows.items()]
    c2s = [v[1] for k, v in rows.items()]
    c3s = [v[2] for k, v in rows.items()]
    print(f"  ① 输入↔真值 平均 = {np.nanmean(c1s):+.3f}  "
          f"← {'可行：输入能预测真值幅值' if np.nanmean(c1s) > 0.3 else '偏弱：输入与真值幅值关系不强'}")
    print(f"  ② 输入↔预测 平均 = {np.nanmean(c2s):+.3f}  "
          f"← {'模型已利用输入幅值' if np.nanmean(c2s) > 0.3 else '模型【没有】利用输入的幅值信息'}")
    print(f"  ③ 预测↔真值 平均 = {np.nanmean(c3s):+.3f}  "
          f"← {'幅值塌缩' if np.nanmean(c3s) < 0.3 else '幅值正常'}")


if __name__ == "__main__":
    main()