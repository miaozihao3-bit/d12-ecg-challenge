"""_diag_v1_root.py — 按逐段口径，找最弱环节并判断它的病因

前提：已决定按【逐段口径】评估/优化。
     逐段口径下各胸导（上轮实测）：

         V1    V2    V3    V4    V5    V6
        .154  .341  .322  .392  .316  .319

     V1 = 0.154 是唯一明显掉队的（其余 0.32~0.39）。

本实验要判定 V1 弱在哪一种病因上——这决定能不能修：
  病因A「配对错位」：该段输入与标签根本不是同一拍
      → 证据：该段的『输入I导 vs 真值I导』CC 也低（I 导是输入里有的，它都对不齐）
      → 可修：改 R 波检测 / 配对策略

  病因B「信息缺失」：配对没问题，但胸导本身推不出来
      → 证据：该段的『输入I导 vs 真值I导』CC 正常
      → 不可修（同第8节：肢体导无 Vz 分量）

判据落在「V1 CC<0 的段」与「V1 CC>=0 的段」在配对质量上的差异。
"""
from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from loader import load_val_set, load_trained_model, predict  # noqa: E402
from my_cc import my_cc                                        # noqa: E402

V1 = 6        # 导联索引：0=I,1=II,...,6=V1
IN_I = 0      # 输入第 0 路 = I 导


def main():
    X_val, Y_val, sids = load_val_set()
    model, device = load_trained_model()
    print(f"验证集 {X_val.shape}，推理中...")
    yp = predict(model, X_val, device)

    N = len(X_val)
    v1_cc = np.array([my_cc(yp[i, V1], Y_val[i, V1]) for i in range(N)])
    # 配对质量探针：输入 I 导 vs 真值 I 导（I 在输入里，若它都对不齐 ⇒ 配对问题）
    pair_cc = np.array([my_cc(X_val[i, IN_I], Y_val[i, IN_I]) for i in range(N)])

    neg = v1_cc < 0
    print()
    print("=" * 74)
    print("V1 分层：CC<0 组 vs CC>=0 组，比较『配对质量』")
    print("=" * 74)
    print(f"  V1 CC<0  段数 = {neg.sum():4d}")
    print(f"  V1 CC>=0 段数 = {(~neg).sum():4d}")
    print()
    print(f"{'组':14s} {'V1 CC 均值':>12s} {'配对(I-I)CC 中位数':>20s} "
          f"{'配对(I-I)CC 均值':>18s}")
    print("-" * 74)
    print(f"{'V1 CC<0':14s} {v1_cc[neg].mean():12.4f} "
          f"{np.median(pair_cc[neg]):20.4f} {pair_cc[neg].mean():18.4f}")
    print(f"{'V1 CC>=0':14s} {v1_cc[~neg].mean():12.4f} "
          f"{np.median(pair_cc[~neg]):20.4f} {pair_cc[~neg].mean():18.4f}")

    diff = pair_cc[~neg].mean() - pair_cc[neg].mean()
    print()
    print(f"  配对质量差（CC>=0组 − CC<0组）= {diff:+.4f}")
    if diff > 0.10:
        print("  → ❗CC<0 组的配对质量明显更差 ⇒ 病因偏向【A 配对错位】（可修）")
    elif diff < 0.05:
        print("  → ❗两组配对质量接近 ⇒ 病因偏向【B 信息缺失】（不可修）")
    else:
        print("  → ⚠️ 中等差异，两种病因都有贡献")

    # ---- 附加：负段是否集中在少数被试（若集中 ⇒ 个体级配对/信号问题）----
    print()
    print("=" * 74)
    print("附加：V1 CC<0 的段是否集中在少数被试？")
    print("=" * 74)
    cnt = Counter(sids[neg].tolist())
    tot = Counter(sids.tolist())
    # 只看验证集里的被试，按"负段占比"排序
    rows = sorted(((sid, cnt.get(sid, 0), tot[sid]) for sid in set(sids.tolist())),
                  key=lambda r: -(r[1] / max(r[2], 1)))
    n_sub = len(rows)
    print(f"  验证集被试数 = {n_sub}，负段总数 = {neg.sum()}")
    print(f"  负段最多的前 8 个被试：")
    for sid, n_neg, n_tot in rows[:8]:
        print(f"    {sid}  {n_neg:3d}/{n_tot:3d}  占比 {n_neg/max(n_tot,1)*100:5.1f}%")
    top8 = sum(r[1] for r in rows[:8])
    print(f"  前 8 个被试贡献负段 {top8}/{neg.sum()} = "
          f"{top8/max(neg.sum(),1)*100:.1f}%")
    if top8 / max(neg.sum(), 1) > 0.5:
        print("  → ❗负段高度集中 ⇒ 大概率是个体级问题（配对/信号质量）")
    else:
        print("  → 负段较分散 ⇒ 更像普遍性的信息缺失")
    # 提示：sids 是每段的被试编号数组，pair_cc 是每段的配对质量
    # 想清楚这三行怎么写：
    focus = ["HNU11079", "HNU11001", "HNU11078", "HNU11085"]   # 负段最多的4人
    m_focus = np.isin(sids, focus)          # 布尔数组：哪些段属于这4人
    print("4人配对质量 :", pair_cc[m_focus].mean())
    print("其余人配对质量:", pair_cc[~m_focus].mean())


if __name__ == "__main__":
    main()