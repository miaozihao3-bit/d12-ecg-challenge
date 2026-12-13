"""_verify_calib_math.py — 验证一个关键数学事实（这决定"段间不一致"值不值得做）

【要验证的命题】
  「仿射校准（把预测做 a·p+b 变换）能不能提升 CC？」

  直觉上会以为能——你 calibrate.py 里 RMSE 从 837 降到 151 很漂亮。
  但对【CC】要分两种情况，结果完全不同：

  情况A 逐段看：CC(a·p+b, t) = CC(p, t)   ← 因为 CC 是【尺度+基线不变】的
        a>0 时完全不变；a<0 时变号（相当于认为波形反了）

  情况B 合并看：把所有段的点拼成一条长序列再算 CC
        每段做【不同】的 aᵢ, bᵢ → 拼接后的序列变了 → 合并 CC 会变！

  → 所以关键结论可能是：
     · 逐段校准【不改变】逐段 CC（白做）
     · 但【会改变】合并 CC（如果官方用合并口径，就有价值）

  本脚本用真实数据把三件事都算出来：
     ① 原始合并 CC
     ② 逐段校准后的合并 CC   ← 需要真值拟合 a,b，提交时不可用（只能当上限）
     ③ 全局固定校准后的合并 CC ← 全局一组 a,b，提交时可用
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # 修 OMP Error #15（见你 calibrate.py 第3行）
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import LEAD_NAMES, load_val_set, load_trained_model, predict  # noqa: E402
from my_cc import my_cc                                                    # noqa: E402


def fit_affine(p, t, axis):
    """最优仿射拟合 p→t：a,b 使 a·p+b 最接近 t。axis 指定在哪一维上拟合。"""
    pc = p - p.mean(axis, keepdims=True)
    tc = t - t.mean(axis, keepdims=True)
    a = (pc * tc).sum(axis) / ((pc ** 2).sum(axis) + 1e-9)
    b = t.mean(axis) - a * p.mean(axis)
    return a, b


def main():
    sys.stdout.reconfigure(encoding="utf-8")

    X_val, Y_val, _ = load_val_set()
    model, device = load_trained_model()
    print(f"验证集 {X_val.shape}，推理中...")
    yp = predict(model, X_val, device)     # µV
    yt = Y_val.astype(np.float64)

    print()
    print("=" * 78)
    print("命题验证：仿射校准对「逐段口径」和「合并口径」的影响")
    print("=" * 78)
    print(f"{'导联':6s} {'①原始合并':>10s} {'②逐段校准后合并':>16s} "
          f"{'③固定校准后合并':>16s}")
    print("-" * 78)

    rows = []
    for j in range(6, 12):          # 缺失导联 V1~V6
        p = yp[:, j].astype(np.float64)      # (N, L)
        t = yt[:, j]

        # ① 原始合并 CC
        cc_raw = my_cc(p.ravel(), t.ravel())

        # ② 逐段校准（每段各自拟合 a,b）→ 再合并算 CC
        a_i, b_i = fit_affine(p, t, axis=1)          # 每段一个
        p_seg = a_i[:, None] * p + b_i[:, None]
        cc_seg = my_cc(p_seg.ravel(), t.ravel())

        # ③ 全局固定校准（全体一组 a,b）→ 再合并算 CC
        a_g, b_g = fit_affine(p, t, axis=None)
        p_fix = a_g * p + b_g
        cc_fix = my_cc(p_fix.ravel(), t.ravel())

        rows.append((LEAD_NAMES[j], cc_raw, cc_seg, cc_fix))
        print(f"{LEAD_NAMES[j]:6s} {cc_raw:10.4f} {cc_seg:16.4f} {cc_fix:16.4f}")

    print("-" * 78)
    arr = np.array([[r[1], r[2], r[3]] for r in rows])
    print(f"{'平均':6s} {arr[:,0].mean():10.4f} {arr[:,1].mean():16.4f} "
          f"{arr[:,2].mean():16.4f}")

    # ---- 顺带验证：逐段口径下校准是否"什么都不改变" ----
    print()
    print("=" * 78)
    print("附加验证：逐段口径下，校准会不会改变 CC？（理论上 a>0 时应完全不变）")
    print("=" * 78)
    j = 6
    p, t = yp[:, j].astype(np.float64), yt[:, j]
    # 每段原始 CC
    pc = p - p.mean(1, keepdims=True)
    tc = t - t.mean(1, keepdims=True)
    den = np.sqrt((pc ** 2).sum(1)) * np.sqrt((tc ** 2).sum(1))
    cc_seg_orig = (pc * tc).sum(1) / (den + 1e-9)
    # 每段校准后 CC（用各自 a,b）
    a_i, b_i = fit_affine(p, t, axis=1)
    p2 = a_i[:, None] * p + b_i[:, None]
    pc2 = p2 - p2.mean(1, keepdims=True)
    tc2 = t - t.mean(1, keepdims=True)
    den2 = np.sqrt((pc2 ** 2).sum(1)) * np.sqrt((tc2 ** 2).sum(1))
    cc_seg_cal = (pc2 * tc2).sum(1) / (den2 + 1e-9)

    print(f"  V1 逐段 CC 原始      平均 = {cc_seg_orig.mean():+.6f}")
    print(f"  V1 逐段 CC 校准后    平均 = {cc_seg_cal.mean():+.6f}")
    print(f"  差值 = {cc_seg_cal.mean() - cc_seg_orig.mean():+.2e}")
    print(f"  a 的符号统计：负 {np.sum(a_i < 0)} 段 / 共 {len(a_i)} 段 "
          f"（负斜率=该段波形被学反了）")
    print()
    print("  说明：逐段 CC 在 a>0 的段上严格不变（CC 尺度不变）；")
    print("        a<0 的段会被『翻正』，其 CC 由负变正 → 整体平均上升。")
    print("        所以逐段校准对逐段口径的提升，主要来自『纠正极性翻转』。")

    print()
    print("=" * 78)
    print("结论（决定策略）")
    print("=" * 78)
    print(f"  · 逐段校准：合并 CC 由 {arr[:,0].mean():.4f} → {arr[:,1].mean():.4f}"
          f"（提升 {arr[:,1].mean()-arr[:,0].mean():+.4f}）")
    print(f"  · 固定校准：合并 CC 由 {arr[:,0].mean():.4f} → {arr[:,2].mean():.4f}"
          f"（提升 {arr[:,2].mean()-arr[:,0].mean():+.4f}）")
    print()
    print("  ⚠️ 逐段校准需要【真值】来拟合 a,b —— 提交时没有真值，不可用！")
    print("     它只能作为『段间不一致的上限估计』。")
    print("     真正可提交的是固定校准，上面的数字说明它能拿回多少。")


if __name__ == "__main__":
    main()