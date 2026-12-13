"""_verify_affine.py — 核验 submission/evaluate.py 的 affine_rmse_missing 公式是否正确

疑点：该函数第 35 行
    a = (yp_m * yt_m).sum(-1) / ((yp_m * yp_m).sum(-1) + 1e-8)
最优仿射拟合（使 a·p+b 最接近 t 的解析解）需要【先各自去均值】：
    a* = Σ(p-p̄)(t-t̄) / Σ(p-p̄)²
缺了去均值，当 p、t 均值不为 0 时会算偏。

验证法：构造「p 与 t 完全线性」(t = 2p + 3) 的数据。
        此时最优仿射对齐后残差必为 0，affine RMSE 应为 0。
        若公式错误，会算出一个明显 > 0 的值。
"""
from __future__ import annotations

import ast
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.abspath(os.path.join(HERE, "..", "submission", "evaluate.py"))


def load_func(name):
    """从 evaluate.py 源码提取指定函数（纯 numpy，避开 torch 的 OMP 冲突）"""
    tree = ast.parse(open(EVAL, encoding="utf-8").read())
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            ns = {"np": np}
            exec(compile(ast.Module(body=[n], type_ignores=[]), EVAL, "exec"), ns)
            return ns[name]
    raise AttributeError(f"{name} not found in {EVAL}")


affine_rmse_missing = load_func("affine_rmse_missing")


def correct_affine(yp, yt, miss):
    """正确实现：先各自去均值再拟合斜率"""
    pm, tm = yp[:, miss], yt[:, miss]
    pmc = pm - pm.mean(-1, keepdims=True)
    tmc = tm - tm.mean(-1, keepdims=True)
    a = (pmc * tmc).sum(-1) / ((pmc ** 2).sum(-1) + 1e-12)
    b = tm.mean(-1) - a * pm.mean(-1)
    res = tm - (a[..., None] * pm + b[..., None])
    return a, b, float(np.sqrt((res ** 2).mean()))


def main():
    np.random.seed(0)
    B, C, L = 8, 12, 2000
    # 真值 t：均值 300 µV（非零均值是暴露问题的关键）
    t_uv = np.random.randn(B, C, L) * 100 + 300
    # 预测 p：与 t 完全线性，p = (t-3)/2  →  t = 2p + 3，最优仿射可完美还原
    p_uv = (t_uv - 3.0) / 2.0

    # evaluate.py 期望 mV 尺度输入
    p_mv, t_mv = p_uv / 1000.0, t_uv / 1000.0
    miss = np.arange(6, 12)   # 六导任务的缺失导联

    raw, aff, ratio = affine_rmse_missing(p_mv, t_mv, "six2twelve")
    a_c, b_c, aff_c = correct_affine(p_mv, t_mv, miss)

    # 复算 evaluate.py 用的斜率，便于对照
    pm, tm = p_mv[:, miss], t_mv[:, miss]
    a_wrong = (pm * tm).sum(-1) / ((pm * pm).sum(-1) + 1e-8)
    b_wrong = tm.mean(-1) - a_wrong * pm.mean(-1)

    print("=" * 68)
    print("测试数据：t = 2p + 3（完全线性）→ 最优仿射对齐后残差应为 0")
    print("=" * 68)
    print(f"  t 均值 = {t_uv.mean():.1f} µV（非零，这是暴露问题的关键）")
    print(f"  p 均值 = {p_uv.mean():.1f} µV")
    print()
    print(f"{'':22s} {'斜率 a':>12s} {'截距 b':>14s} {'affine RMSE(µV)':>18s}")
    print("-" * 68)
    print(f"{'理论正确值':22s} {2.0:12.4f} {3.0:14.4f} {0.0:18.6f}")
    print(f"{'evaluate.py 现状':22s} {a_wrong.mean():12.4f} {b_wrong.mean():14.4f} "
          f"{aff:18.4f}")
    print(f"{'正确实现(去均值)':22s} {a_c.mean():12.4f} {b_c.mean():14.4f} "
          f"{aff_c * 1000:18.6f}")
    print()
    print(f"  evaluate.py 的 affine/raw 比 = {ratio:.4f}")
    print(f"  （ratio 本应≈0，因为可被仿射完美还原）")

    print()
    print("=" * 68)
    print("判定")
    print("=" * 68)
    if aff > 1e-3 * raw + 1e-6 and aff_c * 1000 < 1e-3:
        print("  ❌ 确诊：evaluate.py 的仿射拟合公式缺「去均值」，结果偏大")
        print(f"     正确实现残差 {aff_c*1000:.6f} µV（≈0，符合理论）")
        print(f"     现状实现残差 {aff:.4f} µV（明显 > 0，公式错误）")
        print(f"     斜率：正确 {a_c.mean():.4f} = 2.0 ✅ ／ 现状 {a_wrong.mean():.4f} ≠ 2.0 ❌")
    else:
        print("  ✅ 公式正常")
    print()
    print("  影响：报告里引用的「仿射对齐后 RMSE」会被高估，")
    print("        即『可校正的幅度/基线误差』占比被低估。")


if __name__ == "__main__":
    main()