"""_verify_doc.py — 核验文档里关键数字引用的口径是否一致

起因：文档第4.2节想把「六导 vs 手表的 RMSE 加分对比」讲清楚，
      但初稿混用了统计范围（六导用全体12导的 std=595，手表用缺失导联的 RMSE=93.7），
      分子分母范围不一致 → 比值不严谨。
本脚本统一到「缺失导联 V1~V6」这一范围（因为 RMSE 只算缺失导联）重算。
"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

SUB = r"D:/obsidian/obsidian/竞赛/submission"
d6 = np.load(SUB + "/data/d6_d12.npz", allow_pickle=True)
wa = np.load(SUB + "/data/watch_d12.npz", allow_pickle=True)

# 缺失导联 = V1~V6 = 索引 6~11
s6 = d6["Y"][:, 6:].std()
sw = wa["Y"][:, 6:].std()

print("=" * 66)
print("标签尺度（缺失导联 V1~V6 的 std，单位 µV）—— 统一口径")
print("=" * 66)
print(f"  六导 d6_d12    σ_t = {s6:7.1f} µV")
print(f"  手表 watch_d12 σ_t = {sw:7.1f} µV")
print(f"  比值 = {s6/sw:.2f}      （1/0.1575 = {1/0.1575:.2f}）")
print(f"  → 比值吻合 1/0.1575，再次确认双重缩放 bug")

print()
print("=" * 66)
print("RMSE 加分项对比（都只用缺失导联，相对误差可比）")
print("=" * 66)
rmse6, rmsew = 746.2, 93.68
for name, st, rm in (("六导", s6, rmse6), ("手表", sw, rmsew)):
    print(f"  {name}  σ_t={st:7.1f}  RMSE={rm:7.2f}  "
          f"相对误差={rm/st:.3f}  加分={10/(rm/70):5.2f}/10")
print()
print("  结论：")
print(f"    相对误差  六导 {rmse6/s6:.3f}  vs  手表 {rmsew/sw:.3f}  → 水平相当")
print(f"    绝对 RMSE 六导 {rmse6:.0f}  vs  手表 {rmsew:.0f}     → 差 {rmse6/rmsew:.1f} 倍")
print(f"    而加分阈值 70µV 是【绝对】的 → 尺度小的数据集天然占便宜")
print()
print("  即：手表那 7.47/10 分主要来自「标签尺度被 bug 缩小」，不是模型更好。")
print(f"  换算到正确尺度：RMSE ≈ {rmsew/0.1575:.1f} µV → 加分 ≈ "
      f"{10/((rmsew/0.1575)/70):.2f}/10")