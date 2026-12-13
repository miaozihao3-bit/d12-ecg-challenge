"""_demo_axis.py — 教学演示：shape 和 axis 到底在说什么

【这是脚手架，不是你的作业】跑它、改它、看输出，看懂了你就能自己写 CC 了。

你的 numpy 笔记里记了 axis=0/1（在 concatenate 的例子里），
但没记「mean/sum 里的 axis 是什么」。这个空缺就是你卡住的原因 ——
"各自减掉均值，各自是谁？" 答案全在 axis 上。
"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

print("#" * 66)
print("# 第1关：把 shape 想成「三层抽屉」")
print("#" * 66)
X_val = np.zeros((727, 12, 5000))     # 和你的验证集形状一模一样
print(f"X_val.shape = {X_val.shape}")
print()
print("把它想成一个三层柜子：")
print("  第1层（最外）：727 个格子      —— 727 段心跳")
print("  第2层        ：每格里 12 个小盒 —— 12 个导联")
print("  第3层（最内）：每小盒 5000 个数 —— 5000 个采样点")
print()
print(f"取 X_val[0]        → 形状 {X_val[0].shape}      第0段的全部（12导×5000点）")
print(f"取 X_val[0, 1]     → 形状 {X_val[0, 1].shape}        第0段的 II 导联（5000个数）")
print(f"取 X_val[0, 1, 7]  → 是个单个数         第7个采样点的电压值")

print()
print("#" * 66)
print("# 第2关：axis = 「要塌陷掉的那一维」  ← 最重要的一关")
print("#" * 66)
A = np.array([[1.0, 2.0, 3.0],
              [4.0, 5.0, 6.0]])
print("小数组 A =")
print(A)
print(f"A.shape = {A.shape}   （2行3列）")
print()
r0 = A.mean(axis=0)
print(f"A.mean(axis=0) = {r0}   形状 {r0.shape}")
print("   什么意思：把 axis=0（那 2 行）压扁 → 每「列」只剩 1 个平均值")
print("   列0: (1+4)/2=2.5   列1: (2+5)/2=3.5   列2: (3+6)/2=4.5")
print()
r1 = A.mean(axis=1)
print(f"A.mean(axis=1) = {r1}   形状 {r1.shape}")
print("   什么意思：把 axis=1（那 3 列）压扁 → 每「行」只剩 1 个平均值")
print("   行0: (1+2+3)/3=2   行1: (4+5+6)/3=5")
print()
print("★ 记住这句话：axis 指定的是【被消掉】的维度，不是【被保留】的维度。")
print("   很多人在这里搞反，结果算出来的东西维度对但含义全错。")

print()
print("#" * 66)
print("# 第3关：ECG 场景 —— 「各自的均值」是谁的均值")
print("#" * 66)
seg = np.random.randn(12, 5000)       # 假装是一段的 12 个导联
print(f"一段信号 seg.shape = {seg.shape}   （12导 × 5000点）")
print()
m = seg.mean(axis=-1)
print(f"seg.mean(axis=-1) 形状 = {m.shape}   （12个数）")
print("   axis=-1 的意思是「最后一个维度」，也就是 5000 那一维")
print("   所以它把 5000 个采样点压成 1 个数 → 每个导联得到自己的均值")
print()
lead_ii = seg[1]                       # 第1个导联（II），一维长度5000
print(f"seg[1].shape = {lead_ii.shape}   （一维，5000个数）")
print(f"seg[1].mean() = {lead_ii.mean():.4f}   ← 这就是 II 导联「自己的均值」")
print()
print("★★ 回答你的问题「各自是谁、均值是谁」：")
print("   「各自」= 你比较的两条信号。比如 a=预测的II导联, b=真实的II导联")
print("   「a 的均值」= a 这 5000 个数的平均值（就是 a.mean()）")
print("   「b 的均值」= b 这 5000 个数的平均值（就是 b.mean()）")
print("   两个均值【不一样】，各减各的。这就是公式里的 x̄ 和 ȳ。")

print()
print("#" * 66)
print("# 第4关：手算一遍 CC（看懂这个 = 知道代码怎么写）")
print("#" * 66)
a = np.array([1.0, 2.0, 3.0])
b = np.array([2.0, 4.0, 6.0])          # b 正好是 a 的 2 倍
print(f"a = {a}")
print(f"b = {b}     （b 正好是 a 的 2 倍，所以应该完全正相关 = 1.0）")
print()
a_bar = a.mean()
b_bar = b.mean()
print(f"第1步  各自减均值：a的均值 ā = {a_bar}，b的均值 b̄ = {b_bar}")
da = a - a_bar
db = b - b_bar
print(f"       a - ā = {da}")
print(f"       b - b̄ = {db}")
print()
num = (da * db).sum()
print(f"第2步  分子：把两组数【对应位置相乘】再全部相加")
print(f"       ({da[0]})×({db[0]}) + ({da[1]})×({db[1]}) + ({da[2]})×({db[2]})")
print(f"       = {da[0]*db[0]} + {da[1]*db[1]} + {da[2]*db[2]}")
print(f"       = {num}")
print()
n1 = (da ** 2).sum()
n2 = (db ** 2).sum()
den = np.sqrt(n1) * np.sqrt(n2)
print(f"第3步  分母：a 那边「平方后求和再开方」× b 那边「平方后求和再开方」")
print(f"       a那边: ({da[0]})²+({da[1]})²+({da[2]})² = {n1} → 开方 = {np.sqrt(n1):.6f}")
print(f"       b那边: ({db[0]})²+({db[1]})²+({db[2]})² = {n2} → 开方 = {np.sqrt(n2):.6f}")
print(f"       相乘 = {den:.6f}")
print()
cc = num / den
print(f"第4步  CC = 分子/分母 = {num}/{den:.6f} = {cc:.6f}")
print(f"       验证：np.corrcoef(a,b)[0,1] = {np.corrcoef(a, b)[0, 1]:.6f}  ✅ 对上了")
print()
print("再试一个反向的例子（b 和 a 反着走，应该 = -1）：")
a2 = np.array([1.0, 2.0, 3.0])
b2 = np.array([3.0, 2.0, 1.0])
print(f"  a2 = {a2}, b2 = {b2}")
da2, db2 = a2 - a2.mean(), b2 - b2.mean()
cc2 = (da2 * db2).sum() / (np.sqrt((da2 ** 2).sum()) * np.sqrt((db2 ** 2).sum()))
print(f"  CC = {cc2:.6f}   （np.corrcoef 给出 {np.corrcoef(a2, b2)[0, 1]:.6f}）")

print()
print("#" * 66)
print("# 对照表：数学公式 ↔ numpy 写法")
print("#" * 66)
print("""
  数学符号            numpy 写法                 说明
  ---------------------------------------------------------------
  aᵢ  (第i个元素)     a                         整个数组就是所有 aᵢ
  ā   (a的均值)       a.mean()                  一个数
  aᵢ - ā              a - a.mean()              整个数组各元素都减同一个数
  Σ (求和)            .sum()                    在数组后面接 .sum()
  (·)²  平方          **2                       注意是 ** 不是 ^
  √  开方             np.sqrt(...)              开方要调 numpy 的函数
  相乘                *                         两个数组【逐元素】相乘
""")
print("现在你有了全部零件。去写 my_cc.py，就 4 行核心代码。")