"""
step2_读取体脂秤CSV.py
=====================
目标：把"体脂秤 6导联 CSV"读进来，提取有效的 6 个导联（通道 1,2,9,10,11,12），
      处理占位值、单位转换(mV->uV)，输出 numpy 数组并画出 6 导联波形。

数据文件实际结构（已实测）：
  - 前 8 行：元信息（被试ID/采样率500/单位mV 等）
  - 第 9 行：表头 Index,1,2,...,12
  - 之后：   数据行，12 个通道列
有效通道：1, 2, 9, 10, 11, 12（其余列全为占位值 399.856934）

运行：
    python scripts/step2_读取体脂秤CSV.py
输出：results/step2_体脂秤6导联波形.png
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ---- 中文字体（和 step1 一样，解决方块）----
_zh = [f.name for f in fm.fontManager.ttflist
       if any(k in f.name for k in ("Hei", "Yahei", "Song", "Kai", "SimSun"))]
if _zh:
    plt.rcParams["font.sans-serif"] = _zh
    plt.rcParams["axes.unicode_minus"] = False

# ---------------- 1. 文件路径 ----------------
BASE = os.path.join(os.path.dirname(__file__), "..", "..", "数据集", "数据样例")
csv_path = os.path.join(BASE, "体脂秤_6导联_实例.csv")

# ---------------- 2. 读取函数 ----------------
def read_bodyscale_csv(path):
    """
    读体脂秤 CSV，返回(数据数组, 导联列名, 采样率Hz, 单位)。

    返回:
        data  : numpy 数组, shape = (时间点数, 6)  单位已转成 uV
        names : 6 个有效通道对应的导联名(这里用通道号标记)
        fs    : 采样率 (Hz)
    """
    # 2.1 先读元信息：取出采样率（表头前有几行不定，用动态查找更稳）
    fs = 500.0          # 默认
    # 2.2 用 csv 读取：找到表头行所在位置，然后读数据
    rows = []
    header = None
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:                    # 跳过空行
                continue
            first = row[0].strip()
            # 表头行：第一个字段是 "Index"
            if header is None and first == "Index":
                header = row
                continue
            if header is not None:
                # 已过表头，开始读数据行
                rows.append([float(x) for x in row])
            else:
                # 表头之前，提取采样率
                if "采样率" in first:
                    fs = float(first.split(":")[-1].strip())

    # 如果没找到表头，报错
    if header is None:
        raise ValueError(f"CSV 中找不到表头行(Index...): {path}")

    arr = np.array(rows)                   # (N, 13) 含 Index 列
    # 2.3 取出有效通道列
    #   列名 -> 索引：header[1:] 对应 '1'..'12'
    valid_cols = ["12", "2", "9", "10", "11", "1"]   # 官方指定的有效6导联
    col_index = [header.index(c) for c in valid_cols]  # 这些列在第几列
    data6 = arr[:, col_index].astype(float)             # (N, 6)

    # 2.4 处理占位值：把 399.856934 附近的值设成 NaN（缺失）
    PH = 399.856934
    data6 = np.where(np.abs(data6 - PH) < 1e-2, np.nan, data6)

    # 2.5 单位 mV -> uV（×1000）
    data6 = data6 * 1000.0

    return data6, valid_cols, fs

# ---------------- 3. 调用 ----------------
data6, names, fs = read_bodyscale_csv(csv_path)

print("=" * 50)
print("体脂秤 CSV 读取成功！")
print(f"数据形状: {data6.shape}  (时间点数×6导联)")
print(f"有效导联通道: {names}")
print(f"采样率: {fs:.0f} Hz  时长: {data6.shape[0]/fs:.1f} 秒")
print(f"导联数据单位: uV")
print(f"通道1 前3个值(uV): {np.round(data6[:3, 0], 2)}")
# 打印每列 NaN(占位) 数量
nan_cnt = np.isnan(data6).sum(axis=0)
print(f"每列占位(NaN)数: {nan_cnt}  (应为0,因为取的都是有效通道)")
print("=" * 50)

# ---------------- 4. 画 6 导联波形 ----------------
n_points = int(fs * 10)      # 前 10 秒
t = np.arange(n_points) / fs

fig, axes = plt.subplots(6, 1, sharex=True, figsize=(12, 10))
for i in range(6):
    ax = axes[i]
    ax.plot(t, data6[:n_points, i], linewidth=0.8)
    ax.set_ylabel(f"通道{names[i]} (uV)", fontsize=9)
    ax.set_title(f"体脂秤 通道{names[i]} ECG（前10秒）", fontsize=10)
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("时间 (秒)")
fig.suptitle("体脂秤 6 导联 ECG", fontsize=13)
plt.tight_layout()

results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(results_dir, exist_ok=True)
out_png = os.path.join(results_dir, "step2_体脂秤6导联波形10stab2.png")
plt.savefig(out_png, dpi=150)
plt.show()
print(f"\n图像已保存到: {out_png}")
