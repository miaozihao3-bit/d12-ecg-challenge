"""
step1_读取手表XML并画图.py
=====================
目标：把"手表单导联 XML"读进来，取出 I 导联数据（numpy 数组），
      画出前几秒的波形并存成 png 图片。

本脚本只用到 numpy + matplotlib（不用 torch），
目的是让你看懂"XML 数据是怎么变成数组的"。

运行方式（在 VSCode 打开 baseline 文件夹后，在集成终端）：
    python scripts/step1_读取手表XML并画图.py

运行后你会看到：
    1. 终端打印出 I 导联的形状、采样率、时间长度
    2. 生成一张图 results/step1_手表I导联波形.png
"""

import os
import xml.etree.ElementTree as ET   # Python 解析 XML 的标准库
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ---- 解决中文显示成方块：自动找一个系统里支持中文的字体 ----
_zh_fonts = [f.name for f in fm.fontManager.ttflist
             if any(k in f.name for k in ("Hei", "Yahei", "Song", "Kai", "SimSun", "WenQuanYi"))]
if _zh_fonts:
    plt.rcParams["font.sans-serif"] = _zh_fonts            # 用中文字体
    plt.rcParams["axes.unicode_minus"] = False             # 负号不要显示成方块

# ---------------- 1. 指定数据文件路径 ----------------
# 数据样例在 竞赛/数据集/数据样例/ 里，这里用 ".." 回到 baseline 上一级
BASE = os.path.join(os.path.dirname(__file__), "..", "..", "数据集", "数据样例")

# 三个可选数据源（改这个开关即可切换）
#   "watch"   -> 手表_单导联_实例.xml   仅 I 导联有效，胸导联全 0
#   "ecg12"   -> 心电机器_12导联_实例.xml  完整 12 导联（真实波形）
#   "scale"   -> 体脂秤_6导联_实例.csv   6 导联（CSV 格式，非 XML）
DATA_SOURCE = "ecg12"   # <-- 改成 watch / ecg12 / scale 看不同效果

if DATA_SOURCE == "watch":
    xml_path = os.path.join(BASE, "手表_单导联_实例.xml")
elif DATA_SOURCE == "ecg12":
    xml_path = os.path.join(BASE, "心电机器_12导联_实例.xml")
elif DATA_SOURCE == "scale":
    xml_path = os.path.join(BASE, "体脂秤_6导联_实例.csv")
else:
    raise ValueError(f"未知 DATA_SOURCE: {DATA_SOURCE}")

# ---------------- 2. 定义解析函数 ----------------
def parse_ecg_xml(path):
    """
    从 AnnotatedECG 格式的 XML 里抽取 12 个导联的数据。

    返回:
        leads: dict, 键是导联名（如 'MDC_ECG_LEAD_I'），值是 numpy 数组
        scale: 整数码 -> 物理量(uV) 的缩放因子
        fs   : 采样率 (Hz)
    """
    tree = ET.parse(path)
    root = tree.getroot()

    # 2.1 收集所有导联数据（取每个导联"最长"的一段 = 主段）
    # 注意：XML 里同一导联可能出现多次（主段120k点 + 节选段1200点），
    #       我们要的是最长的主段。
    leads = {}
    for seq in root.iter("{urn:hl7-org:v3}sequence"):
        code_el = seq.find("{urn:hl7-org:v3}code")
        digits_el = seq.find(".//{urn:hl7-org:v3}digits")
        if code_el is None or digits_el is None or not digits_el.text:
            continue
        name = code_el.get("code")
        # 只收集以 MDC_ECG_LEAD_ 开头的数据型序列（跳过时间序列）
        if not name.startswith("MDC_ECG_LEAD_"):
            continue
        # 把字符串数字列表转成 numpy 整数数组
        values = np.array([int(x) for x in digits_el.text.split()], dtype=float)
        # 若该导联已记录过，保留更长的一段
        if name not in leads or len(values) > len(leads[name]):
            leads[name] = values

    # 2.2 缩放因子：XML 里存的是整数码，乘 scale 才是 uV
    scale = 0.1575  # 从 <scale value="0.1575" unit="uV"> 读出

    # 2.3 采样率：时间序列 time sequence 的 increment = 采样周期(秒)
    fs = 1000.0  # 兜底：实测约 1kHz
    for glist in root.iter("{urn:hl7-org:v3}GLIST_TS"):
        increment = glist.get("increment")
        if increment:
            fs = 1.0 / float(increment)
            break

    return leads, scale, fs

# ---------------- 3. 调用并打印信息 ----------------
leads, scale, fs = parse_ecg_xml(xml_path)

print("=" * 50)
print("解析成功！")
print(f"XML 里实际能找到的导联: {list(leads.keys())}")
print(f"采样率: {fs:.0f} Hz")
print("=" * 50)

# ---------------- 4. 画波形 ----------------
# 只画前 10 秒,便于看清心电 P-QRS-T 基本形态
n_points = int(fs * 10)          # 10秒对应的采样点
t = np.arange(n_points) / fs    # 时间轴（秒）

# 标准 12 导联顺序（注意：不是 MDC_ECG_LEAD_1...，而是 I/II/III/aVR/aVL/aVF/V1-V6）
LEAD_NAMES = [
    "MDC_ECG_LEAD_I", "MDC_ECG_LEAD_II", "MDC_ECG_LEAD_III",
    "MDC_ECG_LEAD_AVR", "MDC_ECG_LEAD_AVL", "MDC_ECG_LEAD_AVF",
    "MDC_ECG_LEAD_V1", "MDC_ECG_LEAD_V2", "MDC_ECG_LEAD_V3",
    "MDC_ECG_LEAD_V4", "MDC_ECG_LEAD_V5", "MDC_ECG_LEAD_V6",
]

fig, axes = plt.subplots(12, 1, sharex=True, figsize=(12, 18))
for i, lead_name in enumerate(LEAD_NAMES):
    ax = axes[i]
    if lead_name in leads:
        # 有数据：换算成 uV 并画波形
        lead_data = leads[lead_name] * scale
        ax.plot(t, lead_data[:n_points], linewidth=0.8)
        # 如果整个导联全是 0，说明该设备没采集这个导联（如手表的 V1-V6）
        if np.all(lead_data[:min(len(lead_data), n_points)] == 0):
            ax.set_title(f"{lead_name}  (全0，此设备未采集)", fontsize=10)
        else:
            ax.set_title(f"{lead_name}", fontsize=10)
    else:
        # 完全没有这个导联键：可能是手表的胸导联
        ax.text(0.5, 0.5, "无此导联数据", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{lead_name}  (缺失)", fontsize=10)
    ax.set_ylabel("uV", fontsize=8)
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("时间 (秒)")
fig.suptitle("12 导联 ECG（前 10 秒）", fontsize=14)
plt.tight_layout()

# 保存结果图片到 results/ 目录（文件名带数据源，方便区分）
results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(results_dir, exist_ok=True)
out_png = os.path.join(results_dir, f"step1_手表12导联波形10s_{DATA_SOURCE}.png")
plt.savefig(out_png, dpi=150)
plt.show()
print(f"\n图像已保存到: {out_png}")
