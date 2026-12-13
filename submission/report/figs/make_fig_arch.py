# -*- coding: utf-8 -*-
"""生成技术路线架构图 fig_arch.png"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

PAPER = "#FFFFFF"; INK = "#15171A"; MUTED = "#6E7378"
TEAL = "#0E6B5C"; TEAL_SOFT = "#E2EFEB"; TEAL_LINE = "#9CC7BF"
AMBER = "#B4762A"; AMBER_SOFT = "#F4EADB"; GRAY = "#ECE9E2"; GRAY_LINE = "#D8D4CB"

W, H = 13.2, 4.9
FIGW, FIGH = 9.4, 3.5
fig, ax = plt.subplots(figsize=(FIGW, FIGH), dpi=260)
fig.patch.set_facecolor(PAPER)
ax.set_facecolor(PAPER)
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, title, sub="", fc="white", ec=TEAL, dashed=False, tc=INK):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.02,rounding_size=0.07",
                       linewidth=1.2, edgecolor=ec, facecolor=fc,
                       linestyle=(0, (4, 3)) if dashed else "solid", zorder=2)
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
                fontsize=11.2, color=tc, fontweight="bold", zorder=3)
        ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center",
                fontsize=8.8, color=MUTED, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=11.2, color=tc, fontweight="bold", zorder=3)


def arrow(p1, p2, color=TEAL_LINE, dashed=False, lw=1.3, rad=0.0):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=10,
                        linewidth=lw, color=color, zorder=1,
                        connectionstyle=f"arc3,rad={rad}",
                        linestyle=(0, (4, 3)) if dashed else "solid",
                        shrinkA=2, shrinkB=2)
    ax.add_patch(a)


def label(x, y, text, color=MUTED, size=7.2, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color, zorder=4)


# ---------- Row 1 ----------
y1, h1 = 3.55, 0.62
box(0.30, y1, 1.85, h1, "四设备输入", "watch / scale / d6 / d12", fc=GRAY, ec=GRAY_LINE)
box(2.45, y1, 2.20, h1, "FFT 互相关校准", "全范围 + 亚样本")
box(4.95, y1, 1.95, h1, "置信度判定", "强度 <0.35 或覆盖 <80%")
arrow((2.15, y1 + h1 / 2), (2.45, y1 + h1 / 2))
arrow((4.65, y1 + h1 / 2), (4.95, y1 + h1 / 2))

# ---------- Row 2 ----------
y2 = 2.35
box(2.45, y2, 2.20, h1, "5 拍窗重采样", "5000 点 · 步进 2 拍")
box(4.95, y2, 1.95, h1, "d12-I 降级", "仅 I 导 · 已披露",
    fc=AMBER_SOFT, ec=AMBER, dashed=True, tc="#7A4E16")
arrow((5.925, y1), (5.925, y2 + h1), color=AMBER, dashed=True)
label(6.05, (y1 + y2 + h1) / 2, "无重叠", color=AMBER, ha="left")
arrow((4.95 + 0.02, y2 + h1 / 2), (4.65, y2 + h1 / 2), color=AMBER, dashed=True)
arrow((4.95, y1 + h1 / 2 - 0.02), (4.65, y2 + h1 - 0.02), color=TEAL_LINE, rad=-0.18)
label(4.48, (y1 + y2 + h1) / 2 + 0.08, "有重叠", color=MUTED, ha="right")

# ---------- Row 3 ----------
y3, h3 = 0.95, 0.68
box(2.45, y3, 1.45, h3, "WaveNet", "1.6M · 冻结")
box(4.05, y3, 1.05, h3, "VCG", "3×5000", fc=TEAL_SOFT, ec=TEAL)
box(5.25, y3, 1.15, h3, "固定 A", "12×3 · 固定", fc=TEAL_SOFT, ec=TEAL)
box(6.55, y3, 1.55, h3, "残差头", "524 参数")
box(8.25, y3, 1.55, h3, "重叠拼接", "stride 2 · 平均")
box(9.95, y3, 2.05, h3, "官方预处理 + CSV", "60000 点 @500Hz", fc=GRAY, ec=GRAY_LINE)

arrow((3.55, y2), (3.55, y3 + h3))
arrow((3.90, y3 + h3 / 2), (4.05, y3 + h3 / 2))
arrow((5.10, y3 + h3 / 2), (5.25, y3 + h3 / 2))
arrow((6.40, y3 + h3 / 2), (6.55, y3 + h3 / 2))
arrow((8.10, y3 + h3 / 2), (8.25, y3 + h3 / 2))
arrow((9.80, y3 + h3 / 2), (9.95, y3 + h3 / 2))

# ---------- Legend ----------
ly = 4.52
ax.plot([9.55, 9.95], [ly, ly], color=TEAL_LINE, lw=1.4)
ax.text(10.02, ly, "有重叠：主路径", fontsize=8.8, color=MUTED, va="center")
ax.plot([9.55, 9.95], [ly - 0.22, ly - 0.22], color=AMBER, lw=1.4, linestyle=(0, (4, 3)))
ax.text(10.02, ly - 0.22, "无重叠：d12-I 降级", fontsize=8.8, color=MUTED, va="center")

# ---------- Footer note ----------
ax.text(0.30, 0.30, "逐被试遍历；对象缺失时按 d6 / scale 通道互备，三任务 CSV 永不缺人；输出前统一截取 60000 点。",
        fontsize=8.8, color=MUTED, va="center")

plt.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
out = os.path.join(os.path.dirname(__file__), "..", "..", "figs", "fig_arch.png")
fig.savefig(out, dpi=220, facecolor=PAPER)
print("saved", out, os.path.getsize(out))

