"""model.py — Step3：最简 CNN 生成器（从零手搓版）

## 任务形式化

    输入 x : (B, 6, 5000)   六导联 I,II,III,aVR,aVL,aVF，5 拍 ≈5 s，单位 µV
    输出 y : (B, 12, 5000)  12 导联 I,II,III,aVR,aVL,aVF,V1~V6
    这是一个 **序列到序列的同分辨率回归**：输入输出等长，逐点对应。

## 逐个设计选择及其理由（答辩必答）

1. **为什么用 Conv1d 而不是全连接？**
   ECG 是时序波形，同一个形态（QRS 尖峰）会出现在任意时刻。
   卷积的**权值共享**让模型学「局部形态模板」而不是「第 3000 点应该是多少」，
   参数量也从 O(N²) 降到 O(kernel)。

2. **为什么不降采样？**
   评分是**逐点相关系数**，需要点对点对齐的输出。
   中间降采样再上采样会引入插值误差，直接保持原分辨率最稳。

3. **为什么要空洞卷积（dilated conv）？**
   普通卷积要堆很多层才能覆盖一个心拍（~0.8 s = 800 点 @1000Hz），
   而且堆深了梯度难传。空洞卷积以指数级扩大感受野、不增加参数：
       感受野 = 1 + Σ (kernel-1) × dilation
   本例 dilations=(1,2,4,8,16,32,64,128)，k=5：
       1 + 4×(1+2+4+8+16+32+64+128) = 1 + 4×255 = **1021 点 ≈ 1.02 s**
   刚好覆盖一个完整心拍，模型能同时看到 P、QRS、T 波。

4. **为什么输出 9 通道而不是 12？**（本项目的核心创新点①）
   标准肢体导联之间存在**确定性**关系（任意时刻成立）：
       aVR = -(I+II)/2,   aVL = (I-III)/2,   aVF = (II+III)/2
   所以模型只需要回归 9 个自由度（I, II, III, V1~V6），
   aVR/aVL/aVF 用公式**算出来**。好处：
     · 不损失任何表达能力（这 3 导本就由 I、II 决定，回归它们是浪费）
     · 输出**必然满足电生理一致性**，不会出现「aVR 和 I+II 自相矛盾」的荒谬波形
     · 答辩时这是一个清晰、可验证的创新点（可用 CC 验证恒等式成立）

5. **残差连接干什么用？**
   让每层只需学「在当前表示上要修正什么」，而不是从头重建波形。
   深层网络没有 skip 容易退化，这也是 WaveNet/U-Net 都用它的原因。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ECGCNN(nn.Module):
    """最简可用的 ECG 导联生成 CNN：空洞卷积堆叠 + Einthoven 生理先验输出头。"""

    def __init__(self, in_leads: int = 6, width: int = 64,
                 dilations: tuple = (1, 2, 4, 8, 16, 32, 64, 128),
                 kernel: int = 5):
        super().__init__()
        self.in_leads = in_leads

        # 输入投影：把 6 导升到 width 通道，给后续层一个统一的表示空间
        self.stem = nn.Conv1d(in_leads, width, kernel_size=1)

        # 空洞卷积块：每块 = 空洞卷积 + BN + ReLU + 残差
        self.blocks = nn.ModuleList()
        for d in dilations:
            self.blocks.append(nn.Sequential(
                # padding=d*(k-1)/2 保证「same」：输出长度 = 输入长度 5000
                nn.Conv1d(width, width, kernel, padding=d * (kernel - 1) // 2, dilation=d),
                nn.BatchNorm1d(width),   # 稳定训练（ECG 幅值跨被试差异大）
                nn.ReLU(inplace=True),
            ))

        # 输出头：width → 9 个自由度（I, II, III, V1~V6）
        self.head = nn.Conv1d(width, 9, kernel_size=1)

    @property
    def receptive_field(self) -> int:
        """理论感受野（点数），用于确认模型「看得到一整个心拍」。"""
        k, ds = 5, (1, 2, 4, 8, 16, 32, 64, 128)
        return 1 + sum((k - 1) * d for d in ds)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = h + blk(h)               # 残差：学「修正量」而不是重建整条波形
        h = self.head(h)                 # (B, 9, N)

        # ---- Einthoven/Goldberger 生理先验：3 个导联由公式派生 ----
        lead_i, lead_ii, lead_iii = h[:, 0:1], h[:, 1:2], h[:, 2:3]
        avr = -(lead_i + lead_ii) / 2.0          # Goldberger 中心端
        avl = (lead_i - lead_iii) / 2.0
        avf = (lead_ii + lead_iii) / 2.0
        v1, v2, v3, v4, v5, v6 = (h[:, 3:4], h[:, 4:5], h[:, 5:6],
                                  h[:, 6:7], h[:, 7:8], h[:, 8:9])

        # 拼回标准 12 导顺序（与赛题 LEAD_NAMES 一致）
        return torch.cat([lead_i, lead_ii, lead_iii, avr, avl, avf,
                          v1, v2, v3, v4, v5, v6], dim=1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    m = ECGCNN(in_leads=6)
    print(f"参数量: {count_params(m):,}   感受野: {m.receptive_field} 点 "
          f"({m.receptive_field/1000:.2f} s @1000Hz)")

    x = torch.randn(4, 6, 5000)
    y = m(x)
    print(f"输入 {tuple(x.shape)} → 输出 {tuple(y.shape)}")
    assert y.shape == (4, 12, 5000), "输出形状必须与输入等长、12 导"

    # 自检：输出的 aVR/aVL/aVF 必须严格满足生理关系（创新点①是否真的生效）
    i, ii, iii = y[:, 0], y[:, 1], y[:, 2]
    avr, avl, avf = y[:, 3], y[:, 4], y[:, 5]
    e1 = (avr - (-(i + ii) / 2)).abs().max().item()
    e2 = (avl - ((i - iii) / 2)).abs().max().item()
    e3 = (avf - ((ii + iii) / 2)).abs().max().item()
    print(f"生理恒等式最大残差: aVR {e1:.2e}  aVL {e2:.2e}  aVF {e3:.2e}")
    assert max(e1, e2, e3) < 1e-5, "派生导联未满足 Einthoven 关系"
    print("✅ 形状与生理一致性自检通过")