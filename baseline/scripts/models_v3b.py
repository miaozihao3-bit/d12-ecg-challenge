"""models_v3b.py —— V3 优化版（针对六导过拟合问题）

与 v3 完全隔离，不 import models_v3。
改动（相对 v3）：
1. 去掉线性残差基线（六导 W(12,6) 训练集 CC=0.36 但验证集泛化差）
2. 解码器分组：6 肢体导独立 + 6 胸导共享一个解码器（胸导过拟合最严重，共享参数）
3. 加 Dropout 正则化（编码器后 p=0.2，解码器层间 p=0.1）
4. 参数量 ~50 万（v3 为 68 万，减少 26%）

输出顺序：I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
"""
import torch
import torch.nn as nn


class CNNBaselineV3B(nn.Module):
    """V3B: 共享编码器 + 分组解码器 + U-Net skip + Dropout，无线性基线"""

    def __init__(self, n_leads_in, hidden=128, dropout=0.2):
        super().__init__()
        self.n_leads_in = n_leads_in

        # ---- 共享编码器（3 层下采样，与 v3 相同）----
        self.enc1 = nn.Sequential(
            nn.Conv1d(n_leads_in, 32, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )  # (B, 32, 2500)
        self.enc2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )  # (B, 64, 1250)
        self.enc3 = nn.Sequential(
            nn.Conv1d(64, hidden, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )  # (B, hidden, 625)
        self.dropout_h = nn.Dropout(dropout)

        # ---- 6 个肢体导独立解码器（I, II, III, aVR, aVL, aVF）----
        self.limb_decoders = nn.ModuleList()
        for _ in range(6):
            self.limb_decoders.append(nn.ModuleDict({
                'd1': nn.Sequential(
                    nn.ConvTranspose1d(hidden, 64, kernel_size=4, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Dropout(dropout * 0.5),
                ),  # (B, 64, 1250)
                'd2': nn.Sequential(
                    nn.ConvTranspose1d(128, 32, kernel_size=4, stride=2, padding=1),
                    nn.ReLU(),
                    nn.Dropout(dropout * 0.5),
                ),  # 输入 128=64(D1)+64(E2), (B, 32, 2500)
                'd3': nn.ConvTranspose1d(64, 1, kernel_size=4, stride=2, padding=1),
                # 输入 64=32(D2)+32(E1), (B, 1, 5000)
            }))

        # ---- 1 个胸导共享解码器（输出 6 通道 V1-V6）----
        self.chest_decoder = nn.ModuleDict({
            'd1': nn.Sequential(
                nn.ConvTranspose1d(hidden, 64, kernel_size=4, stride=2, padding=1),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
            ),
            'd2': nn.Sequential(
                nn.ConvTranspose1d(128, 32, kernel_size=4, stride=2, padding=1),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
            ),
            'd3': nn.ConvTranspose1d(64, 6, kernel_size=4, stride=2, padding=1),
            # 输出 6 通道 = V1~V6
        })

    def forward(self, x):
        # x: (B, n_leads_in, 5000)
        # ---- 编码器 ----
        e1 = self.enc1(x)   # (B, 32, 2500)
        e2 = self.enc2(e1)  # (B, 64, 1250)
        h = self.enc3(e2)   # (B, hidden, 625)
        h = self.dropout_h(h)

        # ---- 肢体导：6 个独立解码器 ----
        limb_outs = []
        for dec in self.limb_decoders:
            d1 = dec['d1'](h)
            d1_cat = torch.cat([d1, e2], dim=1)  # (B, 128, 1250)
            d2 = dec['d2'](d1_cat)
            d2_cat = torch.cat([d2, e1], dim=1)  # (B, 64, 2500)
            d3 = dec['d3'](d2_cat)               # (B, 1, 5000)
            limb_outs.append(d3)
        limb_out = torch.cat(limb_outs, dim=1)   # (B, 6, 5000)

        # ---- 胸导：1 个共享解码器输出 6 通道 ----
        d1 = self.chest_decoder['d1'](h)
        d1_cat = torch.cat([d1, e2], dim=1)
        d2 = self.chest_decoder['d2'](d1_cat)
        d2_cat = torch.cat([d2, e1], dim=1)
        chest_out = self.chest_decoder['d3'](d2_cat)  # (B, 6, 5000)

        # ---- 拼接：肢体导(6) + 胸导(6) = 12 ----
        return torch.cat([limb_out, chest_out], dim=1)  # (B, 12, 5000)
