"""models_v3.py —— 阶段③ CNN V3（U-Net skip + 每导联独立解码器 + 线性残差基线）

与 v2 完全隔离，不 import models.py。
- 共享编码器：3 层 Conv1d + ReLU + MaxPool（5000→625）
- 12 个独立解码器：每个学一个目标导的残差（625→5000）
- U-Net 标准 concat skip：E2(64,1250)→D1, E1(32,2500)→D2
- 线性残差基线：固定矩阵 W (12, C_in)，输出 = W·X + 残差
"""
import torch
import torch.nn as nn


class CNNBaselineV3(nn.Module):
    """V3: 共享编码器 + 12 独立解码器 + U-Net skip + 线性残差基线"""

    def __init__(self, n_leads_in, hidden=128):
        super().__init__()
        self.n_leads_in = n_leads_in

        # ---- 共享编码器（3 层下采样）----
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

        # ---- 12 个独立解码器（每个学一个目标导的残差）----
        # 每个解码器：D1(128→64, up×2) → concat E2 → D2(128→32, up×2) → concat E1 → D3(64→1, up×2)
        self.decoders = nn.ModuleList()
        for _ in range(12):
            self.decoders.append(nn.ModuleDict({
                'd1': nn.Sequential(
                    nn.ConvTranspose1d(hidden, 64, kernel_size=4, stride=2, padding=1),
                    nn.ReLU(),
                ),  # (B, 64, 1250)
                'd2': nn.Sequential(
                    nn.ConvTranspose1d(128, 32, kernel_size=4, stride=2, padding=1),
                    nn.ReLU(),
                ),  # 输入 128 = 64(D1) + 64(E2) concat, (B, 32, 2500)
                'd3': nn.ConvTranspose1d(64, 1, kernel_size=4, stride=2, padding=1),
                # 输入 64 = 32(D2) + 32(E1) concat, (B, 1, 5000)
            }))

        # ---- 线性残差基线（固定，register_buffer，不可训练）----
        # W 形状 (12, n_leads_in)，由 train_v3.py 拟合后通过 set_linear_baseline 存入
        self.register_buffer('W_baseline', torch.zeros(12, n_leads_in))

    def set_linear_baseline(self, W):
        """设置固定线性基线矩阵 W (12, n_leads_in)，转为 tensor 存入 buffer"""
        self.W_baseline.copy_(torch.from_numpy(W).float())

    def forward(self, x):
        # x: (B, n_leads_in, 5000)
        # ---- 编码器 ----
        e1 = self.enc1(x)   # (B, 32, 2500)
        e2 = self.enc2(e1)  # (B, 64, 1250)
        h = self.enc3(e2)   # (B, hidden, 625)

        # ---- 线性基线：Y_base = W · X（逐点矩阵乘法）----
        # W_baseline: (12, C_in), x: (B, C_in, T) → (B, 12, T)
        y_base = torch.einsum('oc,bct->bot', self.W_baseline, x)

        # ---- 12 个独立解码器，各学一个残差 ----
        residuals = []
        for dec in self.decoders:
            d1 = dec['d1'](h)                          # (B, 64, 1250)
            d1_cat = torch.cat([d1, e2], dim=1)       # concat skip → (B, 128, 1250)
            d2 = dec['d2'](d1_cat)                     # (B, 32, 2500)
            d2_cat = torch.cat([d2, e1], dim=1)       # concat skip → (B, 64, 2500)
            d3 = dec['d3'](d2_cat)                     # (B, 1, 5000)
            residuals.append(d3)
        delta = torch.cat(residuals, dim=1)            # (B, 12, 5000)

        # ---- 输出 = 基线 + 残差 ----
        return y_base + delta
