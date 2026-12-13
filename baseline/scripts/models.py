"""models.py —— 阶段②两个 baseline 模型，统一接口 forward(x) -> (batch, 12, 5000)

- CNNBaseline(B): 1D-CNN 编码器 + 全局池化 + 线性映射到 12 导联（v1 验证链路）
- MiniTransformer(C): 1D-CNN 下采样 + 2 层 TransformerEncoder + ConvTranspose 上采样

两者输入输出形状完全一致，train.py / evaluate.py 可无缝替换。
"""
import torch
import torch.nn as nn


class CNNBaseline(nn.Module):
    """B: 卷积编码器压缩信号，v2 输出头逐点生成 12 导联波形（能拿真 CC）"""

    def __init__(self, n_leads_in, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_leads_in, 32, kernel_size=15, padding=7), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=15, padding=7), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, hidden, kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
        )
        # v2 输出头：编码器输出 (batch, hidden, 625) -> 上采样回 5000 点 12 导
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(hidden, 64, kernel_size=4, stride=2, padding=1), nn.ReLU(),  # 625->1250
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),     # 1250->2500
            nn.ConvTranspose1d(32, 12, kernel_size=4, stride=2, padding=1),                # 2500->5000
        )

    def forward(self, x):
        # x: (batch, n_leads_in, T)
        h = self.encoder(x)              # (batch, hidden, T/8=625)
        y = self.decoder(h)              # (batch, 12, T=5000)
        return y


class MiniTransformer(nn.Module):
    """C: Conv1d 下采样到 1250 点 -> TransformerEncoder -> ConvTranspose 上采样回 5000 点"""

    def __init__(self, n_leads_in, d_model=64, nhead=4, num_layers=2, dim_feedforward=256):
        super().__init__()
        self.d_model = d_model
        self.proj_in = nn.Conv1d(n_leads_in, d_model, kernel_size=4, stride=4)  # T -> T/4
        self.pos = nn.Parameter(torch.randn(1, 1250, d_model) * 0.02)          # 对应 5000 点输入
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.deconv = nn.ConvTranspose1d(d_model, 12, kernel_size=4, stride=4) # T/4 -> T

    def forward(self, x):
        # x: (batch, n_leads_in, T=5000)
        h = self.proj_in(x)                  # (batch, d_model, 1250)
        h = h.transpose(1, 2)                # (batch, 1250, d_model)
        h = h + self.pos                     # 位置编码
        h = self.encoder(h)                  # (batch, 1250, d_model)
        h = h.transpose(1, 2)                # (batch, d_model, 1250)
        h = self.deconv(h)                   # (batch, 12, 5000)
        return h