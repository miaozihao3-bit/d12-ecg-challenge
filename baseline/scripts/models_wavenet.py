"""models_wavenet.py —— WaveNet 改进版（扩张卷积 + 门控激活）

参考 WaveNet (2024) 的核心思想：
1. 多层扩张卷积（dilated convolution），感受野指数增长
2. 门控激活单元（gated activation unit）：tanh * sigmoid
3. 残差连接 + 跳跃连接（residual + skip connections）
4. 非因果卷积（可看到未来点，适合 ECG 重建任务）

与 U-Net 的区别：
- 不下采样/上采样，保持原始分辨率
- 感受野通过扩张卷积指数增长（10层≈3000点≈6秒）
- 门控激活比 ReLU 更适合生成任务

输出顺序：I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class WaveNetBlock(nn.Module):
    """单层 WaveNet 块：扩张卷积 + 门控激活 + 残差 + 跳跃

    Args:
        hidden: 通道数
        dilation: 扩张率
        kernel_size: 卷积核大小
    """
    def __init__(self, hidden, dilation, kernel_size=3):
        super().__init__()
        self.dilation = dilation
        padding = dilation  # 非因果，保持长度
        # 扩张卷积：输出 2*hidden，分别给 tanh 和 sigmoid
        self.conv = nn.Conv1d(hidden, 2 * hidden, kernel_size,
                              padding=padding, dilation=dilation)
        # 1x1 卷积：残差路径
        self.res_conv = nn.Conv1d(hidden, hidden, 1)
        # 1x1 卷积：跳跃路径
        self.skip_conv = nn.Conv1d(hidden, hidden, 1)

    def forward(self, x):
        """
        Args:
            x: (B, hidden, L)
        Returns:
            residual: (B, hidden, L) 用于下一层
            skip: (B, hidden, L) 用于最终输出
        """
        # 扩张卷积
        out = self.conv(x)  # (B, 2*hidden, L)
        # 门控激活：tanh(filter) * sigmoid(gate)
        filter_, gate_ = out.chunk(2, dim=1)
        activated = torch.tanh(filter_) * torch.sigmoid(gate_)  # (B, hidden, L)
        # 残差 + 跳跃
        residual = x + self.res_conv(activated)  # (B, hidden, L)
        skip = self.skip_conv(activated)  # (B, hidden, L)
        return residual, skip


class WaveNetECG(nn.Module):
    """WaveNet for ECG 导联重建：输入有限导联，输出 12 导联

    Args:
        n_leads_in: 输入导联数
        hidden: 隐藏通道数
        n_layers: WaveNet 层数
        n_stacks: 堆叠数（可选，简化版用 1 stack）
    """
    def __init__(self, n_leads_in, hidden=128, n_layers=10):
        super().__init__()
        self.n_leads_in = n_leads_in
        self.hidden = hidden
        self.n_layers = n_layers

        # 输入层：1x1 卷积映射到 hidden
        self.input_conv = nn.Conv1d(n_leads_in, hidden, 1)

        # WaveNet 块：扩张率 1, 2, 4, ..., 2^(n_layers-1)
        self.blocks = nn.ModuleList()
        for i in range(n_layers):
            dilation = 2 ** i
            self.blocks.append(WaveNetBlock(hidden, dilation))

        # 输出层：累加所有跳跃连接，映射到 12 导联
        self.output_conv = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, 1),
            nn.ReLU(),
            nn.Conv1d(hidden, 12, 1),
        )

    def forward(self, x):
        """
        Args:
            x: (B, n_leads_in, L)
        Returns:
            out: (B, 12, L)
        """
        # 输入映射
        h = self.input_conv(x)  # (B, hidden, L)

        # WaveNet 块：累加跳跃连接
        skip_sum = 0
        for block in self.blocks:
            h, skip = block(h)
            skip_sum = skip_sum + skip

        # 输出
        out = self.output_conv(skip_sum)  # (B, 12, L)
        return out

    def receptive_field(self):
        """计算感受野（点）"""
        # 每层扩张卷积的感受野增量 = (kernel_size - 1) * dilation
        # 总感受野 = 1 + sum((3-1) * 2^i for i in range(n_layers))
        rf = 1 + sum(2 * (2 ** i) for i in range(self.n_layers))
        return rf


if __name__ == "__main__":
    model = WaveNetECG(n_leads_in=6, hidden=128, n_layers=10)
    x = torch.randn(2, 6, 5000)
    y = model(x)
    n_params = sum(p.numel() for p in model.parameters())
    rf = model.receptive_field()
    print(f"WaveNet 输入: {x.shape}, 输出: {y.shape}")
    print(f"参数量: {n_params:,}, 感受野: {rf} 点 ({rf/500:.1f} 秒 @500Hz)")
