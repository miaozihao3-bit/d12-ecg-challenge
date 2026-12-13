# -*- coding: utf-8 -*-
"""s4d.py — 方案二第一实验：S4D 对角 SSM 主干（纯 PyTorch，FFT 并行）

设计依据（研究报告_架构上限归因与换代方案.md 方案二）：
  - SaShiMi（ICLR 2022）S4 波形生成超 WaveNet——文献同源
  - S4D（Gu et al. 2022）：对角 LTI SSM，卷积核可预计算 → FFT 并行，
    无需 mamba-ssm CUDA 编译（Windows 不可装），训练速度与普通卷积同量级
  - 架构对齐 VCGWaveNetE：同 hidden=128 / 同 VCG 头 / 同残差+跳连结构，
    唯一变量 = 序列混合器（WaveNet 扩张卷积 → S4D SSM）→ 干净的消融
  - 时间常数谱按 ECG 生理设计：τ 从 25 点（50ms，QRS 内）到 2500 点
    （5 秒，跨心拍），对数均匀铺开——长记忆通道覆盖整段节律

阶梯实验（research_mamba/README 见聊天记录）：
  step1: S4D@5000 切段（同 mix1s 配方）→ 对照 WaveNet 基线 val r 0.3843
  step2: S4D@20000 / @60000 整段（数据管道后续）→ 对照口径缝假设
"""
import math
import torch
import torch.nn as nn


class S4DCore(nn.Module):
    """对角 LTI SSM：y[i] = C·Ā^i·B̄ ⊛ u（因果卷积），FFT 并行计算。

    连续系统 x' = A x + B u, y = C x + D u；A 对角负实部（LTI，非 selective）。
    以采样点为步长离散（dt=1）：Ā = exp(A)，B̄ = B·dt（欧拉近似，实验级够用）。
    卷积核 K[k] = C·Ā^k·B̄，衰减速度 = 通道时间常数 τ = 1/|A|。
    """

    def __init__(self, d, tau_min=25.0, tau_max=2500.0):
        super().__init__()
        # τ 对数均匀铺开（ECG 生理尺度：50ms QRS ~ 5s 跨心拍）→ A = -1/τ
        tau = torch.logspace(math.log10(tau_min), math.log10(tau_max), d)
        self.A_log = nn.Parameter(torch.log(1.0 / tau))      # (d,) 可学
        self.B = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.C = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.D = nn.Parameter(torch.ones(d) * 0.5)

    def forward(self, u):                                    # (B, d, L)
        # cuFFT half 精度只支持 2 的幂尺寸 → FFT 段强制 float32 + 禁用 autocast，
        # 并把 FFT 长度补到 ≥2L 的最小 2 的幂（快且稳）
        with torch.autocast(device_type=u.device.type, enabled=False):
            u32 = u.float()
            A = -torch.exp(self.A_log)                       # (d,)
            Abar = torch.exp(A)                              # dt=1（采样点步长）
            L = u32.shape[-1]
            i = torch.arange(L, device=u32.device, dtype=u32.dtype)
            # powers[k] = Abar^k：数值稳定（|Abar|<1 → 衰减，不会溢出）
            powers = Abar.view(-1, 1) ** i.view(1, -1)       # (d, L)
            K = self.C.view(-1, 1) * powers * self.B.view(-1, 1)  # (d, L)
            n = 1 << (2 * L - 1).bit_length()                # ≥2L 的最小 2 的幂
            Uf = torch.fft.rfft(u32, n=n, dim=-1)
            Kf = torch.fft.rfft(K, n=n, dim=-1)
            y = torch.fft.irfft(Uf * Kf, n=n, dim=-1)[..., :L]  # 因果前 L 点
            y = y + self.D.view(1, -1, 1) * u32
        return y.to(u.dtype)                                # 回 autocast 精度


class GatedS4DBlock(nn.Module):
    """Mamba 式门控块：LayerNorm → in_proj → S4D × sigmoid 门 → out_proj。
    返回 (h, skip)——残差走 h，跳连走门控输出，与 WaveNetBlock 用法对齐。"""

    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Conv1d(d, 2 * d, 1)               # x 路与 gate 路
        self.ssm = S4DCore(d)
        self.out_proj = nn.Conv1d(d, d, 1)

    def forward(self, u):                                    # (B, d, L)
        x = self.norm(u.transpose(1, 2)).transpose(1, 2)
        xz = self.in_proj(x)
        xg, z = xz.chunk(2, dim=1)                          # (B,d,L) × 2
        y = self.ssm(xg) * torch.sigmoid(z)                 # 门控（Mamba 式）
        y = self.out_proj(y)
        return u + y, y                                      # 残差 + 跳连


class VCGS4D(nn.Module):
    """VCGS4D：S4D 主干 + VCG 瓶颈头——与 VCGWaveNetE 逐位对齐的对照件。
    感受野 = 全序列（LTI 核衰减到 τ_max=2500 点，仍有限记忆但远超 8191 的
    硬截断——S4D 是软记忆）。"""

    def __init__(self, n_leads_in, d=128, n_layers=12):
        super().__init__()
        from models import VCGProjector
        self.input_conv = nn.Conv1d(n_leads_in, d, 1)
        self.blocks = nn.ModuleList([GatedS4DBlock(d) for _ in range(n_layers)])
        self.output_conv = nn.Sequential(
            nn.ReLU(), nn.Conv1d(d, d, 1),
            nn.ReLU(), nn.Conv1d(d, 3, 1),                   # 3 = VCG X,Y,Z
        )
        self.projector = VCGProjector()                      # 固定 12×3 物理 A

    def forward(self, x):                                   # (B, C, L)
        h = self.input_conv(x)
        skip_sum = 0
        for block in self.blocks:
            h, skip = block(h)
            skip_sum = skip_sum + skip
        vcg = self.output_conv(skip_sum)                     # (B, 3, L)
        return self.projector(vcg)                           # (B, 12, L)
