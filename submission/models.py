"""models.py — 12导联 ECG 生成模型（WaveNet + Transformer + 生理先验）

模型：
  WaveNetECG      基础版：n_in 导联 → 12 导联
  WaveNetECG_E    Einthoven 版：回归 I,II,III,V1~V6（9 通道），派生 aVR/aVL/aVF
  WaveNetECG_SE   E 版 + 肢体导 skip 直连
  TransformerECG  卷积下采样 + Transformer Encoder + 上采样，Einthoven 先验

输出导联顺序：I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]
EINTHOVEN_IDX = [0, 1, 2, 6, 7, 8, 9, 10, 11]
DERIVED = {"aVR": 3, "aVL": 4, "aVF": 5}

# ─── WaveNet ───────────────────────────────────────────────────────────────

class WaveNetBlock(nn.Module):
    def __init__(self, hidden, dilation, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(hidden, 2 * hidden, kernel_size,
                              padding=dilation, dilation=dilation)
        self.res_conv = nn.Conv1d(hidden, hidden, 1)
        self.skip_conv = nn.Conv1d(hidden, hidden, 1)

    def forward(self, x):
        out = self.conv(x)
        filt, gate = out.chunk(2, dim=1)
        act = torch.tanh(filt) * torch.sigmoid(gate)
        return x + self.res_conv(act), self.skip_conv(act)


def make_blocks(n_layers, hidden):
    return nn.ModuleList([WaveNetBlock(hidden, 2 ** i) for i in range(n_layers)])


class _WaveNetCore(nn.Module):
    def __init__(self, n_leads_in, hidden=128, n_layers=12, n_out=12, skip_from_input=False):
        super().__init__()
        self.n_leads_in = n_leads_in
        self.hidden = hidden
        self.n_layers = n_layers
        self.input_conv = nn.Conv1d(n_leads_in, hidden, 1)
        self.blocks = make_blocks(n_layers, hidden)
        self.skip_from_input = skip_from_input
        if skip_from_input:
            self.input_skip = nn.Conv1d(n_leads_in, hidden, 1)
        self.output_conv = nn.Sequential(
            nn.ReLU(), nn.Conv1d(hidden, hidden, 1),
            nn.ReLU(), nn.Conv1d(hidden, n_out, 1),
        )

    def forward(self, x):
        h = self.input_conv(x)
        skip_sum = 0
        for block in self.blocks:
            h, skip = block(h)
            skip_sum = skip_sum + skip
        if self.skip_from_input:
            skip_sum = skip_sum + self.input_skip(x)
        return self.output_conv(skip_sum)

    def receptive_field(self):
        return 1 + sum(2 * (2 ** i) for i in range(self.n_layers))


class WaveNetECG(_WaveNetCore):
    def __init__(self, n_leads_in, hidden=128, n_layers=12, skip_from_input=False):
        super().__init__(n_leads_in, hidden, n_layers, n_out=12, skip_from_input=skip_from_input)


class WaveNetECG_E(_WaveNetCore):
    """Einthoven 版：输出 9 通道，派生 aVR/aVL/aVF。"""
    def __init__(self, n_leads_in, hidden=128, n_layers=12, skip_from_input=False):
        super().__init__(n_leads_in, hidden, n_layers, n_out=9, skip_from_input=skip_from_input)

    def forward(self, x):
        y9 = super().forward(x)
        I, II, III = y9[:, 0], y9[:, 1], y9[:, 2]
        aVR = -(I + II) / 2
        aVL = (I - III) / 2
        aVF = (II + III) / 2
        return torch.cat([I.unsqueeze(1), II.unsqueeze(1), III.unsqueeze(1),
                          aVR.unsqueeze(1), aVL.unsqueeze(1), aVF.unsqueeze(1),
                          y9[:, 3:]], dim=1)


# ─── Transformer ────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=2000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-3.5 / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerECG(nn.Module):
    """卷积下采样 → Transformer Encoder → 上采样，Einthoven 生理先验。

    输入 (B, C, L=5000) → 输出 (B, 12, L)。
    下采样 10 倍到 L/10=500 token，Transformer 处理后上采样回原长。
    """
    def __init__(self, n_leads_in, d_model=256, nhead=8, num_layers=6,
                 dim_feedforward=1024, hidden=128, downsample=10, dropout=0.1,
                 input_skip=False):
        super().__init__()
        self.n_leads_in = n_leads_in
        self.downsample = downsample
        self.hidden = hidden
        self.input_skip = input_skip

        # 前端：输入映射 + 下采样
        self.input_proj = nn.Conv1d(n_leads_in, hidden, 1)
        self.down_conv = nn.Conv1d(hidden, hidden, kernel_size=downsample * 2 + 1,
                                    stride=downsample, padding=downsample)

        # Transformer
        self.linear_in = nn.Linear(hidden, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.linear_out = nn.Linear(d_model, hidden)

        # 后端：上采样 + 输出 9 通道（Einthoven）
        self.up_conv = nn.ConvTranspose1d(hidden, hidden, kernel_size=downsample * 2,
                                           stride=downsample, padding=downsample // 2)
        self.output_proj = nn.Sequential(
            nn.ReLU(), nn.Conv1d(hidden, hidden, 1),
            nn.ReLU(), nn.Conv1d(hidden, 9, 1),
        )

    def forward(self, x):
        B, C, L = x.shape
        # 前端
        h = self.input_proj(x)                          # (B, hidden, L)
        h = self.down_conv(h)                            # (B, hidden, L/down)
        L_down = h.shape[2]
        h = h.transpose(1, 2)                            # (B, L_down, hidden)
        # Transformer
        h = self.linear_in(h)                            # (B, L_down, d_model)
        h = self.pos_enc(h)
        h = self.transformer(h)                          # (B, L_down, d_model)
        h = self.linear_out(h)                           # (B, L_down, hidden)
        h = h.transpose(1, 2)                            # (B, hidden, L_down)
        # 上采样
        h = self.up_conv(h)                              # (B, hidden, ~L)
        if h.shape[2] != L:
            h = F.interpolate(h, size=L, mode="linear", align_corners=False)
        # 输出 9 通道 + Einthoven 派生
        y9 = self.output_proj(h)                         # (B, 9, L)
        # 肢体导 skip：输入 I,II,III 直连输出（六导任务），降低幅度塌缩
        if self.input_skip and C >= 3:
            y9[:, 0] = y9[:, 0] + x[:, 0]               # I
            y9[:, 1] = y9[:, 1] + x[:, 1]               # II
            y9[:, 2] = y9[:, 2] + x[:, 2]               # III
        I, II, III = y9[:, 0], y9[:, 1], y9[:, 2]
        aVR = -(I + II) / 2
        aVL = (I - III) / 2
        aVF = (II + III) / 2
        return torch.cat([I.unsqueeze(1), II.unsqueeze(1), III.unsqueeze(1),
                          aVR.unsqueeze(1), aVL.unsqueeze(1), aVF.unsqueeze(1),
                          y9[:, 3:]], dim=1)



class VCGTransformer(nn.Module):
    """VCG瓶颈版 Transformer：输出3通道VCG，再用固定矩阵投影成12导。

    与 TransformerECG 的区别：
    1. 输出头从 9 通道改为 3 通道（VCG的X,Y,Z）
    2. 末尾接 VCGProjector 做物理投影，不再需要 Einthoven 派生
    3. 去掉 input_skip（投影矩阵自动保证肢体导一致性）
    """
    def __init__(self, n_leads_in, d_model=256, nhead=8, num_layers=6,
                 dim_feedforward=1024, hidden=128, downsample=10, dropout=0.1):
        super().__init__()
        self.n_leads_in = n_leads_in
        self.downsample = downsample
        self.hidden = hidden

        # 前端：输入映射 + 下采样
        self.input_proj = nn.Conv1d(n_leads_in, hidden, 1)
        self.down_conv = nn.Conv1d(hidden, hidden, kernel_size=downsample * 2 + 1,
                                    stride=downsample, padding=downsample)

        # Transformer
        self.linear_in = nn.Linear(hidden, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.linear_out = nn.Linear(d_model, hidden)

        # 后端：上采样 + 输出 3 通道（VCG）
        self.up_conv = nn.ConvTranspose1d(hidden, hidden, kernel_size=downsample * 2,
                                           stride=downsample, padding=downsample // 2)
        self.output_proj = nn.Sequential(
            nn.ReLU(), nn.Conv1d(hidden, hidden, 1),
            nn.ReLU(), nn.Conv1d(hidden, 3, 1),  # 3 = VCG的X,Y,Z
        )
        self.projector = VCGProjector()  # 固定投影层，不可学习

    def forward(self, x):
        B, C, L = x.shape
        # 前端
        h = self.input_proj(x)                          # (B, hidden, L)
        h = self.down_conv(h)                            # (B, hidden, L/down)
        h = h.transpose(1, 2)                            # (B, L_down, hidden)
        # Transformer
        h = self.linear_in(h)                            # (B, L_down, d_model)
        h = self.pos_enc(h)
        h = self.transformer(h)                          # (B, L_down, d_model)
        h = self.linear_out(h)                           # (B, L_down, hidden)
        h = h.transpose(1, 2)                            # (B, hidden, L_down)
        # 上采样
        h = self.up_conv(h)                              # (B, hidden, ~L)
        if h.shape[2] != L:
            h = F.interpolate(h, size=L, mode="linear", align_corners=False)
        # 输出 3 通道 VCG → 投影成 12 导
        vcg = self.output_proj(h)                        # (B, 3, L)
        return self.projector(vcg)                       # (B, 12, L)

# ─── 模型构建 ──────────────────────────────────────────────────────────────

def build_model(kind, n_leads_in, hidden=128, n_layers=12, skip_from_input=False,
                d_model=256, nhead=8, num_layers=6, downsample=10, n_dict=8):
    """kind: 'wavenet' | 'wavenet_e' | 'wavenet_se' | 'transformer'
             | 'vcg_wavenet_e' | 'vcg_transformer'
             | 'dyn_vcg_wavenet' | 'dyn_vcg_transformer'（动态投影，字典式）"""
    if kind == "wavenet":
        return WaveNetECG(n_leads_in, hidden, n_layers, skip_from_input=skip_from_input)
    if kind == "wavenet_e":
        return WaveNetECG_E(n_leads_in, hidden, n_layers, skip_from_input=False)
    if kind == "wavenet_se":
        return WaveNetECG_E(n_leads_in, hidden, n_layers, skip_from_input=True)
    if kind == "transformer":
        return TransformerECG(n_leads_in, d_model=d_model, nhead=nhead,
                              num_layers=num_layers, hidden=hidden, downsample=downsample,
                              input_skip=skip_from_input)
    if kind == "vcg_wavenet_e":
        return VCGWaveNetE(n_leads_in, hidden=hidden, n_layers=n_layers)
    if kind == "vcg_wavenet_er":
        return VCGWaveNetER(n_leads_in, hidden=hidden, n_layers=n_layers)
    if kind == "vcg_wavenet_er_tzcmap":
        return LeadMapVCGWaveNetER(n_leads_in, hidden=hidden, n_layers=n_layers)
    if kind == "vcg_transformer":
        return VCGTransformer(n_leads_in, d_model=d_model, nhead=nhead,
                              num_layers=num_layers, hidden=hidden, downsample=downsample)
    if kind == "dyn_vcg_wavenet":
        return DynamicVCGWaveNet(n_leads_in, hidden=hidden, n_layers=n_layers,
                                 n_dict=n_dict)
    if kind == "dyn_vcg_transformer":
        return DynamicVCGTransformer(n_leads_in, d_model=d_model, nhead=nhead,
                                     num_layers=num_layers, hidden=hidden,
                                     downsample=downsample, n_dict=n_dict)
    raise ValueError(kind)
def get_lead_direction_matrix():
    """12×3 导联方向矩阵（肢体行严格满足 Einthoven/Goldberger 恒等式）

    2026-10-03 修复：原 aVR/aVL/aVF 行 (-0.5,-0.866)/(0.5,-0.866)/(0,1) 违反
    aVR≡-(I+II)/2、aVL≡I-II/2、aVF≡II-I/2（真实数据精确满足，实测残差0.012%），
    导致真实肢体导(严格秩2)不在 A 的列空间 → 不可消除的肢体导系统误差。
    纯肢体往返天花板 0.9606 → 1.0000；12导联合往返 0.8690 → 0.8756。
    ⚠️ A 为 register_buffer 随权重保存：旧权重(vcg1)加载时会还原旧 A（本修复对旧权重无效），
    新训练自动携带新 A。
    """
    import torch
    A = torch.tensor([
  [ 1.0,    0.0,    0.0   ],   # I
  [ 0.5,    0.866,  0.0   ],   # II
  [-0.5,    0.866,  0.0   ],   # III = II - I
  [-0.75,  -0.433,  0.0   ],   # aVR = -(I+II)/2   （修复，原 -0.5,-0.866）
  [ 0.75,  -0.433,  0.0   ],   # aVL = I - II/2    （修复，原 0.5,-0.866）
  [ 0.0,    0.866,  0.0   ],   # aVF = II - I/2    （修复，原 0,1）
  [-0.3,   0.2,   -0.9   ],   # V1
  [ 0.0,   0.2,   -0.95  ],   # V2
  [ 0.3,   0.2,   -0.85  ],   # V3
  [ 0.6,   0.2,   -0.6   ],   # V4
  [ 0.85,  0.2,   -0.3   ],   # V5
  [ 0.95,  0.2,    0.0   ],   # V6
],dtype=torch.float32
)
    return A
import torch
import torch.nn as nn

class VCGProjector(nn.Module):
    def __init__(self):
        super().__init__()
        A = get_lead_direction_matrix()  # (12, 3)
        self.register_buffer("A", A)
    def forward(self, x):
        # x: (B, 3, L)
        # 输出: (B, 12, L)
        return self.A @ x  # (12, 3) @ (B, 3, L) -> (B, 12, L)
class VCGWaveNetE(nn.Module):
    """VCG瓶颈版 WaveNet-E：输出3通道VCG，再用固定矩阵投影成12导。
    
    与 WaveNetECG_E 的区别：
    1. 输出头从 9 通道改为 3 通道（VCG的X,Y,Z）
    2. 末尾接 VCGProjector 做物理投影
    3. 不再需要 Einthoven 派生（投影自动保证导联一致性）
    """
    def __init__(self, n_leads_in, hidden=128, n_layers=12):
        super().__init__()
        self.input_conv = nn.Conv1d(n_leads_in, hidden, 1)
        self.blocks = make_blocks(n_layers, hidden)
        # 关键改动：输出头从 9/12 通道 → 3 通道（VCG）
        self.output_conv = nn.Sequential(
            nn.ReLU(), nn.Conv1d(hidden, hidden, 1),
            nn.ReLU(), nn.Conv1d(hidden, 3, 1),  # 3 = VCG的X,Y,Z
        )
        self.projector = VCGProjector()  # 固定投影层，不可学习

    def forward(self, x):
        h = self.input_conv(x)
        skip_sum = 0
        for block in self.blocks:
            h, skip = block(h)
            skip_sum = skip_sum + skip
        vcg = self.output_conv(skip_sum)   # (B, 3, L) — VCG信号
        return self.projector(vcg)         # (B, 12, L) — 投影成12导


class VCGWaveNetER(nn.Module):
    """v15：VCGWaveNetE + 零初始化 MLP 残差头（固定 A 不动，输出级加性修正）

    output = A·v(t) + f_res(v(t))，f_res 为逐时刻 1×1 卷积 MLP（3→h→12），
    末层零初始化 → 初始行为 ≡ VCGWaveNetE（v14 权重加载后行为完全一致），
    训练只会向上偏离——下界无损结构。

    与 DynamicVCGWaveNet（动态投影，未启用）的区别：
      动态投影修改投影基本身（ΔB·v，限胸导行），其失败教训为
      "段级基偏移不可从波形推断"；残差头是逐时刻输出级修正（12 维自由、
      不乘 v、不限导联），学习空间正交于投影假设。
    文献依据：CinC 2025 级联（LS→MLP→RNN）中 MLP 非线性残差贡献主要增益
    （+2.52dB / 共 +2.61dB），RNN 时序残差仅 +0.09dB → 纯 MLP 足矣。
    主干 state_dict 键名与 VCGWaveNetE 完全一致 → strict=False 可加载
    v14 权重，res.* 键保持零初始化。
    """
    def __init__(self, n_leads_in, hidden=128, n_layers=12, res_hidden=32):
        super().__init__()
        self.input_conv = nn.Conv1d(n_leads_in, hidden, 1)
        self.blocks = make_blocks(n_layers, hidden)
        self.output_conv = nn.Sequential(
            nn.ReLU(), nn.Conv1d(hidden, hidden, 1),
            nn.ReLU(), nn.Conv1d(hidden, 3, 1),  # VCG 的 X,Y,Z
        )
        self.projector = VCGProjector()           # 固定物理投影（不参与梯度）
        # 残差头：逐时刻 MLP（1×1 conv 保持序列结构），末层零初始化
        self.res = nn.Sequential(
            nn.Conv1d(3, res_hidden, 1), nn.GELU(),
            nn.Conv1d(res_hidden, 12, 1),
        )
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)

    def forward(self, x):
        h = self.input_conv(x)
        skip_sum = 0
        for block in self.blocks:
            h, skip = block(h)
            skip_sum = skip_sum + skip
        vcg = self.output_conv(skip_sum)          # (B, 3, L)
        return self.projector(vcg) + self.res(vcg)  # (B, 12, L)


class LeadMap(nn.Module):
    """可学习通道投影：out = x + MLP(x)，MLP 末层零初始化 → 初始 ≡ 恒等。

    体脂秤六导（脚底阻抗投影）→ 肢体导语义的域适配头（tzcmap/tzchot 训练）。
    6→16→6 逐时刻 1×1 卷积（保持序列结构）。
    """

    def __init__(self, n_in=6, hidden=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv1d(n_in, hidden, 1), nn.GELU(),
            nn.Conv1d(hidden, n_in, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        return x + self.mlp(x)


class LeadMapVCGWaveNetER(nn.Module):
    """φ + VCGWaveNetER：体脂秤六导映射头 + 六导生成主干（res6 权重）。

    训练见 research_mamba/train_tzc_map.py（tzchot = 热启动全微调）。
    """

    def __init__(self, n_leads_in, hidden=128, n_layers=12, res_hidden=32):
        super().__init__()
        self.map = LeadMap(n_in=n_leads_in)
        self.trunk = VCGWaveNetER(n_leads_in, hidden=hidden,
                                  n_layers=n_layers, res_hidden=res_hidden)

    def forward(self, x):
        return self.trunk(self.map(x))


class DynamicVCGWaveNet(nn.Module):
    """动态投影 VCG（字典式）—— A/B 合并方案的实现。

    动机（2026-09-28 诊断实验）：
      - 每段 SVD rank-3 重建上限 0.9562 vs 固定 A 往返上限 0.8690
        → 12 导内在维数=3 印证 VCG 思路，但「每段的投影基不同」还有 +0.09 空间
      - 逐人拟合 A_i 崩溃（v̂ 与固定 A 耦合共适应）→ 不能事后个性化，
        必须在训练中端到端学「段级基偏移」
      - D3 LOO R²=-2.2 → 个体 A 差异不可从输入统计量线性推断，
        但深度模型可能从波形本身推断（交给网络学）

    设计：
      1. 骨干（WaveNet 块）输出 3 通道 v(t)（与 VCGWaveNetE 相同）
      2. 字典式动态投影：ΔB = Σ_k c_k·D_k
         - D_k: K 个 (6,3) 基模式（只作用胸导行 6~11！肢体导行保持固定 A，
           因为肢体导是输入已知量，当前方案肢体 CC 0.4748 已验证，不破坏）
         - c_k: 每段的 K 维系数，由骨干特征全局池化 + MLP 预测，tanh 限幅
      3. 输出：肢体导 = A_limb·v̂（固定）；胸导 = (A_chest + ΔB)·v̂（动态）
      4. 初始化：字典 N(0, 0.02)、系数头正常 → 初始 ΔB≈小随机 ≈ 0
         → 初始行为≈当前交付方案，训练只会向上

    参数量与 VCGWaveNetE 几乎相同（只多 K×6×3 + 系数头）。
    """
    def __init__(self, n_leads_in, hidden=128, n_layers=12, n_dict=8):
        super().__init__()
        self.n_dict = n_dict
        self.input_conv = nn.Conv1d(n_leads_in, hidden, 1)
        self.blocks = make_blocks(n_layers, hidden)
        self.output_conv = nn.Sequential(
            nn.ReLU(), nn.Conv1d(hidden, hidden, 1),
            nn.ReLU(), nn.Conv1d(hidden, 3, 1),   # v(t): (B, 3, L)
        )
        # 字典：K 个 (6,3) 胸导基偏移模式
        self.dyn_dict = nn.Parameter(torch.randn(n_dict, 6, 3) * 0.02)
        # 系数头：骨干特征全局池化 → MLP → K 维系数（tanh 限幅，防发散）
        self.coef_fc = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_dict), nn.Tanh(),
        )
        self.projector = VCGProjector()  # 固定 A（含肢体+胸导行）

    def forward(self, x):
        h = self.input_conv(x)
        skip_sum = 0
        for block in self.blocks:
            h, skip = block(h)
            skip_sum = skip_sum + skip
        v = self.output_conv(skip_sum)                    # (B, 3, L)
        c = self.coef_fc(skip_sum.mean(dim=2))            # (B, K)
        dB = torch.einsum("bk,kcd->bcd", c, self.dyn_dict)  # (B, 6, 3) 胸导偏移
        A = self.projector.A                              # (12, 3)
        # 肢体导（固定投影）
        y_limb = torch.einsum("cd,bdl->bcl", A[:6], v)    # (B, 6, L)
        # 胸导（动态投影）
        A_chest = A[6:].unsqueeze(0) + dB                 # (B, 6, 3)
        y_chest = torch.einsum("bcd,bdl->bcl", A_chest, v)  # (B, 6, L)
        return torch.cat([y_limb, y_chest], dim=1)        # (B, 12, L)


class DynamicVCGTransformer(nn.Module):
    """动态投影 VCG · Transformer 骨干。设计同 DynamicVCGWaveNet，骨干换为
    卷积下采样 + Transformer Encoder + 上采样（与 VCGTransformer 一致）。"""
    def __init__(self, n_leads_in, d_model=256, nhead=8, num_layers=6,
                 dim_feedforward=1024, hidden=128, downsample=10, dropout=0.1,
                 n_dict=8):
        super().__init__()
        self.n_leads_in = n_leads_in
        self.downsample = downsample
        self.hidden = hidden
        self.input_proj = nn.Conv1d(n_leads_in, hidden, 1)
        self.down_conv = nn.Conv1d(hidden, hidden, kernel_size=downsample * 2 + 1,
                                    stride=downsample, padding=downsample)
        self.linear_in = nn.Linear(hidden, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.linear_out = nn.Linear(d_model, hidden)
        self.up_conv = nn.ConvTranspose1d(hidden, hidden, kernel_size=downsample * 2,
                                           stride=downsample, padding=downsample // 2)
        self.output_proj = nn.Sequential(
            nn.ReLU(), nn.Conv1d(hidden, hidden, 1),
            nn.ReLU(), nn.Conv1d(hidden, 3, 1),           # v(t)
        )
        self.dyn_dict = nn.Parameter(torch.randn(n_dict, 6, 3) * 0.02)
        self.coef_fc = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_dict), nn.Tanh(),
        )
        self.projector = VCGProjector()

    def forward(self, x):
        B, C, L = x.shape
        h = self.input_proj(x)
        h = self.down_conv(h)
        h = h.transpose(1, 2)
        h = self.linear_in(h)
        h = self.pos_enc(h)
        h = self.transformer(h)
        h = self.linear_out(h)
        h = h.transpose(1, 2)
        h = self.up_conv(h)
        if h.shape[2] != L:
            h = F.interpolate(h, size=L, mode="linear", align_corners=False)
        v = self.output_proj(h)                           # (B, 3, L)
        # 系数从「上采样后特征」的全局池化预测（与 WaveNet 版对齐）
        c = self.coef_fc(h.mean(dim=2))                   # (B, K)
        dB = torch.einsum("bk,kcd->bcd", c, self.dyn_dict)
        A = self.projector.A
        y_limb = torch.einsum("cd,bdl->bcl", A[:6], v)
        A_chest = A[6:].unsqueeze(0) + dB
        y_chest = torch.einsum("bcd,bdl->bcl", A_chest, v)
        return torch.cat([y_limb, y_chest], dim=1)

