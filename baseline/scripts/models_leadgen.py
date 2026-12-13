"""models_leadgen.py —— ECG Lead Generator 迁移版（4层U-Net + ResBlk + FiLM条件）

基于 https://github.com/rishsoraganvi/ecg-lead-generator 的预训练权重迁移。
原模型：7导(I,II,III,aVR,aVL,aVF,V1) → 5导(V2-V6)，CLIP-ViT条件，1370万参数。
迁移版：6导(I,II,III,aVR,aVL,aVF) → 12导，可学习条件向量，输入层取前6通道权重。

架构（从预训练权重key推断）：
- 编码器 e1-e4: ResBlk(InstanceNorm+Conv+InstanceNorm+FiLM+Conv+skip) + 下采样 d1-d4(Conv1d k4 s2)
- 瓶颈 m1-m2: ResBlk
- 解码器 r1-r4: 上采样 u1-u4(ConvTranspose1d k4 s2) + concat skip + ResBlk
- 输出 out: InstanceNorm + Conv1d k1
- FiLM条件: 可学习256-d向量 → film.scale/shift (Linear 256→channels)
- 长度匹配: 上采样后用F.interpolate对齐skip连接长度（支持任意输入长度）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlk(nn.Module):
    """残差块 + FiLM条件调制。
    权重命名匹配预训练：body.0/2/4/6, skip, film.scale, film.shift
    """
    def __init__(self, in_ch, out_ch, cond_dim=256):
        super().__init__()
        self.body = nn.ModuleList([
            nn.InstanceNorm1d(in_ch),           # 0
            nn.ReLU(),                            # 1
            nn.Conv1d(in_ch, out_ch, 3, padding=1),  # 2
            nn.ReLU(),                            # 3
            nn.InstanceNorm1d(out_ch),          # 4
            nn.ReLU(),                            # 5
            nn.Conv1d(out_ch, out_ch, 3, padding=1),  # 6
        ])
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.film = nn.ModuleDict({
            'scale': nn.Linear(cond_dim, out_ch),
            'shift': nn.Linear(cond_dim, out_ch),
        })

    def forward(self, x, cond):
        """x: (B, C_in, L), cond: (B, cond_dim)"""
        residual = self.skip(x)
        h = self.body[0](x)   # InstanceNorm
        h = self.body[1](h)   # ReLU
        h = self.body[2](h)   # Conv
        h = self.body[3](h)   # ReLU
        h = self.body[4](h)   # InstanceNorm
        # FiLM 调制
        scale = self.film['scale'](cond).unsqueeze(-1)  # (B, out_ch, 1)
        shift = self.film['shift'](cond).unsqueeze(-1)
        h = scale * h + shift
        h = self.body[5](h)   # ReLU
        h = self.body[6](h)   # Conv
        h = h + residual
        h = F.relu(h)
        return h


class LeadGenerator(nn.Module):
    """ECG Lead Generator 迁移版：6导→12导，4层U-Net + ResBlk + FiLM。"""

    def __init__(self, n_in=6, n_out=12, base_ch=64, cond_dim=256):
        super().__init__()
        self.n_in = n_in
        self.n_out = n_out
        self.cond_dim = cond_dim

        # 可学习条件向量（替代原CLIP embedding，初始化为零→FiLM初始恒等映射）
        self.cond_vector = nn.Parameter(torch.zeros(cond_dim))

        ch = base_ch  # 64

        # ---- 编码器 e1-e4 ----
        self.e1 = ResBlk(n_in, ch, cond_dim)       # 7→64 (预训练), 6→64 (迁移)
        self.e2 = ResBlk(ch, ch * 2, cond_dim)     # 64→128
        self.e3 = ResBlk(ch * 2, ch * 4, cond_dim)  # 128→256
        self.e4 = ResBlk(ch * 4, ch * 8, cond_dim)  # 256→512

        # ---- 下采样 d1-d4 (Conv1d k4 s2 p1) ----
        self.d1 = nn.Conv1d(ch, ch, 4, stride=2, padding=1)
        self.d2 = nn.Conv1d(ch * 2, ch * 2, 4, stride=2, padding=1)
        self.d3 = nn.Conv1d(ch * 4, ch * 4, 4, stride=2, padding=1)
        self.d4 = nn.Conv1d(ch * 8, ch * 8, 4, stride=2, padding=1)

        # ---- 瓶颈 m1-m2 ----
        self.m1 = ResBlk(ch * 8, ch * 8, cond_dim)  # 512→512
        self.m2 = ResBlk(ch * 8, ch * 8, cond_dim)  # 512→512

        # ---- 上采样 u1-u4 (ConvTranspose1d k4 s2 p1) ----
        self.u4 = nn.ConvTranspose1d(ch * 8, ch * 8, 4, stride=2, padding=1)
        self.u3 = nn.ConvTranspose1d(ch * 8, ch * 4, 4, stride=2, padding=1)
        self.u2 = nn.ConvTranspose1d(ch * 4, ch * 2, 4, stride=2, padding=1)
        self.u1 = nn.ConvTranspose1d(ch * 2, ch, 4, stride=2, padding=1)

        # ---- 解码器 r1-r4 (输入=上采样+skip concat) ----
        self.r4 = ResBlk(ch * 8 + ch * 8, ch * 8, cond_dim)  # 1024→512
        self.r3 = ResBlk(ch * 4 + ch * 4, ch * 4, cond_dim)  # 512→256
        self.r2 = ResBlk(ch * 2 + ch * 2, ch * 2, cond_dim)  # 256→128
        self.r1 = ResBlk(ch + ch, ch, cond_dim)                # 128→64

        # ---- 输出头 ----
        self.out = nn.Sequential(
            nn.InstanceNorm1d(ch),   # 0
            nn.ReLU(),                # 1
            nn.Conv1d(ch, n_out, 1), # 2
        )

    def _up_and_cat(self, up_layer, x, skip):
        """上采样后用F.interpolate对齐长度，再concat skip。"""
        x = up_layer(x)
        if x.shape[-1] != skip.shape[-1]:
            x = F.interpolate(x, size=skip.shape[-1], mode='linear', align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward(self, x):
        """x: (B, n_in, L) → (B, n_out, L)"""
        B = x.shape[0]
        cond = self.cond_vector.unsqueeze(0).expand(B, -1)  # (B, 256)

        # 编码器
        e1 = self.e1(x, cond)    # (B, 64, L)
        e2 = self.e2(self.d1(e1), cond)   # (B, 128, L/2)
        e3 = self.e3(self.d2(e2), cond)   # (B, 256, L/4)
        e4 = self.e4(self.d3(e3), cond)   # (B, 512, L/8)
        h = self.d4(e4)                     # (B, 512, L/16)

        # 瓶颈
        h = self.m1(h, cond)
        h = self.m2(h, cond)

        # 解码器
        h = self.r4(self._up_and_cat(self.u4, h, e4), cond)  # (B, 512, L/8)
        h = self.r3(self._up_and_cat(self.u3, h, e3), cond)  # (B, 256, L/4)
        h = self.r2(self._up_and_cat(self.u2, h, e2), cond)  # (B, 128, L/2)
        h = self.r1(self._up_and_cat(self.u1, h, e1), cond)  # (B, 64, L)

        # 输出
        out = self.out(h)  # (B, n_out, L)
        return out


def load_pretrained_leadgen(n_in=6, n_out=12, weights_path=None):
    """加载预训练权重并迁移到6→12导版本。
    - 输入层：取预训练7通道的前6通道（I,II,III,aVR,aVL,aVF）
    - 输出层：预训练V2-V6(5导)权重放到输出索引7-11，其余7导随机初始化
    - FiLM条件：丢弃原cproj，用可学习向量替代
    - 其余层：直接加载
    """
    from safetensors.torch import load_file

    model = LeadGenerator(n_in=n_in, n_out=n_out)

    if weights_path is None:
        return model

    state = load_file(weights_path)
    model_state = model.state_dict()

    # key 映射：预训练命名 → 模型命名
    key_map = {}
    for i in range(1, 5):
        key_map[f'd{i}.p.weight'] = f'd{i}.weight'
        key_map[f'd{i}.p.bias'] = f'd{i}.bias'
        key_map[f'u{i}.u.weight'] = f'u{i}.weight'
        key_map[f'u{i}.u.bias'] = f'u{i}.bias'

    loaded = 0
    skipped = []
    for k, v in state.items():
        # 应用 key 映射
        k_mapped = key_map.get(k, k)

        if k_mapped.startswith('cproj.'):
            skipped.append(k)  # 丢弃CLIP投影层
            continue

        if k_mapped not in model_state:
            skipped.append(k)
            continue

        if model_state[k_mapped].shape == v.shape:
            model_state[k_mapped].copy_(v)
            loaded += 1
        elif k_mapped == 'e1.body.2.weight':
            # Conv1d(7,64,3) → Conv1d(n_in,64,3): 取前n_in输入通道
            n_in_target = model_state[k_mapped].shape[1]
            model_state[k_mapped].copy_(v[:, :n_in_target, :])
            loaded += 1
        elif k_mapped == 'e1.skip.weight':
            # Conv1d(7,64,1) → Conv1d(n_in,64,1): 取前n_in输入通道
            n_in_target = model_state[k_mapped].shape[1]
            model_state[k_mapped].copy_(v[:, :n_in_target, :])
            loaded += 1
        elif k_mapped == 'e1.body.0.weight' or k_mapped == 'e1.body.0.bias':
            # InstanceNorm1d(7) → InstanceNorm1d(n_in): 取前n_in通道
            n_in_target = model_state[k_mapped].shape[0]
            model_state[k_mapped].copy_(v[:n_in_target])
            loaded += 1
        elif k_mapped == 'out.2.weight':
            # Conv1d(64,5,1) → Conv1d(64,12,1): 预训练V2-V6放到索引7-11
            model_state[k_mapped][7:12].copy_(v)  # V2-V6 → 输出索引7-11
            # 索引0-6 (I,II,III,aVR,aVL,aVF,V1) 保持随机初始化
            loaded += 1
        elif k_mapped == 'out.2.bias':
            # Conv1d(64,5,1) bias: 预训练V2-V6放到索引7-11
            model_state[k_mapped][7:12].copy_(v)
            loaded += 1
        else:
            skipped.append(f"{k} (shape mismatch: {v.shape} vs {model_state[k_mapped].shape})")

    model.load_state_dict(model_state)
    print(f"预训练权重迁移完成: 加载 {loaded} 个张量, 跳过 {len(skipped)} 个")
    if skipped:
        print(f"跳过的键: {skipped[:10]}{'...' if len(skipped) > 10 else ''}")
    return model
