"""models_mimo.py —— MIMO-Net 改进版（多输入多输出 + 跨导联注意力）

参考 MIMO-Net (MDPI 2026) 的核心思想：
1. 共享编码器提取多尺度特征
2. 每个输出导联有独立的可学习查询向量（learnable query）
3. 跨导联注意力：每个查询从编码器特征中选择性提取该导联的专属信息
4. 分组解码器：6 肢体导独立 + 6 胸导共享（和 v3b 一致）

与 v3b 的区别：
- 瓶颈层加入 12 个导联查询向量 + cross-attention
- 每个解码器输入是该导联专属的注意力增强特征
- 参数量几乎不变（仅增加 12*hidden 查询向量）

输出顺序：I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LeadCrossAttention(nn.Module):
    """跨导联注意力：每个输出导联用独立查询向量，从编码器特征中提取专属信息。

    Args:
        hidden: 编码器特征通道数
        n_leads_out: 输出导联数（12）
    """
    def __init__(self, hidden, n_leads_out=12):
        super().__init__()
        self.hidden = hidden
        self.n_leads_out = n_leads_out
        # 12 个可学习的导联查询向量
        self.queries = nn.Parameter(torch.randn(n_leads_out, hidden) * 0.02)
        # 注意力输出投影（可选，简化版不用）
        self.out_proj = nn.Conv1d(hidden * 2, hidden, kernel_size=1)

    def forward(self, h):
        """
        Args:
            h: 编码器瓶颈特征 (B, hidden, L)
        Returns:
            lead_features: 每个导联的专属特征 (B, n_leads_out, hidden, L)
        """
        B, C, L = h.shape
        # h 转置为 (B, L, C) 用于 attention
        h_t = h.transpose(1, 2)  # (B, L, C)

        lead_features = []
        for i in range(self.n_leads_out):
            q = self.queries[i]  # (C,)
            # 计算查询和编码器特征的相似度 (B, L)
            scores = torch.matmul(h_t, q) / (self.hidden ** 0.5)  # (B, L)
            attn = F.softmax(scores, dim=-1)  # (B, L)
            # 加权求和得到 context (B, C)
            context = torch.matmul(attn.unsqueeze(1), h_t).squeeze(1)  # (B, C)
            # 广播到时间维 (B, C, L)
            context_expanded = context.unsqueeze(-1).expand(-1, -1, L)  # (B, C, L)
            # 拼接原始特征和 context (B, 2C, L)
            combined = torch.cat([h, context_expanded], dim=1)
            # 投影回 hidden (B, C, L)
            feat = self.out_proj(combined)
            lead_features.append(feat)

        # 堆叠为 (B, n_leads_out, C, L)
        return torch.stack(lead_features, dim=1)


class MIMONet(nn.Module):
    """MIMO-Net: 共享编码器 + 跨导联注意力 + 分组解码器"""

    def __init__(self, n_leads_in, hidden=128, dropout=0.2):
        super().__init__()
        self.n_leads_in = n_leads_in

        # ---- 共享编码器（和 v3b 相同）----
        self.enc1 = nn.Sequential(
            nn.Conv1d(n_leads_in, 32, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.enc2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.enc3 = nn.Sequential(
            nn.Conv1d(64, hidden, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.dropout_h = nn.Dropout(dropout)

        # ---- 跨导联注意力 ----
        self.lead_attn = LeadCrossAttention(hidden, n_leads_out=12)

        # ---- 6 个肢体导独立解码器 ----
        self.limb_decoders = nn.ModuleList()
        for _ in range(6):
            self.limb_decoders.append(nn.ModuleDict({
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
                'd3': nn.ConvTranspose1d(64, 1, kernel_size=4, stride=2, padding=1),
            }))

        # ---- 1 个胸导共享解码器（输出 6 通道）----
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
        })

    def forward(self, x):
        # x: (B, n_leads_in, 5000)
        # ---- 编码器 ----
        e1 = self.enc1(x)   # (B, 32, 2500)
        e2 = self.enc2(e1)  # (B, 64, 1250)
        h = self.enc3(e2)   # (B, hidden, 625)
        h = self.dropout_h(h)

        # ---- 跨导联注意力：得到 12 个导联的专属特征 ----
        lead_feats = self.lead_attn(h)  # (B, 12, hidden, 625)

        # ---- 肢体导：6 个独立解码器，用各自的专属特征 ----
        limb_outs = []
        for i, dec in enumerate(self.limb_decoders):
            h_i = lead_feats[:, i, :, :]  # (B, hidden, 625)
            d1 = dec['d1'](h_i)
            d1_cat = torch.cat([d1, e2], dim=1)
            d2 = dec['d2'](d1_cat)
            d2_cat = torch.cat([d2, e1], dim=1)
            d3 = dec['d3'](d2_cat)
            limb_outs.append(d3)
        limb_out = torch.cat(limb_outs, dim=1)  # (B, 6, 5000)

        # ---- 胸导：共享解码器，用 6 个胸导特征的平均 ----
        # 胸导索引 6-11，取平均作为共享特征
        chest_feat = lead_feats[:, 6:, :, :].mean(dim=1)  # (B, hidden, 625)
        d1 = self.chest_decoder['d1'](chest_feat)
        d1_cat = torch.cat([d1, e2], dim=1)
        d2 = self.chest_decoder['d2'](d1_cat)
        d2_cat = torch.cat([d2, e1], dim=1)
        chest_out = self.chest_decoder['d3'](d2_cat)  # (B, 6, 5000)

        return torch.cat([limb_out, chest_out], dim=1)  # (B, 12, 5000)


if __name__ == "__main__":
    model = MIMONet(n_leads_in=6)
    x = torch.randn(2, 6, 5000)
    y = model(x)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MIMO-Net 输入: {x.shape}, 输出: {y.shape}, 参数量: {n_params:,}")
