"""验证 LeadGenerator 迁移模型"""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(__file__))
from models_leadgen import LeadGenerator, load_pretrained_leadgen

weights_path = r"D:\obsidian\obsidian\竞赛\ecg_lead_gen_weights\model.safetensors"

# 1. 创建模型并加载预训练权重
model = load_pretrained_leadgen(n_in=6, n_out=12, weights_path=weights_path)
model.eval()

# 2. 参数量
n_params = sum(p.numel() for p in model.parameters())
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"总参数量: {n_params:,} ({n_params/1e6:.2f}M)")
print(f"可训练参数量: {n_trainable:,}")

# 3. 前向传播测试（6导 5000点）
x = torch.randn(2, 6, 5000)
with torch.no_grad():
    y = model(x)
print(f"输入形状: {x.shape}")
print(f"输出形状: {y.shape}")
assert y.shape == (2, 12, 5000), f"输出形状错误: {y.shape}"
print("前向传播验证通过 ✓")

# 4. 测试2500点输入（原模型长度）
x2 = torch.randn(2, 6, 2500)
with torch.no_grad():
    y2 = model(x2)
print(f"2500点输入 → 输出形状: {y2.shape}")
assert y2.shape == (2, 12, 2500)
print("任意长度输入验证通过 ✓")

print("\n所有验证通过！")
