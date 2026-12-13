"""分析 ECG Lead Generator 权重结构"""
import json
import os

weights_dir = r"D:\obsidian\obsidian\竞赛\ecg_lead_gen_weights"

# 1. 查看 config
with open(os.path.join(weights_dir, "config.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)
print("=== config.json ===")
print(json.dumps(cfg, indent=2))

# 2. 加载 safetensors 权重，查看 key 和形状
try:
    from safetensors.torch import load_file
    state = load_file(os.path.join(weights_dir, "model.safetensors"))
    print(f"\n=== 权重 keys（共 {len(state)} 个）===")
    for k, v in sorted(state.items()):
        print(f"  {k}: {tuple(v.shape)}")
except ImportError:
    print("\nsafetensors 未安装，尝试用 torch 加载...")
    import torch
    state = torch.load(os.path.join(weights_dir, "model.safetensors"), map_location="cpu")
    print(f"=== 权重 keys（共 {len(state)} 个）===")
    for k, v in sorted(state.items()):
        print(f"  {k}: {tuple(v.shape)}")

# 3. 统计参数量
total_params = sum(v.numel() for v in state.values())
print(f"\n总参数量: {total_params:,} ({total_params/1e6:.2f}M)")
