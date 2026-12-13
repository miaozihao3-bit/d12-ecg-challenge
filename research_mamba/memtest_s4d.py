# -*- coding: utf-8 -*-
"""memtest_s4d.py — S4D@60000 显存峰值预检（顾问建议：投入 3h 训练前先测）。

8GB 显存约束下：batch=2 × d=128 × 12 层 × FFT n=131072 是否装得下。
输出：峰值显存 + 是否安全（留 1GB 余量给 Adam 状态与 backward）。
"""
import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(os.path.dirname(HERE), "submission")
sys.path.insert(0, SUB)
from s4d import VCGS4D

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "无 GPU，显存测试无意义"

for L, B in ((20000, 4), (60000, 2)):
    torch.cuda.reset_peak_memory_stats()
    m = VCGS4D(1, d=128, n_layers=12).to(device)
    x = torch.randn(B, 1, L, device=device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4)   # 含 optimizer 状态更真实
    with torch.autocast("cuda"):
        y = m(x)
        loss = (y - torch.randn_like(y)).pow(2).mean()
    loss.backward()
    opt.step()
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"L={L:6d} batch={B} | 前向+反向+opt 峰值显存 {peak:.2f} GB "
          f"| 8GB 余量 {8 - peak:.2f} GB {'✓安全' if peak < 7.0 else '✗超预算'}")
    del m, x, y, loss, opt
    torch.cuda.empty_cache()
