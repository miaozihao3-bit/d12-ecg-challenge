"""gpu_probe.py — 60s 纯 matmul 探针：区分「硬件级 GPU 崩溃」vs「脚本内存/算子路径触发崩溃」。

用法：python gpu_probe.py
若在 60s 内蓝屏/死机 → GPU 硬件级不稳定（当前不可用于训练）。
若跑完打印 OK → GPU 基础计算正常，崩溃源在特定脚本路径（大物化/FFT/内存压力）。
零数据加载、零大内存物化、纯逐元素+矩阵乘。
"""
import torch, time, sys

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[probe] device={dev}", flush=True)
if dev.type != "cuda":
    print("FAIL: no GPU"); sys.exit(1)

a = torch.randn(512, 512, device=dev)
b = torch.randn(512, 512, device=dev)
t0 = time.time()
i = 0
# 60s 纯 matmul 循环，每迭代显式 sync
try:
    while time.time() - t0 < 60:
        c = a @ b
        torch.cuda.synchronize()
        i += 1
        if i % 200 == 0:
            print(f"[probe] iter={i} t={time.time()-t0:.0f}s c.mean={c.mean().item():.4f}", flush=True)
    print(f"OK: 60s matmul completed ({i} iters), GPU 基础计算稳定", flush=True)
except Exception as e:
    print(f"ERR: {e}", flush=True); sys.exit(2)