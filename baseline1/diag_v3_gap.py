"""diag_v3_gap.py — 三种 CC 口径对比（V2 / V3 / V5）

口径 1 逐段后平均：每段算 CC，再取平均
口径 2 合并口径：  所有段 ravel() 拼成一条长波形，算一个 CC
口径 3 加权平均：  按 a 的符号分两组，加权合回

数学事实：
  口径 3 ≡ 口径 1（同一个平均值拆成两组再加权，恒等变形）
  口径 2 会把「段间基线/尺度不一致」并进整体方差，通常明显低于 1

运行：E:/Users/miao/anaconda3/python.exe diag_v3_gap.py
"""
import numpy as np

from calibrate import fit_affine
from my_cc import my_cc
import os, sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # Windows 上 torch 的常见坑，先预防
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")
from loader import load_val_set, load_trained_model, predict, LEAD_NAMES

X_val, Y_val, _ = load_val_set()       # 加载验证集（X 输入 / Y 真值）
model, device = load_trained_model()   # 加载训练好的模型
yp = predict(model, X_val, device)     # 推理：模型对验证集的预测

LEADS = [7, 8, 10,6,9,11]          # V2=7, V3=8, V5=10

print(f"{'导联':6s} {'逐段平均':>10s} {'合并口径':>10s} {'加权平均':>10s} {'差值(逐段-合并)':>16s} {'段数':>6s}")
print("-" * 68)
print(f"  输入std={np.std(X_val[:, 0]):.1f}") 
for j in LEADS:
    name = LEAD_NAMES[j]
    print(name, "预测std:", np.std(yp[:, j]), "真值std:", np.std(Y_val[:, j]))
    seg = np.array([my_cc(yp[i, j], Y_val[i, j]) for i in range(len(X_val))])
    seg_mean = seg.mean()
    merged = my_cc(yp[:, j].ravel(), Y_val[:, j].ravel())
    
    # 口径 3：按 a 的符号分组，加权合回（数学上 ≡ 口径 1）
    s1 = s2 = 0.0
    n1 = n2 = 0
    for i in range(len(X_val)):
        a, b = fit_affine(yp[i, j], Y_val[i, j])
        if a > 0:
            n1 += 1
            s1 += seg[i]
        else:
            n2 += 1
            s2 += seg[i]
    weighted = (s1 + s2) / (n1 + n2)

    print(f"{name:6s} {seg_mean:10.4f} {merged:10.4f} {weighted:10.4f} "
          f"{seg_mean - merged:16.4f} {n1 + n2:6d}   "
          f"预测std={np.std(yp[:, j]):8.1f} 真值std={np.std(Y_val[:, j]):8.1f} "
          f"比值={np.std(yp[:, j]) / np.std(Y_val[:, j]):.3f}")
