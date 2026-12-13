import numpy as np
import os, sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # Windows 上 torch 的常见坑，先预防
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import load_val_set, load_trained_model, predict

X_val, Y_val, _ = load_val_set()       # 加载验证集（X 输入 / Y 真值）
model, device = load_trained_model()   # 加载训练好的模型
yp = predict(model, X_val, device)     # 推理：模型对验证集的预测

def fit_affine(p,t):
    p_mean=p.mean()
    t_mean=t.mean()
    p_err=p-p_mean
    t_err=t-t_mean
    a=(p_err*t_err).sum()/(p_err**2).sum()
    b=t_mean-a*p_mean
    return a, b


