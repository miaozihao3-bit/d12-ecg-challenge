import numpy

from calibrate import fit_affine
from my_cc import my_cc
import os, sys
import numpy as np   
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # Windows 上 torch 的常见坑，先预防
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loader import load_val_set, load_trained_model, predict

X_val, Y_val, _ = load_val_set()       # 加载验证集（X 输入 / Y 真值）
model, device = load_trained_model()   # 加载训练好的模型
yp = predict(model, X_val, device)     # 推理：模型对验证集的预测


fen1=[]
fen2=[]
cc1=[[] for i in range(12)]
cc2=[[] for i in range(12)]
for i in range(len(Y_val)):
    for j in range(12):

        p=yp[i, j]
        t=Y_val[i, j]
        a, b = fit_affine(p, t)
        cc=my_cc(p,t)
        if a>0:
            cc1[j].append(cc)
        else:
            cc2[j].append(cc)

print("cc1:",[np.mean(cc1[j]) if cc1[j] else 0 for j in range(12)])
print("cc2:",[np.mean(cc2[j]) if cc2[j] else 0 for j in range(12)])
print("|cc1|:",[np.mean(np.abs(cc1[j])) if cc1[j] else 0 for j in range(12)])
print("|cc2|:",[np.mean(np.abs(cc2[j])) if cc2[j] else 0 for j in range(12)])
for j in range(12):
    fen1.append(0)
    fen2.append(0)
    c1=numpy.array(cc1[j])
    c2=numpy.array(cc2[j])
    for i in range(len(c2)):
        if abs(c2[i])>0.3:
            fen1[j]+=1
    for i in range(len(c1)):
        if abs(c1[i])>0.3:
            fen2[j]+=1

print("fen1:", fen1)
print("fen2:", fen2)
