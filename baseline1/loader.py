"""loader.py — 通用脚手架：加载验证集 + 加载模型 + 前向推理

【说明】这三件事属于「通用框架」，不是你的学习红线，所以由我提供。
        你要自己写的是：幅值怎么定义、相关系数怎么算、诊断怎么分组统计。

【为什么可以放心用】接口约定都写在这里了，包括最容易搞错的单位换算。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

# ---- 路径 ----
HERE = os.path.dirname(os.path.abspath(__file__))
SUBMISSION = os.path.abspath(os.path.join(HERE, "..", "submission"))
sys.path.insert(0, SUBMISSION)

from models import build_model, LEAD_NAMES      # noqa: E402

DATA_NPZ = os.path.join(SUBMISSION, "data", "d6_d12.npz")
WEIGHT = os.path.join(SUBMISSION, "weights", "wavenet_se_six2twelve_v3_0.pt")

INPUT_SCALE = 1000.0     # 训练时 µV → mV（除以 1000）；推理时同样要除
VAL_SEED = 42            # 划分随机种子，必须与训练时一致，否则验证集对不上


# ======================================================================
# 1. 加载验证集
# ======================================================================
def load_val_set(val_frac: float = 0.2, seed: int = VAL_SEED):
    """返回 (X_val, Y_val, val_sids)。

    X_val : (N, 6, 5000)  六导输入，单位 µV
    Y_val : (N, 12, 5000) 12导标签（真值），单位 µV
    val_sids : (N,) 每段属于哪个被试，便于你按被试分析

    ⚠️ 关键：为什么必须「按被试」划分而不是随机分段？
       同一被试的段来自同一颗心脏、同一次采集，彼此高度相似。
       若按段随机划分，训练集和验证集会出现同一个人的段 ——
       模型"背过"这个人，验证分会虚高，这叫数据泄漏（data leakage）。
       真实提交到测试集上会崩。所以这里严格按被试切。
    """
    d = np.load(DATA_NPZ, allow_pickle=True)
    X, Y, sids = d["X6"], d["Y"], d["sids"]

    # 复刻训练时的划分逻辑（必须一致！）
    rng = np.random.RandomState(seed)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    val_sids = set(uniq[:n_val])

    mask = np.array([s in val_sids for s in sids])
    return X[mask], Y[mask], sids[mask]


# ======================================================================
# 2. 加载模型
# ======================================================================
def load_trained_model(device: str | None = None):
    """加载训练好的 WaveNet-SE 六导→12导 模型。

    注意区分两个东西（这是你之前搞混的地方）：
      · models.py 里的 build_model()  → 只是「图纸」，定义网络结构，权重随机
      · weights/*.pt                  → 「训练好的权重数值」，load_state_dict 灌进图纸
      图纸 + 权重 = 能用的模型
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("wavenet_se", 6, skip_from_input=True)
    state = torch.load(WEIGHT, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, device


# ======================================================================
# 3. 前向推理（得到预测）
# ======================================================================
@torch.no_grad()
def predict(model, X_uv: np.ndarray, device: str, batch: int = 16) -> np.ndarray:
    """X_uv: (N, 6, 5000) µV  →  返回 (N, 12, 5000) µV

    单位来回换算（最容易出错的地方）：
      训练时把 µV 除以 1000 变成 mV，因为 ECG 幅值是几百 µV 量级，
      缩到 ~0.5 的尺度梯度更健康。
      推理时输入要同样除以 1000，模型吐出的输出再乘回 1000，才是 µV。
      忘了这一步，你的幅值会差 1000 倍，诊断结论全错。
    """
    X = torch.from_numpy(X_uv.astype(np.float32) / INPUT_SCALE)
    out = []
    for i in range(0, len(X), batch):        # 分批：一次全喂会 OOM
        out.append(model(X[i:i + batch].to(device)).float().cpu().numpy())
    return np.concatenate(out) * INPUT_SCALE


# ======================================================================
# 自检：确认这条链路真的能跑通、单位没搞错
# ======================================================================
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    X_val, Y_val, val_sids = load_val_set()
    print(f"验证集: X {X_val.shape}  Y {Y_val.shape}")
    print(f"验证被试 {len(set(val_sids.tolist()))} 人，段数 {len(X_val)}")

    model, device = load_trained_model()
    print(f"模型已加载 on {device}")

    yp = predict(model, X_val[:32], device)
    print(f"预测: {yp.shape}  单位 µV")

    # ---- 单位自检：预测和真值应该是同一量级，不该差 1000 倍 ----
    print(f"\n真值  幅值范围 [{Y_val.min():9.1f}, {Y_val.max():9.1f}] µV  "
          f"std={Y_val.std():8.1f}")
    print(f"预测  幅值范围 [{yp.min():9.1f}, {yp.max():9.1f}] µV  "
          f"std={yp.std():8.1f}")
    ratio = yp.std() / Y_val.std()
    print(f"\n预测/真值 std 比值 = {ratio:.3f}")
    if 0.3 < ratio < 3.0:
        print("✅ 同一量级，单位换算正确")
    else:
        print("❌ 量级差太多，单位换算有问题（是不是漏了 ×1000 或 ÷1000？）")

    # ---- 顺手看一眼逐导联的 std 对比：胸导是不是明显更小？ ----
    print(f"\n{'导联':6s} {'真值std':>10s} {'预测std':>10s} {'比值':>8s}")
    print("-" * 38)
    for i, n in enumerate(LEAD_NAMES):
        st, sp = Y_val[:32, i].std(), yp[:, i].std()
        print(f"{n:6s} {st:10.1f} {sp:10.1f} {sp/st:8.3f}")
    print("\n提示：若预测std / 真值std 明显 < 1，说明模型把幅值'压'小了 ——")
    print("      这正是 regression-to-the-mean 的直观证据。")
    print("      （但注意：这里比的是 std 比值，还不能证明'误差与幅值相关'，")
    print("        那才是 Nature 那篇论文的判据，要由你去算。）")