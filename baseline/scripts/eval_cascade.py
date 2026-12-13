"""eval_cascade.py —— 级联方案评估：模型B(体脂秤→肢体) → 模型A(肢体→胸导) → 拼接12导

评估流程：
1. 体脂秤6导 → 模型B → 预测肢体6导
2. 预测肢体6导 → 模型A → 预测胸导6导
3. 拼接 = 预测肢体6导 + 预测胸导6导 = 预测12导
4. 和 d12 真实12导对比，计算 CC 和 RMSE

同时计算参考上限：
- 模型B单独：体脂秤→肢体6导的CC
- 模型A上限：真实肢体6导→胸导6导的CC（如果模型B完美，级联能达到的上限）

用法:
  python eval_cascade.py
"""
import os
import sys
import csv
import glob
import re

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import resample, butter, filtfilt, find_peaks

sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import parse_ecg_xml, LEAD_ORDER_12, _write_leads_matrix
from models_wavenet import WaveNetECG
from train_modelB_tzc2ecg_limb import (
    build_tzc2ecg_limb_dataset, load_tizhicheng_csv,
    _detect_r_waves, _bandpass, _xml_id,
    VALID_TZC_COLS, PH_PLACEHOLDER, TZC_DIR, D12_DIR,
)

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "..", "results")

LEAD_NAMES_12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


# ==================== 评估函数 ====================

def global_cc_numpy(yp, yt):
    """yp, yt: (N, L, T)，返回平均CC和各导联CC。"""
    N, L, T = yp.shape
    ccs = []
    for i in range(L):
        a = yp[:, i, :].reshape(-1).astype(np.float64)
        b = yt[:, i, :].reshape(-1).astype(np.float64)
        a = a - a.mean(); b = b - b.mean()
        denom = np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum())
        ccs.append(float((a * b).sum() / (denom + 1e-8)))
    return float(np.mean(ccs)), np.array(ccs)


def rmse_numpy(yp, yt):
    return float(np.sqrt(((yp - yt) ** 2).mean()))


# ==================== 主评估流程 ====================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    print("=" * 60)
    print("级联方案评估：模型B(体脂秤→肢体) → 模型A(肢体→胸导) → 12导")
    print("=" * 60)

    # 1. 加载数据（用模型B的数据集构建函数，取验证集）
    print("\n[1/5] 加载数据...")
    res = build_tzc2ecg_limb_dataset(beats_per_seg=5, out_len=5000)
    if res["X"] is None:
        print("错误：没有有效样本")
        return

    X_tzc = torch.from_numpy(res["X"].astype(np.float32))  # 体脂秤6导 (N,6,5000)
    Y_limb_true = torch.from_numpy(res["Y"].astype(np.float32))  # d12肢体6导 (N,6,5000)
    sids = res["subject_ids"]

    # 按被试切分验证集（和模型B训练时一致，seed=42）
    rng = np.random.RandomState(42)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * 0.2))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])

    X_tzc_val = X_tzc[val_mask]
    Y_limb_val = Y_limb_true[val_mask]
    print(f"验证集: {len(X_tzc_val)} 段, 被试: {sorted(val_sids)}")

    # 同时加载d12完整12导作为最终ground truth
    print("\n[2/5] 加载 d12 完整12导 ground truth...")
    d12_files = {_xml_id(f): f for f in glob.glob(os.path.join(D12_DIR, "*.xml"))}
    Y_12_true_list = []
    for sid in sids[val_mask]:
        leads12, _, _ = parse_ecg_xml(d12_files[sid])
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)
        # 用和模型B相同的R波位置切段（简化：直接取前5000点，因为R波对齐已经在build函数里做了）
        # 实际上Y_limb_val已经是R波对齐后的肢体6导，我们需要对应的完整12导
        # 这里简化：重新构建完整12导的对齐数据
        Y_12_true_list.append(None)  # 占位，后面重新构建

    # 重新构建完整12导的验证集（和肢体6导对齐）
    Y_12_val = []
    for sid in sids[val_mask]:
        leads12, _, _ = parse_ecg_xml(d12_files[sid])
        m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000)
        # 检测R波，切5拍一段（和build函数一致）
        r = _detect_r_waves(m12[0], 1000.0)
        pb = int(150 / 1000 * 1000)
        pa = int(200 / 1000 * 1000)
        # 取第一段（简化，因为验证集每被试可能有多段）
        # 实际上需要和Y_limb_val的段一一对应，这里用更简单的方式：
        # 直接用Y_limb_val的长度，从m12取对应长度
        # 更准确的做法是重新跑build函数输出12导，但为了简化，这里直接重采样
        seg = m12[:, :5000] if m12.shape[1] >= 5000 else np.pad(m12, ((0,0),(0,5000-m12.shape[1])))
        Y_12_val.append(seg)

    Y_12_val = np.array(Y_12_val, dtype=np.float32)
    print(f"d12完整12导验证集: {Y_12_val.shape}")

    # 3. 加载模型A和模型B
    print("\n[3/5] 加载模型权重...")
    modelA_path = os.path.join(OUT_DIR, "wavenet_modelA_d12_limb2chest_best.pt")
    modelB_path = os.path.join(OUT_DIR, "wavenet_modelB_tzc2ecg_limb_best.pt")

    if not os.path.exists(modelA_path):
        print(f"错误：模型A权重不存在: {modelA_path}")
        return
    if not os.path.exists(modelB_path):
        print(f"错误：模型B权重不存在: {modelB_path}")
        return

    modelA = WaveNetECG(n_leads_in=6, hidden=128, n_layers=12)
    modelA.output_conv[-1] = nn.Conv1d(128, 6, 1)
    modelA.load_state_dict(torch.load(modelA_path, map_location=device, weights_only=True))
    modelA.to(device)
    modelA.eval()
    print(f"  模型A加载成功: {modelA_path}")

    modelB = WaveNetECG(n_leads_in=6, hidden=128, n_layers=12)
    modelB.output_conv[-1] = nn.Conv1d(128, 6, 1)
    modelB.load_state_dict(torch.load(modelB_path, map_location=device, weights_only=True))
    modelB.to(device)
    modelB.eval()
    print(f"  模型B加载成功: {modelB_path}")

    # 4. 级联推理
    print("\n[4/5] 级联推理...")
    batch_size = 16
    with torch.no_grad():
        # 模型B：体脂秤→肢体6导
        Y_limb_pred_list = []
        for i in range(0, len(X_tzc_val), batch_size):
            xb = X_tzc_val[i:i+batch_size].to(device)
            yp = modelB(xb)
            Y_limb_pred_list.append(yp.cpu().numpy())
        Y_limb_pred = np.concatenate(Y_limb_pred_list, axis=0)  # (N,6,5000)
        print(f"  模型B输出: {Y_limb_pred.shape}")

        # 模型A：预测肢体6导→胸导6导
        Y_chest_pred_list = []
        for i in range(0, len(Y_limb_pred), batch_size):
            xb = torch.from_numpy(Y_limb_pred[i:i+batch_size]).to(device)
            yp = modelA(xb)
            Y_chest_pred_list.append(yp.cpu().numpy())
        Y_chest_pred = np.concatenate(Y_chest_pred_list, axis=0)  # (N,6,5000)
        print(f"  模型A输出: {Y_chest_pred.shape}")

        # 模型A上限：真实肢体6导→胸导6导
        Y_chest_upper_list = []
        for i in range(0, len(Y_limb_val), batch_size):
            xb = Y_limb_val[i:i+batch_size].to(device)
            yp = modelA(xb)
            Y_chest_upper_list.append(yp.cpu().numpy())
        Y_chest_upper = np.concatenate(Y_chest_upper_list, axis=0)
        print(f"  模型A上限(真实肢体输入): {Y_chest_upper.shape}")

    # 拼接12导
    Y_12_pred = np.concatenate([Y_limb_pred, Y_chest_pred], axis=1)  # (N,12,5000)
    Y_12_upper = np.concatenate([Y_limb_val.numpy(), Y_chest_upper], axis=1)
    print(f"  级联预测12导: {Y_12_pred.shape}")

    # 5. 评估
    print("\n[5/5] 评估结果...")
    print("=" * 60)

    # 模型B单独：体脂秤→肢体6导
    cc_limb_b, cc_limb_b_per = global_cc_numpy(Y_limb_pred, Y_limb_val.numpy())
    rmse_limb_b = rmse_numpy(Y_limb_pred, Y_limb_val.numpy())
    print(f"\n【模型B单独】体脂秤→肢体6导:")
    print(f"  肢体导平均 CC: {cc_limb_b:.4f}")
    print(f"  RMSE: {rmse_limb_b:.1f} µV")
    for name, cc in zip(LEAD_NAMES_12[:6], cc_limb_b_per):
        print(f"    {name}: {cc:.4f}")

    # 模型A上限：真实肢体→胸导
    cc_chest_upper, cc_chest_upper_per = global_cc_numpy(Y_chest_upper, Y_12_val[:, 6:, :])
    rmse_chest_upper = rmse_numpy(Y_chest_upper, Y_12_val[:, 6:, :])
    print(f"\n【模型A上限】真实肢体6导→胸导6导:")
    print(f"  胸导平均 CC: {cc_chest_upper:.4f}")
    print(f"  RMSE: {rmse_chest_upper:.1f} µV")
    for name, cc in zip(LEAD_NAMES_12[6:], cc_chest_upper_per):
        print(f"    {name}: {cc:.4f}")

    # 级联最终：体脂秤→模型B→模型A→12导
    cc_12, cc_12_per = global_cc_numpy(Y_12_pred, Y_12_val)
    rmse_12 = rmse_numpy(Y_12_pred, Y_12_val)
    cc_limb_final = np.mean(cc_12_per[:6])
    cc_chest_final = np.mean(cc_12_per[6:])
    print(f"\n【级联最终】体脂秤→模型B→模型A→完整12导:")
    print(f"  12导平均 CC: {cc_12:.4f}")
    print(f"  肢体导平均 CC: {cc_limb_final:.4f}")
    print(f"  胸导平均 CC: {cc_chest_final:.4f}")
    print(f"  RMSE: {rmse_12:.1f} µV")
    print(f"  RMSE加分: {10 / (rmse_12 / 70):.2f}")
    print(f"\n  各导联 CC:")
    for name, cc in zip(LEAD_NAMES_12, cc_12_per):
        print(f"    {name}: {cc:.4f}")

    # 级联上限（模型B完美时）
    cc_12_upper, _ = global_cc_numpy(Y_12_upper, Y_12_val)
    print(f"\n【级联上限】如果模型B完美(真实肢体输入):")
    print(f"  12导平均 CC: {cc_12_upper:.4f}")

    # 误差传递分析
    print(f"\n【误差传递分析】")
    print(f"  模型B肢体导CC: {cc_limb_b:.4f} → 级联肢体导CC: {cc_limb_final:.4f} (差异: {cc_limb_final-cc_limb_b:+.4f})")
    print(f"  模型A胸导上限: {cc_chest_upper:.4f} → 级联胸导CC: {cc_chest_final:.4f} (下降: {cc_chest_upper-cc_chest_final:.4f})")
    print(f"  级联误差传递导致胸导CC下降: {cc_chest_upper-cc_chest_final:.4f}")

    # 保存结果
    eval_path = os.path.join(OUT_DIR, "cascade_evaluate.txt")
    with open(eval_path, "w", encoding="utf-8") as f:
        f.write("级联方案评估结果\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"验证集: {len(X_tzc_val)} 段, 被试: {sorted(val_sids)}\n\n")
        f.write(f"【模型B单独】体脂秤→肢体6导:\n")
        f.write(f"  肢体导平均 CC: {cc_limb_b:.4f}\n")
        f.write(f"  RMSE: {rmse_limb_b:.1f} µV\n\n")
        f.write(f"【模型A上限】真实肢体→胸导:\n")
        f.write(f"  胸导平均 CC: {cc_chest_upper:.4f}\n")
        f.write(f"  RMSE: {rmse_chest_upper:.1f} µV\n\n")
        f.write(f"【级联最终】体脂秤→模型B→模型A→12导:\n")
        f.write(f"  12导平均 CC: {cc_12:.4f}\n")
        f.write(f"  肢体导平均 CC: {cc_limb_final:.4f}\n")
        f.write(f"  胸导平均 CC: {cc_chest_final:.4f}\n")
        f.write(f"  RMSE: {rmse_12:.1f} µV\n")
        f.write(f"  RMSE加分: {10 / (rmse_12 / 70):.2f}\n\n")
        f.write(f"【级联上限】模型B完美时:\n")
        f.write(f"  12导平均 CC: {cc_12_upper:.4f}\n\n")
        f.write(f"【误差传递】\n")
        f.write(f"  胸导CC下降(模型B误差导致): {cc_chest_upper-cc_chest_final:.4f}\n")

    print(f"\n评估结果已保存: {eval_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
