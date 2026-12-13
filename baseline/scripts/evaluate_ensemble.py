"""evaluate_ensemble.py —— 模型集成评估（LeadGenerator + v3b 输出加权平均）

LeadGenerator: CC高(0.1817)但RMSE高(650)
v3b cosine40: CC低(0.1483)但RMSE低(484)
集成: 加权平均，兼顾CC和RMSE

用法:
  python evaluate_ensemble.py --w_leadgen 0.5 --w_v3b 0.5
  python evaluate_ensemble.py --search  # 搜索最优权重
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import build_dataset_aligned
from models_leadgen import LeadGenerator
from models_v3b import CNNBaselineV3B

HERE = os.path.dirname(__file__)
DATA_ROOT = os.path.join(HERE, "..", "..", "数据集", "华为官方数据")
OUT_DIR = os.path.join(HERE, "..", "results")

LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def global_cc_numpy(yp, yt):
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


def bonus(rmse_val):
    if rmse_val <= 70:
        return 10.0
    return 10.0 / (rmse_val / 70.0)


def load_models(device):
    """加载 LeadGenerator 和 v3b cosine40 模型。"""
    # LeadGenerator
    leadgen_ckpt = os.path.join(OUT_DIR, "cnn_leadgen_six2twelve_best.pt")
    model_leadgen = LeadGenerator(n_in=6, n_out=12)
    model_leadgen.load_state_dict(torch.load(leadgen_ckpt, map_location=device, weights_only=True))
    model_leadgen.to(device).eval()
    print(f"加载 LeadGenerator: {leadgen_ckpt}")

    # v3b cosine40
    v3b_ckpt = os.path.join(OUT_DIR, "cnn_v3b_six2twelve_cosine40_best.pt")
    model_v3b = CNNBaselineV3B(n_leads_in=6)
    model_v3b.load_state_dict(torch.load(v3b_ckpt, map_location=device, weights_only=True))
    model_v3b.to(device).eval()
    print(f"加载 v3b cosine40: {v3b_ckpt}")

    return model_leadgen, model_v3b


def inference(model, Xva, device, batch=32):
    """模型推理，返回 numpy array。"""
    with torch.no_grad():
        yp_list = []
        for i in range(0, len(Xva), batch):
            yp_list.append(model(Xva[i:i + batch].to(device)).cpu().numpy())
    return np.concatenate(yp_list, axis=0)


def evaluate(yp, Yva, label=""):
    cc_global, cc_per_lead = global_cc_numpy(yp, Yva)
    rmse_val = rmse_numpy(yp, Yva)
    bonus_val = bonus(rmse_val)
    print(f"\n{label}")
    print(f"  全局 CC: {cc_global:.4f}")
    print(f"  RMSE: {rmse_val:.2f} µV")
    print(f"  RMSE 加分: {bonus_val:.2f}")
    print(f"  肢体导平均: {cc_per_lead[:6].mean():.4f}")
    print(f"  胸导平均:   {cc_per_lead[6:].mean():.4f}")
    return cc_global, rmse_val, bonus_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w_leadgen", type=float, default=0.5, help="LeadGenerator 权重")
    ap.add_argument("--w_v3b", type=float, default=0.5, help="v3b 权重")
    ap.add_argument("--search", action="store_true", help="搜索最优权重")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    # 加载数据
    res = build_dataset_aligned(
        os.path.join(DATA_ROOT, "d12"),
        os.path.join(DATA_ROOT, "d6"),
        beats_per_seg=5, out_len=5000,
    )
    d = res["six2twelve"]
    X = torch.from_numpy(d["X"].astype(np.float32))
    Y = d["Y"].astype(np.float32)
    sids = res["subject_ids"].copy()

    rng = np.random.RandomState(42)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * 0.2))
    val_sids = set(uniq[:n_val])
    val_mask = np.array([s in val_sids for s in sids])
    Xva, Yva = X[val_mask], Y[val_mask]
    print(f"验证集: {len(Xva)} 段")

    # 加载模型并推理
    model_leadgen, model_v3b = load_models(device)
    print("\n推理中...")
    yp_leadgen = inference(model_leadgen, Xva, device)
    yp_v3b = inference(model_v3b, Xva, device)

    # 单模型评估
    evaluate(yp_leadgen, Yva, label="LeadGenerator (单模型)")
    evaluate(yp_v3b, Yva, label="v3b cosine40 (单模型)")

    if args.search:
        # 搜索最优权重
        print("\n" + "=" * 60)
        print("权重搜索（LeadGenerator 权重从 0.0 到 1.0）")
        print("=" * 60)
        best_score = -1
        best_w = 0
        for w in np.arange(0.0, 1.01, 0.05):
            yp_ens = w * yp_leadgen + (1 - w) * yp_v3b
            cc, rmse_val, bonus_val = global_cc_numpy(yp_ens, Yva)[0], rmse_numpy(yp_ens, Yva), bonus(rmse_numpy(yp_ens, Yva))
            # 综合分数 = CC + bonus/10（归一化）
            score = cc + bonus_val / 10
            marker = " ← 最佳" if score > best_score else ""
            if score > best_score:
                best_score = score
                best_w = w
            print(f"  w_leadgen={w:.2f}: CC={cc:.4f}  RMSE={rmse_val:.1f}  加分={bonus_val:.2f}  综合={score:.4f}{marker}")
        print(f"\n最优权重: w_leadgen={best_w:.2f}, w_v3b={1-best_w:.2f}")
        yp_best = best_w * yp_leadgen + (1 - best_w) * yp_v3b
        evaluate(yp_best, Yva, label=f"集成 (w_leadgen={best_w:.2f})")
    else:
        # 指定权重集成
        yp_ens = args.w_leadgen * yp_leadgen + args.w_v3b * yp_v3b
        evaluate(yp_ens, Yva, label=f"集成 (w_leadgen={args.w_leadgen}, w_v3b={args.w_v3b})")


if __name__ == "__main__":
    main()
