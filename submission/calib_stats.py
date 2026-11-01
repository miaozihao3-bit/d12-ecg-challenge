"""calib_stats.py — v2（10-15）生成输出均值校准表（惰性数据兼容，任意 tag 可配）

v2 变更：
  - CLI: --spec task:tag:kind:seed[,kind:seed...]（可多次）；如
      python calib_stats.py --spec six2twelve:mix1:vcg_wavenet_e:0,vcg_wavenet_e:1
  - 数据路径经 train.load_task（自动 memmap 惰性/npz 张量双兼容），只用训练集统计（无验证泄漏）
  - 模型构建与 predict.py 完全一致（六导任务 skip_from_input=True；
    v1 用 False 与交付行为不一致，已修正）
  - 结果合并进现有 calib_mean.json（未指定的任务键保持不变）

动机（2026-09-28 诊断）：cc_only 损失不约束输出均值 → 模型输出均值与训练集真值均值
存在系统性 bias（V3 曾达 828µV）。减去该 bias：六导缺失导 RMSE 946→717µV
（bonus 0.78→0.98，5 折验证稳定），CC 不受影响（Pearson 平移不变）。
"""
import os, sys, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from models import build_model  # noqa: E402
from train import load_task  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")
INPUT_SCALE = 1000.0
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def build_one(kind, task, tag, sd):
    path = os.path.join(WEIGHTS, f"{kind}_{task}_{tag}_{sd}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    n_in = 6 if task in ("six2twelve", "tzc2twelve", "syn2twelve", "mix2twelve") else 1
    if kind.startswith("transformer"):
        m = build_model(kind, n_in, hidden=128, d_model=256, nhead=8,
                        num_layers=6, downsample=10)
    else:
        m = build_model(kind, n_in, hidden=128, n_layers=12,
                        skip_from_input=(n_in == 6))
    m.load_state_dict(torch.load(path, weights_only=True))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", action="append", required=True,
                    help="task=kind:训练task:tag:seed,kind:训练task:tag:seed（与 predict.py --spec 同格式），可多次")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_path = os.path.join(HERE, "calib_mean.json")
    calib = {}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            calib = json.load(f).get("bias_uv", {})

    for spec in args.spec:
        task, rest = spec.split("=", 1)
        model_specs = [p.split(":") for p in rest.split(",")]   # kind:训练task:tag:seed
        Xtr, Ytr, _, _ = load_task(task, seed=42)
        models = [build_one(k, st, tg, int(sd)).to(dev).eval()
                  for k, st, tg, sd in model_specs]
        n = len(Xtr)

        # 真值均值（惰性/张量兼容，增量累计）
        y_sum = np.zeros(12, dtype=np.float64)
        pred_sum = np.zeros(12, dtype=np.float64)
        with torch.no_grad():
            for i in range(0, n, args.batch):
                xs = np.stack([np.asarray(Xtr[j]) for j in range(i, min(i + args.batch, n))])
                ys = np.stack([np.asarray(Ytr[j]) for j in range(i, min(i + args.batch, n))])
                xb = torch.from_numpy(xs.astype(np.float32)).to(dev)
                outs = []
                for m in models:
                    with torch.autocast(dev):
                        outs.append(m(xb).float().cpu().numpy())
                pred_sum += np.mean(outs, axis=0).sum(axis=(0, 2))
                y_sum += ys.sum(axis=(0, 2))
        bias_mV = (pred_sum - y_sum) / (n * Xtr.shape[-1])   # 累计和 → 段×时间均值（勿漏除时间维！）
        bias_uv = bias_mV * INPUT_SCALE
        calib[task] = {name: float(round(float(b), 2)) for name, b in zip(LEADS, bias_uv)}
        print(f"{task} ({len(models)}模型: {rest} | {n}训练段) bias(µV): " +
              " ".join(f"{k}={v:.0f}" for k, v in calib[task].items()), flush=True)

    with open(out_path, "r", encoding="utf-8") as f:
        old = json.load(f)
    old["bias_uv"].update(calib)
    old["updated"] = "2026-10-15"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=2)
    print(f"\n已合并写出 {out_path}")


if __name__ == "__main__":
    main()
