"""make_figs.py — 报告图表生成（训练完成后运行）

产出 figs/ 下：
  fig_per_lead_cc.png    每导联 CC 柱状图（单导/六导主模型 + 集成）
  fig_waveform.png       生成 vs 真值 波形对比（验证集 2 段样例）
  fig_ablation.png       消融对比（六导任务: wavenet vs E vs SE）
  fig_ceiling.png        模型成绩 vs 同记录上限 / 线性上界
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from models import build_model, LEAD_NAMES
from train import load_task

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figs")
WEIGHTS = os.path.join(HERE, "weights")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def load_predictions(task, kind, seeds):
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    import torch
    Xtr, Ytr, Xva, Yva = load_task(task, seed=42)
    n_in = Xva.shape[1]
    allp = []
    for sd in seeds:
        m = build_model(kind, n_in, skip_from_input=(task in ("six2twelve", "tzc2twelve")))
        m.load_state_dict(torch.load(os.path.join(WEIGHTS, f"{kind}_{task}_v2_{sd}.pt"), weights_only=True))
        m.to(device).eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(Xva), 32):
                with torch.autocast("cuda"):
                    preds.append(m(Xva[i:i + 32].to(device)).float().cpu().numpy())
        allp.append(np.concatenate(preds, 0))
    return np.mean(allp, 0), Yva.numpy(), Xva.numpy()


def fig_per_lead():
    scores = json.load(open(os.path.join(RESULTS, "final_scores.json"), encoding="utf-8"))
    x = np.arange(12)
    w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - w, scores["ensemble_r1"]["ccs"], w, label="单导→12导（集成）")
    ax.bar(x, scores["ensemble_r2"]["ccs"], w, label="六导→12导（集成）")
    ax.bar(x + w, scores["ensemble_r2_4model"]["ccs"] if "ccs" in scores["ensemble_r2_4model"] else [0]*12, w, label="六导→12导（4模型）")
    ax.set_xticks(x); ax.set_xticklabels(LEAD_NAMES)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("相关系数 CC"); ax.set_title("每导联相关系数（验证集，赛题口径）")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_per_lead_cc.png"), dpi=150)
    plt.close(fig)


def fig_waveform():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 六导任务取 2 个验证段
    yp, yt, xv = load_predictions("six2twelve", "wavenet_se", [0, 1])
    idx = [0, 300]
    fig, axes = plt.subplots(4, 2, figsize=(13, 9), sharex=True)
    for row, k in enumerate(idx):
        for col, lead in enumerate(["II", "V2", "V5", "aVR"]):
            ax = axes[col][row]
            L = LEAD_NAMES.index(lead)
            t = np.arange(yp.shape[2]) / 1000.0 * 5 / 5  # 5000点≈5拍
            ax.plot(t, yt[k, L], "k-", lw=0.8, label="真值")
            ax.plot(t, yp[k, L], "r-", lw=0.8, alpha=0.85, label="生成")
            ax.set_title(f"段{k} {lead}  CC={np.corrcoef(yt[k,L], yp[k,L])[0,1]:.3f}", fontsize=10)
            if row == 0 and col == 0:
                ax.legend(fontsize=8)
    fig.suptitle("六导→12导 生成 vs 真值（验证集样例）", y=0.995)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_waveform.png"), dpi=150)
    plt.close(fig)


def fig_ablation():
    scores = json.load(open(os.path.join(RESULTS, "final_scores.json"), encoding="utf-8"))
    six = scores["six_models"]
    labels = ["WaveNet\n(基础)", "WaveNet-E\n(+Einthoven)", "WaveNet-SE\n(+Einthoven+skip)"]
    r = [six["wavenet_six2twelve_0"]["r"], six["wavenet_e_six2twelve_0"]["r"], six["wavenet_se_six2twelve_0"]["r"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(labels, r, color=["#9aa7b8", "#6a9bc7", "#2f6fae"])
    for b, v in zip(bars, r):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", fontsize=10)
    ax.set_ylabel("全导联平均 CC（r2）"); ax.set_title("六导→12导 消融实验")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_ablation.png"), dpi=150)
    plt.close(fig)


def fig_ceiling():
    scores = json.load(open(os.path.join(RESULTS, "final_scores.json"), encoding="utf-8"))
    r2 = scores["ensemble_r2"]["r"]
    r1 = scores["ensemble_r1"]["r"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cats = ["单导→12导\nr1", "六导→12导\nr2"]
    vals = [r1, r2]
    bars = ax.bar(cats, vals, color=["#6a9bc7", "#2f6fae"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", fontsize=10)
    # 参考线：同导联跨时次上限(R波对齐) ~0.36；逐时刻线性上界 ~0.163
    ax.axhline(0.36, color="gray", ls="--", lw=1.2, label="同导联跨时次形态上限 ≈0.36")
    ax.axhline(0.163, color="orange", ls=":", lw=1.2, label="六导逐时刻线性上界 ≈0.163")
    ax.set_ylim(0, 0.42)
    ax.set_ylabel("全导联平均 CC"); ax.set_title("最终成绩 vs 数据理论天花板")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_ceiling.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_per_lead()
    fig_waveform()
    fig_ablation()
    fig_ceiling()
    print("图表已生成到", FIGS)
