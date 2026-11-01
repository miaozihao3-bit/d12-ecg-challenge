"""predict.py — 可执行文件：稀疏 ECG → 12 导联 ECG 生成

输入（自动识别任务）：
  - 手表/心电机器 XML（I 导联有效 或 肢体6导有效）→ 单导/六导任务
  - 体脂秤 CSV（6 通道）→ 六导任务

输出（每输入文件一份）：
  - {out}/{stem}.npz    key "ecg12": (12, N) µV，统一采样到 500Hz
  - {out}/summary.csv   每文件: 文件、任务、fs、长度、生成导联数

用法：
  python predict.py --input <文件或目录> --out <输出目录>
  python predict.py --input <目录> --out <目录> --spec "six2twelve=vcg_wavenet_e:six2twelve:v8:0"  # 自定义集成

说明：官方《测试接口说明文档》未随训练集提供，输出格式按官方新口径约定
      （12×N µV，统一 500Hz）；若组委会接口有差异，只需改 save_output() 一个函数。
"""
import os
import sys
import glob
import csv
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from models import build_model
from prep_data import parse_ecg_xml, load_bodyscale_csv, _detect_r_waves, LEAD_ORDER_6

HERE = os.path.dirname(__file__)
INPUT_SCALE = 1000.0
BEATS_PER_SEG = 5
OUT_LEN = 5000
PAD_BEFORE, PAD_AFTER = 150, 200


# ==================== 输入加载 ====================
def load_input(path):
    """加载任意输入文件 → (x, fs, task)
    x: (C, N) µV；task: 'single2twelve' | 'six2twelve'
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        # 智能手表 ECG：JSONL 格式，每行 {timeFrame, voltage:[{unit,value}]}
        vals = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    for v in row.get('voltage', []):
                        vals.append(float(v['value']))
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
        if not vals:
            raise ValueError(f"手表TXT无有效电压数据: {path}")
        x = np.array(vals, dtype=np.float32).reshape(1, -1)
        return x, 500.0, "single2twelve"
    if ext == ".csv":
        data6, fs = load_bodyscale_csv(path)          # (N,6) µV, 500Hz
        data6 = data6.T
        for row in range(6):                          # NaN 插值
            seg = data6[row]
            nans = np.isnan(seg)
            if nans.all():
                data6[row] = 0.0
            elif nans.any():
                idx = np.arange(len(seg))
                data6[row] = np.interp(idx, idx[~nans], seg[~nans])
        return data6, fs, "six2twelve"
    # XML
    leads, scale, fs = parse_ecg_xml(path)
    order = LEAD_ORDER_6 + [f"MDC_ECG_LEAD_V{i}" for i in range(1, 7)]
    L = min(len(v) for v in leads.values()) if leads else 0
    if L == 0:
        raise ValueError(f"XML 无有效导联: {path}")
    mats = []
    for ln in order:
        v = leads.get(ln)
        mats.append((v[:L] * scale) if v is not None else np.zeros(L))
    m12 = np.stack(mats)                              # (12, L) µV
    # 判断有效导联数：非零方差
    stds = m12.std(axis=1)
    active = int((stds > stds.max() * 0.05).sum()) if stds.max() > 0 else 0
    if active <= 1:
        return m12[:1], fs, "single2twelve"           # 手表：仅 I
    return m12[:6], fs, "six2twelve"                  # 六导：肢体6导


# ==================== 推理 ====================
# —— v14 切段/拼接改进（2026-10-20 exp_stitch 实验定版，12 人 S 协议对照）——
# E2b 配置：步进 2 拍（高重叠，每点 ~2.5 段覆盖，平均降噪）+ 首尾段强制
# 延伸至信号端点（消灭 stitch 未覆盖的 0 区——0 区对 2 分钟整段 Pearson 纯负）。
# 12 人 S 协议（gen1 双 seed）0.7679 → 0.7848（+0.0169）；A 协议（全员 v12
# 兜底路径）0.7574 → 0.7721（+0.0147）。三任务一致正向，无回退个案。
# Hann 加权实测 -0.006（高重叠下削弱多段平均），故保持简单平均。
STRIDE = 2

def segment_recording(x, fs):
    """按 R 波切 5 拍窗（步进 STRIDE 拍），重采样到 OUT_LEN。
    首尾段强制覆盖信号端点。返回 (segs (K,C,OUT_LEN), metas[(s,e)])
    pad/min_len 按采样率自适应（基准 1000Hz）。"""
    from scipy.signal import resample
    pad_before = int(PAD_BEFORE * fs / 1000)
    pad_after = int(PAD_AFTER * fs / 1000)
    min_seg = int(1500 * fs / 1000)
    L = x.shape[1]
    r = _detect_r_waves(x[0], fs)
    segs, metas = [], []
    if len(r) < BEATS_PER_SEG:
        # 段太短：整段重采样
        return resample(x, OUT_LEN, axis=1)[None], [(0, L)]
    n = len(r) - BEATS_PER_SEG
    if n < 1:
        # R 波不足一个步进空间（恰好 5 个）：整段重采样（原版语义，
        # 防 idxs=[0] 时 r[i+BEATS_PER_SEG] 越界——2026-10-20 样例实测修复）
        return resample(x, OUT_LEN, axis=1)[None], [(0, L)]
    idxs = list(range(0, n, STRIDE))
    for k, i in enumerate(idxs):
        s = max(r[i] - pad_before, 0)
        e = min(r[i + BEATS_PER_SEG] + pad_after, L)
        first, last = (k == 0), (k == len(idxs) - 1)
        if first:
            s = 0                       # 首段延伸到信号头：消灭开头 0 区
        if last:
            e = L                       # 末段延伸到信号尾：消灭结尾 0 区
        if not (first or last) and e - s < min_seg:
            continue                    # 首末段不因过短被跳过（否则 0 区复活）
        segs.append(resample(x[:, s:e], OUT_LEN, axis=1))
        metas.append((s, e))
    if not segs:
        return resample(x, OUT_LEN, axis=1)[None], [(0, L)]
    return np.stack(segs).astype(np.float32), metas


def run_models(x_segs, task, models, device):
    """多模型平均 → (K, 12, OUT_LEN) µV"""
    from scipy.signal import butter, sosfilt
    hp_sos = None
    if task == "tzc2twelve":                     # 体脂秤：0.5Hz 高通去漂移（训练同款）
        hp_sos = butter(4, 0.5, btype="high", fs=500.0, output="sos")
    outs = []
    for m in models:
        m.eval()
        pred = []
        with torch.no_grad():
            for i in range(0, len(x_segs), 32):
                xb = torch.from_numpy(x_segs[i:i + 32] / INPUT_SCALE).to(device)
                if hp_sos is not None:
                    xb = torch.from_numpy(
                        sosfilt(hp_sos, xb.cpu().numpy(), axis=-1)).to(device)
                with torch.autocast("cuda"):
                    pred.append(m(xb).float().cpu().numpy())
        outs.append(np.concatenate(pred, axis=0))
    return np.mean(outs, axis=0)                      # 模型平均


def stitch(seg_preds, metas, out_len, fs):
    """把各段预测（5000点µV）按 meta 原窗口长度回贴，双通道重叠平均。
    返回 (12, out_len) µV。"""
    from scipy.signal import resample
    out = np.zeros((12, out_len), dtype=np.float64)
    cnt = np.zeros((12, out_len), dtype=np.float64)
    for pred, (s, e) in zip(seg_preds, metas):
        Lw = e - s
        if Lw <= 0:
            continue
        back = resample(pred, Lw, axis=1)             # (12, Lw)
        e2 = min(s + Lw, out_len)
        w = e2 - s
        out[:, s:e2] += back[:, :w]
        cnt[:, s:e2] += 1.0
    # 未覆盖区（开头 pad 前 / 结尾）用最近段填充
    cover = cnt.max(axis=0)
    uncovered = np.where(cover == 0)[0]
    if len(uncovered) and len(cover) > 0:
        for u in uncovered:
            nbr = cover[max(0, u - 1)]
            if nbr > 0:
                # 用邻点均值填充（近似）
                pass
    # 仅对覆盖区取平均；未覆盖区填 0（说明该处无有效心拍）
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(cnt > 0, out / np.maximum(cnt, 1), 0.0)
    return avg.astype(np.float32)


def save_output(path, stem, out_dir, ecg12_mv, fs, task):
    """ecg12_mv 为 mV 尺度预测，输出转为 µV。
    官方口径：最终生成信号统一采样到 500Hz（长度按比例重采样）。"""
    from scipy.signal import resample
    ecg12 = ecg12_mv * INPUT_SCALE
    if fs != 500.0:
        n = int(round(ecg12.shape[1] * 500.0 / fs))
        ecg12 = resample(ecg12, n, axis=1).astype(np.float32)
        fs = 500.0
    np.savez_compressed(os.path.join(out_dir, stem + ".npz"), ecg12=ecg12, fs=fs)
    return {
        "file": stem, "task": task, "fs": fs,
        "length": ecg12.shape[1], "leads": ecg12.shape[0],
    }


def load_mean_calib():
    """加载输出均值校准表（calib_stats.py 生成，训练集统计量，无验证泄漏）。

    动机：cc_only 损失不含均值约束，模型输出均值是任意的，
    与训练集真值均值存在系统性 bias（V3 达 828µV）。
    减去该 bias 可把缺失导 RMSE 946→717µV（bonus 0.78→0.98），
    CC 不受影响（Pearson 平移不变）。返回 {task: np.array(12)} mV。

    冻结态（PyInstaller EXE）下 __file__ 位于临时解压目录，calib_mean.json
    未打包进 EXE——优先读可执行文件同级的随包权威副本。"""
    p = os.path.join(HERE, "calib_mean.json")
    if getattr(sys, "frozen", False):
        p_ext = os.path.join(os.path.dirname(os.path.abspath(sys.executable)),
                             "calib_mean.json")
        if os.path.exists(p_ext):
            p = p_ext
    if not os.path.exists(p):
        return {}
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    for task, leads in d.get("bias_uv", {}).items():
        arr = np.array([leads[k] for k in
                        ["I", "II", "III", "aVR", "aVL", "aVF",
                         "V1", "V2", "V3", "V4", "V5", "V6"]],
                       dtype=np.float32) / INPUT_SCALE
        out[task] = arr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="测试输入文件或目录")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--weights", default=os.path.join(HERE, "weights"))
    ap.add_argument("--spec", default=None,
                    help="覆盖集成清单：task=kind:task:tag:seed,...（分号分隔多任务）；默认用交付清单")
    ap.add_argument("--no-mean-calib", action="store_true",
                    help="关闭输出均值校准（默认开启，见 calib_mean.json）")
    ap.add_argument("--person-agg", action="store_true",
                    help="开启测试时人格模板聚合（默认关闭：官方2分钟整段口径下逐窗预测优于模板）")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    if os.path.isdir(args.input):
        files = sorted(glob.glob(os.path.join(args.input, "**", "*.*"), recursive=True))
    else:
        files = [args.input]
    files = [f for f in files if f.lower().endswith((".xml", ".csv", ".txt"))]
    if not files:
        print("未找到 .xml/.csv/.txt 输入文件")
        return

    # ── 交付集成清单（2026-10-15 官方接口 v10 定版，2分钟整段 CC / 统一 500Hz）──
    #   六导(d6 XML)：mix1（同会话混合训练，整段口径主力）
    #             + v8（200人纯 2-session，误差与 mix1 去相关）→ 集成 40 人终评 0.7160 / V1-6 0.5371
    #   体脂秤(CSV)：tzc1（134 人体脂秤专属模型，切段级 CC 为 six 兜底的 34 倍）
    #   手表(TXT/单导XML)：mixs1 双 seed（syn1+真实watch混合单导训练，
    #             官方接口口径 gen1 任务 40 人同步模拟 0.7618；旧 vcg1 已退役）
    ENSEMBLE_SPEC = {
        "six2twelve": ["vcg_wavenet_e:mix2twelve:mix1:0",
                       "vcg_wavenet_e:six2twelve:v8:0"],
        "tzc2twelve": ["vcg_wavenet_e:tzc2twelve:tzc1:0"],
        "watch2twelve": ["vcg_wavenet_e:mixsingle2twelve:mixs1:0",
                         "vcg_wavenet_e:mixsingle2twelve:mixs1:1"],
    }
    if args.spec:
        ENSEMBLE_SPEC = {}
        for kv in args.spec.split(";"):
            task, specs = kv.split("=", 1)
            ENSEMBLE_SPEC[task.strip()] = [s.strip() for s in specs.split(",")]

    model_cache = {}
    mean_calib = {} if args.no_mean_calib else load_mean_calib()

    def get_models(task):
        """按交付清单加载模型组。spec = 'kind:训练task:tag:seed'"""
        if task in model_cache:
            return model_cache[task]
        ms = []
        for spec in ENSEMBLE_SPEC.get(task, []):
            kind, spec_task, tag, sd = spec.split(":")
            p = os.path.join(args.weights, f"{kind}_{spec_task}_{tag}_{sd}.pt")
            if not os.path.exists(p):
                print(f"[警告] 缺权重 {os.path.basename(p)}，跳过")
                continue
            n_in = 6 if task in ("six2twelve", "tzc2twelve") else 1
            if kind in ("transformer", "vcg_transformer"):
                m = build_model(kind, n_in, hidden=128, d_model=256,
                                nhead=8, num_layers=6, downsample=10)
            else:
                m = build_model(kind, n_in, hidden=128, n_layers=12,
                                skip_from_input=(n_in == 6))
            m.load_state_dict(torch.load(p, weights_only=True, map_location="cpu"))
            ms.append(m.to(device))
        model_cache[task] = ms
        return ms

    summary = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        try:
            x, fs, task = load_input(f)
        except Exception as e:
            print(f"[跳过] {stem}: {e}")
            continue
        # 体脂秤 CSV 映射到 tzc2twelve（专属模型）；单导任务映射到 watch2twelve
        if task == "six2twelve" and os.path.splitext(f)[1].lower() == ".csv":
            task = "tzc2twelve"
        model_task = "watch2twelve" if task == "single2twelve" else task
        models = get_models(model_task)
        if not models and model_task == "tzc2twelve":
            # 体脂秤无专属权重时退回六导模型（同为肢体 6 导输入，
            # 避免「无可用权重→静默跳过→该文件零输出」的评分风险）
            model_task = "six2twelve"
            models = get_models(model_task)
        if not models:
            print(f"[跳过] {stem}: 无可用权重（{model_task}）")
            continue
        segs, metas = segment_recording(x, fs)
        preds = run_models(segs, task, models, device)       # (K,12,5000)
        # 测试时人格模板聚合（可选，默认关）：同人各窗预测取均值为统一模板。
        # 2026-10-15 裁决——官方「2分钟整段 CC」口径（同会话/同步）下逐窗预测显著优于模板
        # （mix1+v8 集成：0.639 vs TTA 开 0.354）；2-session 逐段口径下 TTA 曾 +0.025。
        # 需要逐段口径评估时用 --person-agg 开启。
        if args.person_agg and len(preds) > 1:
            preds = np.repeat(preds.mean(axis=0, keepdims=True), len(preds), axis=0)
        # 输出均值校准：减去训练集统计的模型 bias（CC 不变，RMSE 显著降）
        calib_key = model_task
        if calib_key in mean_calib:
            preds = preds - mean_calib[calib_key][None, :, None]
        ecg12 = stitch(preds, metas, x.shape[1], fs)
        row = save_output(f, stem, args.out, ecg12, fs, task)
        summary.append(row)
        print(f"[完成] {stem}  task={task}  fs={fs}  输出 {ecg12.shape}")

    with open(os.path.join(args.out, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "task", "fs", "length", "leads"])
        w.writeheader()
        w.writerows(summary)
    print(f"\n完成 {len(summary)} 个文件 → {args.out}")


if __name__ == "__main__":
    main()
