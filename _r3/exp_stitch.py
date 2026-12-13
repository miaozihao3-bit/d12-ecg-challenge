# -*- coding: utf-8 -*-
"""exp_stitch.py — 拼接/滑窗改进实验（S 协议 12 人对照）

基线 E0（research_official_v2 现有数字，gen1=mixs1_0 单模型）：
  gen1=0.7431 scale=0.7391 d6=0.8068 score=0.7580

实验组（同 12 人、同权重、同 seed，唯一变量是切段/拼接策略）：
  E1  = --stride 5 --hann 0 --force-cover 1   首尾段强制延伸全覆盖（消 0 区）
  E2b = --stride 2 --hann 0 --force-cover 1   E1 + 高重叠切段（步进 5→2 拍），简单平均
  E2  = --stride 2 --hann 1 --force-cover 1   E1 + 高重叠 + Hann 加权融合

原理：
  - stitch 的未覆盖区填 0：0 区对 2 分钟整段 Pearson 是纯负贡献（压协方差、
    且不贡献有效方差）。首尾段 s=0/e=L 强制延伸即可消除，段长仅增加零头。
  - 训练口径 = 5 拍窗重采样 5000 点；stride 2 时每点被 ~2.5 段覆盖，
    模型在重叠区多次独立预测，平均可压低单段预测噪声（文献 overlap-add）。
  - Hann 加权在单段覆盖区权重自消（out/cnt=该段预测），无死区；
    hanning(Lw+2)[1:-1] 保证边缘权重严格 >0。

注意与 CPU 预算：stride 2 使前向次数 ×2.5（12 人 GPU 实验无碍；
若增益成立，EXE 版需实测单人 CPU 耗时是否仍在 75s 内）。
"""
import os
import sys
import argparse

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # Windows conda OpenMP 冲突

ROOT = r"d:\obsidian\obsidian\竞赛"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "submission"))
os.chdir(ROOT)

import numpy as np
from scipy.signal import resample

import predict_official as po
from predict import (_detect_r_waves, BEATS_PER_SEG, OUT_LEN,
                     PAD_BEFORE, PAD_AFTER)

CFG = {"stride": 5, "hann": 0, "force_cover": 1}


def segment_recording_exp(x, fs):
    """按 R 波切 5 拍窗（步进可调），首尾段强制延伸至信号端点。"""
    pad_before = int(PAD_BEFORE * fs / 1000)
    pad_after = int(PAD_AFTER * fs / 1000)
    min_seg = int(1500 * fs / 1000)
    L = x.shape[1]
    r = _detect_r_waves(x[0], fs)
    if len(r) < BEATS_PER_SEG:
        return (resample(x, OUT_LEN, axis=1)[None].astype(np.float32),
                [(0, L)])
    n = len(r) - BEATS_PER_SEG
    idxs = list(range(0, max(n, 1), CFG["stride"]))
    segs, metas = [], []
    for k, i in enumerate(idxs):
        s = max(r[i] - pad_before, 0)
        e = min(r[i + BEATS_PER_SEG] + pad_after, L)
        first, last = (k == 0), (k == len(idxs) - 1)
        if CFG["force_cover"]:
            if first:
                s = 0                       # 首段延伸到信号头：消灭开头 0 区
            if last:
                e = L                       # 末段延伸到信号尾：消灭结尾 0 区
        if not (first or last) and e - s < min_seg:
            continue                        # 首末段不因过短被跳过（否则 0 区复活）
        segs.append(resample(x[:, s:e], OUT_LEN, axis=1))
        metas.append((s, e))
    if not segs:
        return (resample(x, OUT_LEN, axis=1)[None].astype(np.float32),
                [(0, L)])
    return np.stack(segs).astype(np.float32), metas


def stitch_exp(seg_preds, metas, out_len, fs):
    """按 meta 回贴；Hann(可选)加权融合。单段覆盖区权重自消，无死区。"""
    out = np.zeros((12, out_len), dtype=np.float64)
    cnt = np.zeros((12, out_len), dtype=np.float64)
    for pred, (s, e) in zip(seg_preds, metas):
        Lw = min(e - s, out_len - s)
        if Lw <= 0:
            continue
        back = resample(pred, Lw, axis=1)              # (12, Lw)
        if CFG["hann"]:
            w1 = np.hanning(Lw + 2)[1:-1]             # 严格 >0 的近似 Hann
        else:
            w1 = np.ones(Lw)
        w = np.broadcast_to(w1[None, :], (12, Lw))
        out[:, s:s + Lw] += back * w
        cnt[:, s:s + Lw] += w
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(cnt > 1e-12, out / np.maximum(cnt, 1e-12), 0.0)
    return avg.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=5, help="切段步进（拍），基线=5")
    ap.add_argument("--hann", type=int, default=0, help="0=简单平均 1=Hann 加权")
    ap.add_argument("--force-cover", type=int, default=1,
                    help="1=首尾段强制延伸全覆盖")
    ap.add_argument("--subjects", type=int, default=12)
    ap.add_argument("--mode", default="S", help="S / A / SA")
    ap.add_argument("--gen1-spec",
                    default="vcg_wavenet_e:mixsingle2twelve:mixs1:0",
                    help="gen1 集成 spec（逗号分隔多 seed）")
    args = ap.parse_args()

    CFG.update(stride=args.stride, hann=args.hann,
               force_cover=args.force_cover)
    po.segment_recording = segment_recording_exp        # monkey-patch 生效于 generate
    po.stitch = stitch_exp

    sys.argv = ["research_official_v2.py", "--mode", args.mode,
                "--subjects", str(args.subjects),
                "--gen1-spec", args.gen1_spec]
    print(f"[exp] stride={CFG['stride']} hann={CFG['hann']} "
          f"force_cover={CFG['force_cover']} subjects={args.subjects} "
          f"mode={args.mode} gen1={args.gen1_spec}",
          flush=True)
    import research_official_v2 as R
    R.main()


if __name__ == "__main__":
    main()
