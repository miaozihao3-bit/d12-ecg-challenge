"""_diag_pair_quality.py — 验证「配对失败」假设：R 波数差 vs 配对质量

背景：V1 的负斜率段高度集中在 4 个被试（HNU11079/11001/11078/11085），
      且这 4 人的配对质量（输入I↔真值I 的 CC）只有 0.30，其余人 0.44。

本实验：把 20 个验证集被试**全部**列出，对照三列：
  ① 配对质量（输入I↔真值I 的 CC，逐段平均）—— 越低说明配对越差
  ② d6/d12 检出的 R 波数 与 差值        —— 差越大说明配对越可能错位
  ③ 采集时间间隔（秒）                   —— 间隔越大心率漂移越可能

若假设成立：①低 的 被试 ⇔ ②差大 的 被试。
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.abspath(os.path.join(HERE, "..", "fromscratch"))
SUB = os.path.abspath(os.path.join(HERE, "..", "submission"))
DATA = os.path.abspath(os.path.join(HERE, "..", "数据集", "华为官方数据"))
sys.path.insert(0, SCRATCH)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")

from ecg_io import NS, parse_ecg_xml, subject_id       # noqa: E402
from seg import FS, detect_r_peaks                      # noqa: E402
from my_cc import my_cc                                 # noqa: E402

D6, D12 = os.path.join(DATA, "d6"), os.path.join(DATA, "d12")
FOCUS = ["HNU11079", "HNU11001", "HNU11078", "HNU11085"]


def find(d, sid):
    hit = [f for f in os.listdir(d) if subject_id(f) == sid]
    return os.path.join(d, hit[0]) if hit else None


def acq(path):
    """读 <effectiveTime><low|high value=.../> 采集起止时刻"""
    root = ET.parse(path).getroot()
    vals = []
    for et in root.iter(NS + "effectiveTime"):
        for tag in ("low", "high"):
            el = et.find(NS + tag)
            if el is not None and el.get("value"):
                vals.append(el.get("value"))
    return (vals[0], vals[-1]) if vals else (None, None)


def to_sec(t):
    if not t or len(t) < 14:
        return None
    import datetime
    try:
        dt = datetime.datetime(int(t[0:4]), int(t[4:6]), int(t[6:8]),
                               int(t[8:10]), int(t[10:12]), int(t[12:14]))
        return dt.timestamp()
    except Exception:
        return None


def main():
    d = np.load(os.path.join(SUB, "data", "d6_d12.npz"), allow_pickle=True)
    X, Y, sids = d["X6"], d["Y"], d["sids"]
    rng = np.random.RandomState(42)
    uniq = sorted(set(sids.tolist()))
    rng.shuffle(uniq)
    val = set(uniq[:max(1, int(len(uniq) * 0.2))])
    vm = np.array([s in val for s in sids])
    Xv, Yv, sv = X[vm], Y[vm], sids[vm]

    # ① 配对质量：逐段算 输入I ↔ 真值I 的 CC（纯数据，不需要模型）
    pq = np.array([my_cc(Xv[i, 0].astype(np.float64),
                         Yv[i, 0].astype(np.float64)) for i in range(len(Xv))])

    rows = []
    for sid in sorted(set(sv.tolist())):
        m = sv == sid
        q = float(pq[m].mean())
        f6, f12 = find(D6, sid), find(D12, sid)
        s6, _, _ = parse_ecg_xml(f6)
        s12, _, _ = parse_ecg_xml(f12)
        r6 = detect_r_peaks(s6[0])
        r12 = detect_r_peaks(s12[0])
        hr6 = 60.0 / (np.diff(r6).mean() / FS) if len(r6) > 2 else float("nan")
        hr12 = 60.0 / (np.diff(r12).mean() / FS) if len(r12) > 2 else float("nan")
        t6, t12 = to_sec(acq(f6)[0]), to_sec(acq(f12)[0])
        gap = (t12 - t6) if (t6 and t12) else float("nan")
        rows.append({"sid": sid, "q": q, "n6": len(r6), "n12": len(r12),
                     "diff": abs(len(r6) - len(r12)), "hr6": hr6, "hr12": hr12,
                     "gap": gap, "n_seg": int(m.sum()), "focus": sid in FOCUS})

    rows.sort(key=lambda r: r["q"])          # 按配对质量升序（最差在前）
    print(f"验证集被试 {len(rows)} 人（★ = 负段最多的 4 人）")
    print()
    print(f"{'被试':10s} {'配对质量':>9s} {'R数d6':>7s} {'R数d12':>8s} "
          f"{'差':>4s} {'HR6':>6s} {'HR12':>6s} {'间隔s':>7s} {'段数':>5s}")
    print("-" * 76)
    for r in rows:
        mark = "★" if r["focus"] else " "
        print(f"{mark}{r['sid']:9s} {r['q']:9.4f} {r['n6']:7d} {r['n12']:8d} "
              f"{r['diff']:4d} {r['hr6']:6.1f} {r['hr12']:6.1f} "
              f"{r['gap']:7.0f} {r['n_seg']:5d}")

    print()
    print("=" * 76)
    print("分组对照")
    print("=" * 76)
    fq = np.array([r["q"] for r in rows if r["focus"]])
    oq = np.array([r["q"] for r in rows if not r["focus"]])
    fd = np.array([r["diff"] for r in rows if r["focus"]])
    od = np.array([r["diff"] for r in rows if not r["focus"]])
    print(f"  ★4人   配对质量 均值 {fq.mean():.4f}   R波数差 均值 {fd.mean():.1f}")
    print(f"   其余  配对质量 均值 {oq.mean():.4f}   R波数差 均值 {od.mean():.1f}")

    print()
    print("=" * 76)
    print("相关性：配对质量 ↔ R 波数差（全体 20 人）")
    print("=" * 76)
    qs = np.array([r["q"] for r in rows])
    ds = np.array([r["diff"] for r in rows])
    c = np.corrcoef(qs, ds)[0, 1]
    print(f"  corr(配对质量, R波数差) = {c:+.4f}")
    if c < -0.3:
        print("  ✅ 负相关：R 波数差越大 → 配对质量越差 ⇒ 假设成立")
    else:
        print("  ⚠️ 相关性弱，R 波数差不是主因，需查其他（如心率漂移/信号质量）")

    # 心率漂移
    print()
    print("  附：心率漂移（|HR6-HR12|）最严重的 5 人")
    for r in sorted(rows, key=lambda r: -abs(r["hr6"] - r["hr12"]))[:5]:
        mark = "★" if r["focus"] else " "
        print(f"  {mark}{r['sid']:9s} HR {r['hr6']:5.1f} → {r['hr12']:5.1f}  "
              f"漂移 {abs(r['hr6']-r['hr12']):4.1f} bpm   配对质量 {r['q']:.4f}")


if __name__ == "__main__":
    main()