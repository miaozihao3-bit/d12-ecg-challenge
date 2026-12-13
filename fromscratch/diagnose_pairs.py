"""diagnose_pairs.py — Step2 补充诊断：为什么有的被试对不齐？

Step2 汇总里出现了两种异常，都必须搞清楚，否则你不知道模型的短板在哪：

  A. HNU11004/11006 —— 「不对齐」CC 就有 0.6+
     猜测：这两次采集的起始时刻相差恰好接近整数个心拍，
           周期性的心电信号即使逐点对齐也基本重合。
     → 若是这样，说明「逐点不对齐」的结论要限定条件，不能一概而论。

  B. HNU11002/11012 —— 心拍对齐后 CC 仍然 ≈ 0
     猜测：两次采集检出的 R 波个数差得多，导致「第 k 拍」根本不是同一拍，
           配对整体错位（错位一个心拍 = 段间完全无关）。
     → 若是这样，这就是可以继续优化的点（更好的 R 波检测 / 动态时间规整）。
"""
from __future__ import annotations

import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecg_io import NS, subject_id            # noqa: E402
from seg import FS, cc, detect_r_peaks, load_pair   # noqa: E402


def acq_window(path: str):
    """从 XML 的 <effectiveTime><low|high value="20260721151009"/> 读采集起止时刻。"""
    root = ET.parse(path).getroot()
    vals = []
    for et in root.iter(NS + "effectiveTime"):
        for tag in ("low", "high"):
            el = et.find(NS + tag)
            if el is not None and el.get("value"):
                vals.append(el.get("value"))
    return vals[0], vals[-1] if vals else None


def _to_dt(s: str):
    m = re.match(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})", s or "")
    return m.groups() if m else None


def _parse(t):
    if not t:
        return None
    import datetime
    y, mo, d, h, mi, s = (int(x) for x in t)
    return datetime.datetime(y, mo, d, h, mi, s)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "数据集", "华为官方数据")
    d6_dir, d12_dir = os.path.join(root, "d6"), os.path.join(root, "d12")

    def find(d, sid):
        return [os.path.join(d, f) for f in os.listdir(d) if subject_id(f) == sid][0]

    print(f"{'被试':10s} {'d6起':>9s} {'d12起':>9s} {'间隔s':>7s} "
          f"{'R数6':>5s} {'R数12':>6s} {'差':>4s} {'逐点CC':>8s} {'对齐CC':>8s}")
    print("-" * 78)
    sids = sorted({subject_id(f) for f in os.listdir(d12_dir) if subject_id(f)})[:12]
    for sid in sids:
        f6, f12 = find(d6_dir, sid), find(d12_dir, sid)
        t6 = _to_dt(acq_window(f6)[0])
        t12 = _to_dt(acq_window(f12)[0])
        dt = _parse(t6)
        d12t = _parse(t12)
        gap = (d12t - dt).total_seconds() if dt and d12t else float("nan")

        sig6, sig12 = load_pair(d6_dir, d12_dir, sid)
        L = min(sig6.shape[1], sig12.shape[1])
        r6 = detect_r_peaks(sig6[0, :L], FS)
        r12 = detect_r_peaks(sig12[0, :L], FS)

        raw = cc(sig6[0, :L], sig12[0, :L])
        from seg import cut_pairs
        X, Y = cut_pairs(sig6[:6, :L], sig12[:, :L])
        al = float(np.median([np.nanmean([cc(X[k, c], Y[k, c])
                                          for c in range(6)]) for k in range(len(X))]))
        print(f"{sid:10s} {t6[3]+':'+t6[4]+':'+t6[5]:>9s} "
              f"{t12[3]+':'+t12[4]+':'+t12[5]:>9s} {gap:7.0f} "
              f"{len(r6):5d} {len(r12):6d} {abs(len(r6)-len(r12)):4d} "
              f"{raw:+8.3f} {al:+8.3f}")


if __name__ == "__main__":
    main()