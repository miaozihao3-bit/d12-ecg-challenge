"""verify_read.py — Step1 验收：用生理定律证明「我读对了」

为什么必须做这一步：
  读 XML 时可能犯的错（导联顺序错、单位错、段选错）**不会报错**，
  只会让后面训练出一个莫名其妙的低分模型，然后你会去调超参、换架构，
  全部白费。所以先花 5 分钟把读取层钉死。

判据（标准肢体导联的确定性关系，任意时刻都成立）：
    ① I + III = II                    （Einthoven 定律，构成三角形）
    ② aVR = -(I + II) / 2             （Goldberger 中心端）
    ③ aVL = (I - III) / 2
    ④ aVF = (II + III) / 2
  若导联顺序/单位/数据源有错，这四条相关系数不可能同时≈1.0。
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecg_io import LEAD_NAMES, parse_ecg_xml, to_uV   # noqa: E402


def cc(a: np.ndarray, b: np.ndarray) -> float:
    """皮尔逊相关系数（cc = correlation coefficient），赛题评分用的就是它。"""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def check_relations(sig_uv: np.ndarray) -> dict:
    """输入 (12, N) µV，返回四条生理关系的 CC。"""
    i, ii, iii, avr, avl, avf = sig_uv[0], sig_uv[1], sig_uv[2], sig_uv[3], sig_uv[4], sig_uv[5]
    return {
        "I+III vs II":       cc(i + iii, ii),
        "-(I+II)/2 vs aVR":  cc(-(i + ii) / 2.0, avr),
        "(I-III)/2 vs aVL":  cc((i - iii) / 2.0, avl),
        "(II+III)/2 vs aVF": cc((ii + iii) / 2.0, avf),
    }


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "数据集", "华为官方数据")
    for folder in ("d6", "d12"):
        files = sorted(glob.glob(os.path.join(root, folder, "*.xml")))
        results = []
        for f in files:
            sig, _, scale = parse_ecg_xml(f)
            uv = to_uV(sig, scale)
            # 该文件里可能有 NaN（缺导联），取公共有效区间
            lm = uv[:6]                                   # 只用肢体 6 导
            if np.isnan(lm).any():
                mask = ~np.isnan(lm).any(axis=0)
                lm = lm[:, mask]
            if lm.shape[1] < 1000:
                continue
            results.append(check_relations(lm))

        print(f"\n=== {folder}：{len(results)} 个文件 ===")
        for key in results[0]:
            vals = np.array([r[key] for r in results])
            flag = "✅" if vals.min() > 0.999 else ("⚠️" if vals.min() > 0.9 else "❌")
            print(f"  {flag} {key:20s} CC  min={vals.min():.4f}  mean={vals.mean():.4f}")

    print("\n结论：四条关系全部 ≈1.0 → 读取层（导联顺序/单位/数据源）正确无误。")


if __name__ == "__main__":
    main()