# -*- coding: utf-8 -*-
"""build_whole.py — 方案二 step2 数据：从 raw d12 XML 构建整段数据集。

产出 research_mamba/data/whole_d12.npz：
  X   (N, 1, 60000) µV   —— d12 I 导（输入，与官方 S 协议同源）
  Y   (N, 12, 60000) µV  —— d12 全 12 导（输出/金标准，官方预处理对齐）
  sids (N,)              —— 被试 ID（seed42 20% 验证划分，与 mix1s 可比）

处理链 = 官方口径：parse_d12_xml(1000Hz) → preprocess_signal(100Hz LP+0.3Hz
基线→500Hz) → 截前 60000 点。与 predict_official 生成路径完全对齐。
"""
import os
import sys
import glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                 # d:\obsidian\obsidian\竞赛
SUB = os.path.join(ROOT, "submission")
sys.path.insert(0, SUB)
sys.path.insert(0, ROOT)

from preprocess import preprocess_signal   # 官方预处理参考
RAW = os.path.join(ROOT, "submission", "data", "raw")

# 复用 research_official_v2 的 XML 解析（避免重复实现）
from research_official_v2 import parse_d12_xml, LEADS as _L

OUT = os.path.join(HERE, "data")
N_OUT = 60000


def main():
    os.makedirs(OUT, exist_ok=True)
    xmls = sorted(glob.glob(os.path.join(RAW, "d12", "batch*", "*.xml")))
    xmls = [p for p in xmls if "HNU" in os.path.basename(p)]   # batch1=日期_HNU / batch2=HNU
    print(f"找到 d12 XML {len(xmls)} 份")

    Xs, Ys, sids = [], [], []
    n_skip_short = 0
    for p in xmls:
        base = os.path.basename(p)
        sid = base.split("_")[1] if "_" in base else base.split(".")[0]
        try:
            d12, fs = parse_d12_xml(p)                    # (12, N) µV @1000
        except Exception as exc:
            print(f"  [解析失败] {sid}: {exc}")
            continue
        gold = preprocess_signal(d12.astype(np.float64), float(fs))  # @500
        if gold.shape[1] < N_OUT:
            n_skip_short += 1
            print(f"  [过短] {sid}: {gold.shape[1]} 点 < {N_OUT}，跳过")
            continue
        gold = gold[:, :N_OUT].astype(np.float32)         # (12, 60000)
        Xs.append(gold[0:1])                              # I 导 (1, 60000)
        Ys.append(gold)
        sids.append(sid)
        if len(Xs) % 50 == 0:
            print(f"  ...{len(Xs)} 人")
    print(f"有效 {len(Xs)} 人 | 过短跳过 {n_skip_short}")

    X = np.stack(Xs).astype(np.float32)                   # (N, 1, 60000)
    Y = np.stack(Ys).astype(np.float32)                   # (N, 12, 60000)
    sids_a = np.array(sids)
    print(f"X {X.shape} / Y {Y.shape} / 单位 µV / 500Hz")
    np.savez_compressed(os.path.join(OUT, "whole_d12.npz"),
                        X=X, Y=Y, sids=sids_a)
    print(f"已保存 → {os.path.join(OUT, 'whole_d12.npz')}")


if __name__ == "__main__":
    main()
