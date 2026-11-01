"""prep_ptbxl.py — PTB-XL 预处理：切成与华为数据同格式的 5000 点段

输出 data/ptbxl_d6.npz：
  X6  (n, 6, 5000)   肢体 6 导输入（与华为 d6 任务的输入一致）
  Y   (n, 12, 5000)  12 导标签
  sids (n,)           被试编号（PTB-XL patient_id）

设计决策：
  - PTB-XL 500Hz × 10s = 5000 点/条，与华为任务 OUT_LEN=5000 完全一致，无需重采样
  - 单位 mV；导联顺序 I,II,III,aVR,aVL,aVF,V1..V6（与 models.py LEAD_NAMES 一致）
  - 用官方 fold 划分（fold 0-8 训练，fold 9 测试，patient 无重叠）
  - 目的：同步采集的无伪影数据，先学纯形态映射（华为 d6/d12 两次独立采集，
    基线/幅度伪影污染了学习信号——见 _结论与改进方向.md §8.9）
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PTB_ROOT = os.path.join(HERE, "..", "ptb_xl",
                        "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3")
OUT = os.path.join(HERE, "data", "ptbxl_d6.npz")

# wfdb 的导联名 → 我们的顺序
LEAD_MAP = ["I", "II", "III", "AVR", "AVL", "AVF",
            "V1", "V2", "V3", "V4", "V5", "V6"]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    import wfdb

    df = pd.read_csv(os.path.join(PTB_ROOT, "ptbxl_database.csv"),
                     index_col="ecg_id")
    df["records500_path"] = df.filename_hr.apply(lambda p: os.path.join(PTB_ROOT, p))
    df = df[df.strat_fold <= 9]      # 全部（fold 9 也进，只当额外训练数据）
    print(f"总记录数: {len(df)}")

    X6, Y, sids = [], [], []
    t0 = time.time()
    n_bad = 0
    for i, (ecg_id, row) in enumerate(df.iterrows(), 1):
        try:
            sig, fields = wfdb.rdsamp(row.records500_path)
            # wfdb 返回 (5000, 12)，顺序按 fields['sig_name']
            order = [fields["sig_name"].index(l) for l in LEAD_MAP]
            sig = sig[:, order]                      # (5000, 12) → 我们的导联顺序
            if sig.shape[0] < 5000 or not np.isfinite(sig).all():
                n_bad += 1
                continue
            sig = sig[:5000].astype(np.float32)      # (5000, 12)
            y = sig.T                                 # (12, 5000)
            x6 = y[:6]                                # (6, 5000) 肢体导
            X6.append(x6)
            Y.append(y)
            sids.append(f"PTB{int(row.patient_id):05d}")
        except Exception:
            n_bad += 1
            continue
        if i % 2000 == 0 or i == len(df):
            print(f"  {i}/{len(df)}  已累计 {len(X6)} 段  用时 {time.time()-t0:.0f}s  bad {n_bad}")

    X6 = np.stack(X6)
    Y = np.stack(Y)
    sids = np.array(sids)
    np.savez(OUT, X6=X6, Y=Y, sids=sids)
    print(f"\n已保存 {OUT}")
    print(f"  X6 {X6.shape}  Y {Y.shape}  被试 {len(set(sids.tolist()))} 人")
    print(f"  X6 std: {np.round(X6.std(axis=(0,2)), 4)}")
    print(f"  Y std:  {np.round(Y.std(axis=(0,2)), 4)}")


if __name__ == "__main__":
    main()
