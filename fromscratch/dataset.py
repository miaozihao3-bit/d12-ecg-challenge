"""dataset.py — Step4a：把 100 个被试的 XML 切成训练样本并缓存

为什么要缓存：
  解析 200 个 XML（每个 12 导联 × 12 万点）要几分钟。
  切段结果固定不变，缓存成 .npz 后每次训练秒级加载，
  调模型/调超参时才不会被数据准备卡住。

输出 data/d6_d12.npz：
  X6    (n_seg, 6, 5000)   六导输入
  X1    (n_seg, 1, 5000)   单导输入（同一批段的 I 导，本阶段不用，顺手存下）
  Y     (n_seg, 12, 5000)  12 导标签
  sids  (n_seg,)           每段所属被试编号 —— 划分训练/验证必须用它
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecg_io import subject_id                       # noqa: E402
from seg import cut_pairs, load_pair                # noqa: E402

EXCLUDE = {"HNU11067"}     # 官方《ECG生成异常数据说明》标记为「作废」的被试


def build(data_root: str, out_path: str) -> dict:
    d6_dir = os.path.join(data_root, "d6")
    d12_dir = os.path.join(data_root, "d12")

    # d6 与 d12 靠 HNU 编号配对（文件名时间戳不同，编号相同 = 同一被试）
    sids = sorted({subject_id(f) for f in os.listdir(d12_dir) if subject_id(f)})
    sids = [s for s in sids if s not in EXCLUDE]
    print(f"被试数: {len(sids)}（已排除 {sorted(EXCLUDE)}）")

    X6, X1, Y, SID = [], [], [], []
    t0 = time.time()
    for n, sid in enumerate(sids, 1):
        try:
            sig6, sig12 = load_pair(d6_dir, d12_dir, sid)
        except Exception as e:
            print(f"  [跳过] {sid}: {e}")
            continue
        L = min(sig6.shape[1], sig12.shape[1])
        x6, y = cut_pairs(sig6[:6, :L], sig12[:, :L])   # 六导 → 12 导
        if len(x6) == 0:
            print(f"  [跳过] {sid}: 未切出任何段")
            continue
        X6.append(x6)
        X1.append(x6[:, :1, :])                          # 单导任务直接复用 I 导
        Y.append(y)
        SID.extend([sid] * len(x6))
        if n % 20 == 0 or n == len(sids):
            print(f"  {n}/{len(sids)}  已累计 {sum(len(a) for a in X6)} 段  "
                  f"用时 {time.time()-t0:.0f}s")

    X6 = np.concatenate(X6).astype(np.float32)
    X1 = np.concatenate(X1).astype(np.float32)
    Y = np.concatenate(Y).astype(np.float32)
    sids_arr = np.array(SID)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, X6=X6, X1=X1, Y=Y, sids=sids_arr)
    print(f"\n已保存 {out_path}")
    print(f"  X6 {X6.shape}  X1 {X1.shape}  Y {Y.shape}")
    print(f"  被试 {len(set(SID))} 人，段数 {len(X6)}")
    return {"X6": X6, "Y": Y, "sids": sids_arr}


def split_by_subject(sids: np.ndarray, val_frac: float = 0.2, seed: int = 42):
    """**按被试**划分训练/验证。

    ⚠️ 这里是最容易犯的致命错误：如果按「段」随机划分，
       同一个被试的段会同时出现在训练集和验证集里。
       验证段和训练段来自同一颗心脏、同一次采集，模型「见过」它，
       验证分数会虚高，但换到测试集就崩 —— 这叫**数据泄漏**。

    正确做法：先划分被试，再让被试的所有段整体进入对应集合。
    """
    rng = np.random.RandomState(seed)
    uniq = np.array(sorted(set(sids.tolist())))
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    val_sids = set(uniq[:n_val].tolist())
    val_mask = np.array([s in val_sids for s in sids])
    tr_mask = ~val_mask
    assert not (set(sids[tr_mask]) & set(sids[val_mask])), "训练/验证被试有重叠！"
    return tr_mask, val_mask


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    here = os.path.dirname(os.path.abspath(__file__))
    build(os.path.join(here, "..", "数据集", "华为官方数据"),
          os.path.join(here, "data", "d6_d12.npz"))

    # 顺带展示划分结果，确认没泄漏
    d = np.load(os.path.join(here, "data", "d6_d12.npz"))
    tr, va = split_by_subject(d["sids"])
    print(f"\n划分: 训练 {tr.sum()} 段 / {len(set(d['sids'][tr]))} 人   "
          f"验证 {va.sum()} 段 / {len(set(d['sids'][va]))} 人")