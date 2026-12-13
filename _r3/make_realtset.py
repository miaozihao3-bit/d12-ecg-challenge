# -*- coding: utf-8 -*-
"""make_realtset.py — 构造 EXE 真实数据测试集（CPU 耗时 + 鲁棒性验证）

产出 _r3/exe_realtset/test_data/：
  HNU11001：完整四件套（watch/scale/d6/d12 真实 2 分钟级数据）
  HNU99999：损坏被试（d12 XML 截断，其余缺失）——验证读取级故障 → 抢救 → 缺失兜底链
"""
import os
import shutil
import glob

ROOT = r"d:\obsidian\obsidian\竞赛"
RAW = os.path.join(ROOT, "submission", "data", "raw")
OUT = os.path.join(ROOT, "_r3", "exe_realtset", "test_data")

SID = "HNU11001"


def main():
    for sub in ("watch/" + SID, "scale",
                "Electrocardiograph/d6_test", "Electrocardiograph/d12_test"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    # ---- watch：解压后的真实记录 ----
    wdir = os.path.join(ROOT, "数据集", "华为官方数据", "手表ECG", "extracted", SID)
    txts = sorted(glob.glob(os.path.join(wdir, "*.txt")))
    for t in txts:
        shutil.copy2(t, os.path.join(OUT, "watch", SID, os.path.basename(t)))
    print(f"watch: {len(txts)} 条")

    # ---- scale：按 CSV header 被试ID 匹配 ----
    n_scale = 0
    for f in glob.glob(os.path.join(RAW, "tzc", "batch*", "*.csv")):
        try:
            with open(f, encoding="utf-8-sig") as fh:
                head = fh.read(2000)
        except (UnicodeError, OSError):
            continue
        if SID in head:
            shutil.copy2(f, os.path.join(OUT, "scale", f"{SID}.csv"))
            n_scale += 1
    print(f"scale: {n_scale} 份")

    # ---- d6 / d12：真实 XML（同步 2 分钟级） ----
    for kind in ("d6", "d12"):
        hits = glob.glob(os.path.join(RAW, kind, "batch*", f"*{SID}.xml"),
                         recursive=True)
        assert hits, f"{kind} XML 未找到（{SID}）"
        shutil.copy2(hits[0], os.path.join(
            OUT, "Electrocardiograph", f"{kind}_test", f"{SID}.xml"))
        print(f"{kind}: {os.path.basename(hits[0])} ({os.path.getsize(hits[0])//1024}KB)")

    # ---- 损坏被试：截断的 d12 XML ----
    bad = os.path.join(OUT, "Electrocardiograph", "d12_test", "HNU99999.xml")
    with open(bad, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0"?>< WileyDocument><' )   # 截断：解析必败
    print("bad subject: HNU99999 截断 XML 已就位")

    # ---- userinfo ----
    with open(os.path.join(OUT, "userinfo.txt"), "w", encoding="utf-8") as f:
        f.write("externalid,height,weight,age,gender\n")
        f.write(f"{SID},170,65,30,男\n")
        f.write("HNU99999,170,65,30,男\n")
    print("userinfo.txt: 2 被试")

    # ---- 输入规模统计（换算 CPU 耗时系数用） ----
    for t in txts:
        n_lines = sum(1 for _ in open(t, encoding="utf-8", errors="ignore"))
        print(f"  watch {os.path.basename(t)}: {n_lines} 行")


if __name__ == "__main__":
    main()
