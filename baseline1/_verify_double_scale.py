"""_verify_double_scale.py — 严格验证：手表标签是否被「双重缩放」

怀疑：prep_watch_data.py 第76行
    m12 = _write_leads_matrix(leads12, LEAD_ORDER_12, 120000) * scale12
而 _write_leads_matrix 内部【已经】乘了 scale=0.1575（注释写明返回 µV），
所以这里又乘了一次 → 标签被缩小到正确的 1/6.35 倍。

危害：RMSE 加分项是按【绝对阈值 70µV】判定的。
      标签若被错误缩小 6.35 倍，RMSE 也随之缩小 → 加分虚高。
      提交到测试集（真值为正常尺度）时，加分可能大幅缩水。

验证方法（不靠巧合，直接从原始 XML 反推）：
  1. 读一个 d12 XML，取其整数码
  2. 算「只乘一次 0.1575」的 std   ← 正确的 µV
  3. 算「乘两次 0.1575」的 std     ← 双重缩放的 µV
  4. 对比两个 npz 里同一被试的 Y，看各自匹配哪一个
"""
from __future__ import annotations

import glob
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NS = "{urn:hl7-org:v3}"
SCALE = 0.1575
D12_DIR = r"D:/obsidian/obsidian/竞赛/数据集/华为官方数据/d12"
D6_NPZ = r"D:/obsidian/obsidian/竞赛/submission/data/d6_d12.npz"
WATCH_NPZ = r"D:/obsidian/obsidian/竞赛/submission/data/watch_d12.npz"

SID = "HNU11001"
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF",
         "V1", "V2", "V3", "V4", "V5", "V6"]


def raw_codes(path):
    """直接取 XML 里的整数码（不做任何缩放）"""
    root = ET.parse(path).getroot()
    out, cur = {}, {}
    for seq in root.iter(NS + "sequence"):
        code_el = seq.find(NS + "code")
        code = code_el.get("code") if code_el is not None else None
        if code == "TIME_ABSOLUTE":
            if cur:
                out = cur if not out else out       # 只要第一段
                cur = {}
            continue
        d = seq.find(".//" + NS + "digits")
        if d is None or not d.text or code not in [f"MDC_ECG_LEAD_{l}" for l in LEADS]:
            continue
        v = np.fromstring(d.text, sep=" ", dtype=np.float64)
        if code not in cur:
            cur[code] = v
    return cur if cur else out


def main():
    f = [p for p in glob.glob(os.path.join(D12_DIR, "*.xml")) if SID in p][0]
    codes = raw_codes(f)
    print(f"原始 XML: {os.path.basename(f)}")
    print(f"整数码条数: {len(codes)}")

    # 取 I 导联的整数码作为基准
    i_code = codes["MDC_ECG_LEAD_I"]
    print(f"\nI 导联整数码 std = {i_code.std():.2f}（这是原始整数码，未缩放）")

    std_once = i_code.std() * SCALE          # 正确：只乘一次
    std_twice = i_code.std() * SCALE * SCALE  # 错误：乘两次
    print(f"  ×0.1575   一次 → std = {std_once:8.2f} µV   （正确）")
    print(f"  ×0.1575²  两次 → std = {std_twice:8.4f} µV   （双重缩放）")
    print(f"  两者相差 {std_once/std_twice:.2f} 倍")

    # ---- 从两个 npz 里取同一被试的 Y，看匹配哪个 ----
    print(f"\n{'='*72}")
    print(f"对照：两个数据集里 {SID} 的标签 Y（切段+重采样后，量级应接近）")
    print("=" * 72)
    print(f"{'导联':6s} {'d6_d12':>12s} {'watch_d12':>12s} {'比值(六导/手表)':>16s}")
    print("-" * 50)

    d6 = np.load(D6_NPZ, allow_pickle=True)
    wa = np.load(WATCH_NPZ, allow_pickle=True)
    m6 = d6["sids"] == SID
    mw = wa["sids"] == SID
    print(f"  {SID} 在 d6 里有 {m6.sum()} 段，在 watch 里有 {mw.sum()} 段\n")

    ratios = []
    for i, n in enumerate(LEADS):
        s6 = d6["Y"][m6, i].std()
        sw = wa["Y"][mw, i].std()
        r = s6 / max(sw, 1e-9)
        ratios.append(r)
        print(f"{n:6s} {s6:12.1f} {sw:12.2f} {r:16.2f}")

    print(f"\n  平均比值 = {np.mean(ratios):.2f}")
    print(f"  1/0.1575 = {1/SCALE:.2f}   ← 若比值≈此值，说明手表多乘了一次 0.1575")

    print(f"\n{'='*72}")
    print("判定")
    print("=" * 72)
    mean_r = np.mean(ratios)
    if abs(mean_r - 1 / SCALE) / (1 / SCALE) < 0.15:
        print(f"  ❌ 确诊：手表标签被【双重缩放】")
        print(f"     六导标签 : 手表标签 = {mean_r:.2f} 倍，与 1/0.1575 = {1/SCALE:.2f} 吻合")
        print(f"     即 watch_d12.npz 的 Y 只有正确 µV 值的 {SCALE:.4f} 倍")
    elif abs(mean_r - 1) < 0.2:
        print(f"  ✅ 两个数据集标签尺度一致（比值 {mean_r:.2f} ≈ 1），无缩放问题")
    else:
        print(f"  ⚠️ 比值 {mean_r:.2f} 既不接近 1 也不接近 {1/SCALE:.2f}，需进一步查")

    # ---- 量化后果：RMSE 加分项的影响 ----
    print(f"\n{'='*72}")
    print("后果量化：若标签被缩小 1/6.35，RMSE 与加分如何变化")
    print("=" * 72)
    rmse_reported = 93.68          # watch v5_3 记录的 RMSE
    factor = 1 / SCALE
    rmse_true = rmse_reported * factor
    print(f"  手表任务记录的 RMSE      = {rmse_reported:8.2f} µV → 加分 {10/(rmse_reported/70):5.2f}/10")
    print(f"  换算回正确尺度 (×{factor:.2f}) = {rmse_true:8.2f} µV → 加分 {10/(rmse_true/70):5.2f}/10")


if __name__ == "__main__":
    main()