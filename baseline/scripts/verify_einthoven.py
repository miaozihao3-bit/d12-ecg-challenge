"""verify_einthoven.py —— 验证体脂秤6通道是否满足 Einthoven/Goldberger 生理关系
（若满足 → 6通道就是标准肢体导联 I/II/III/aVR/aVL/aVF；不满足 → 是原始电极电位）

对照：d6 的肢体6导（已知是标准导联）应完美通过 → 校准验证方法可信。
"""
import os, sys, glob, csv
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from load_ecg import parse_ecg_xml

DATA = os.path.join("..", "..", "数据集", "华为官方数据")
LEAD6 = ["MDC_ECG_LEAD_I", "MDC_ECG_LEAD_II", "MDC_ECG_LEAD_III",
         "MDC_ECG_LEAD_AVR", "MDC_ECG_LEAD_AVL", "MDC_ECG_LEAD_AVF"]
BS_CH = [1, 2, 9, 10, 11, 12]
PH = 399.856934


def verify(leads_dict, name, scale=1.0):
    """leads_dict: {导联名: (T,) 数组}。验证 3 条生理关系（先去直流）"""
    def g(k):
        v = leads_dict[k]
        if v is None:
            return None
        v = np.asarray(v, dtype=float) * scale
        return v - np.median(v)          # 去直流偏移

    I, II, III = g("I"), g("II"), g("III")
    aVR, aVL, aVF = g("aVR"), g("aVL"), g("aVF")
    if any(x is None for x in [I, II, III, aVR, aVL, aVF]):
        print(f"  [{name}] 缺导联，跳过")
        return
    L = min(len(I), len(II), len(III), len(aVR), len(aVL), len(aVF))
    I, II, III = I[:L], II[:L], III[:L]
    aVR, aVL, aVF = aVR[:L], aVL[:L], aVF[:L]

    def corr(a, b):
        a = a - a.mean(); b = b - b.mean()
        den = np.sqrt((a**2).sum()) * np.sqrt((b**2).sum())
        return float((a * b).sum() / (den + 1e-8))

    print(f"\n=== {name}（{L} 点）===")
    # 关系1: I + III ≈ II
    err1 = np.abs(I + III - II)
    print(f"① I+III vs II:  CC={corr(I + III, II):.4f}  平均残差={err1.mean():.4f}（相对幅值{np.abs(II).mean():.4f}）")
    # 关系2: aVR ≈ -(I+II)/2
    err2 = np.abs(aVR + (I + II) / 2)
    print(f"② aVR vs -(I+II)/2: CC={corr(aVR, -(I + II) / 2):.4f}  平均残差={err2.mean():.4f}")
    # 关系3: aVL ≈ (I - III)/2, aVF ≈ (II + III)/2  （Goldberger）
    err3a = np.abs(aVL - (I - III) / 2)
    err3b = np.abs(aVF - (II + III) / 2)
    print(f"③ aVL vs (I-III)/2: CC={corr(aVL, (I - III) / 2):.4f}  残差={err3a.mean():.4f}")
    print(f"   aVF vs (II+III)/2: CC={corr(aVF, (II + III) / 2):.4f}  残差={err3b.mean():.4f}")


def main():
    # 1. 对照：d6（已知标准导联）
    f6 = [f for f in glob.glob(os.path.join(DATA, "d6", "*.xml")) if "HNU11069" in f]
    if f6:
        leads, scale, _ = parse_ecg_xml(f6[0])
        # XML 里是 MDC_ECG_LEAD_AVR(大写)，统一转成 "I","II","III","aVR","aVL","aVF" 小写a
        ldict = {}
        for ln in ["I", "II", "III", "aVR", "aVL", "aVF"]:
            full = "MDC_ECG_LEAD_" + ln.upper()      # AVR -> MDC_ECG_LEAD_AVR
            ldict[ln] = leads.get(full)
        verify(ldict, "对照: d6 HNU11069（应完美通过）", scale=scale)

    # 2. 体脂秤：通道按 [1,2,9,10,11,12] 假设= I,II,III,aVR,aVL,aVF
    target = None
    for f in glob.glob(os.path.join(DATA, "t体脂秤", "Export", "*.csv")):
        with open(f, encoding="utf-8-sig") as fh:
            if "HNU11069" in fh.readline():
                target = f; break
    if target:
        rows = []
        with open(target, encoding="utf-8-sig") as fh:
            r = csv.reader(fh)
            for row in r:
                if row and row[0].strip().isdigit():
                    rows.append([float(x) for x in row[:13]])
        arr = np.array(rows)
        bs = {}
        for ch, ln in zip(BS_CH, ["I", "II", "III", "aVR", "aVL", "aVF"]):
            col = arr[:, ch].astype(float)
            col[np.abs(col - PH) < 1e-2] = np.nan
            if np.isnan(col).all():
                bs[ln] = None
            else:
                col = np.where(np.isnan(col), np.nanmedian(col), col)
                bs[ln] = col * 1000.0   # mV -> uV
        verify(bs, "体脂秤 HNU11069（假设 通道1,2,9,10,11,12 = I,II,III,aVR,aVL,aVF）")


if __name__ == "__main__":
    main()