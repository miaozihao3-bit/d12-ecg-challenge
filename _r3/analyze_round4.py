# -*- coding: utf-8 -*-
"""analyze_round4.py — v14（四轮）vs v12（三轮）官方反馈逐人对比。"""
import json
import numpy as np

R3 = r'e:\Users\miao\Downloads\5617赛题一_20261017 (2).json'
R4 = r'c:\Users\miao\.trae-cn\attachments\d9a0e247-df58-46db-87c7-f41c8f49f6f0_317f8aaf-fc80-41f9-9506-0cd3b5df272d_5617 (1)'
LIMB = ('II', 'III', 'aVR', 'aVL', 'aVF')
CHEST = ('V1', 'V2', 'V3', 'V4', 'V5', 'V6')


def load(path):
    d = json.load(open(path, encoding='utf-8'))
    out = {}
    for s in d['subjects']:
        out[s['userid']] = {
            'score': s['score'],
            'gen1': s['tasks']['gen1']['mean_correlation'],
            'leads': {l: s['tasks']['gen1']['leads'][l]['correlation']
                      for l in LIMB + CHEST},
        }
    return d['summary'], out


summ3, r3 = load(R3)
summ4, r4 = load(R4)

print('== 总分 ==')
print(f"三轮(v12): score={summ3['score']:.4f}")
print(f"四轮(v14): score={summ4['score']:.4f}")
delta = summ4['score'] - summ3['score']
print(f"增益: {delta:+.4f}\n")

assert set(r3) == set(r4), "被试集不一致！"
deltas = np.array([r4[s]['gen1'] - r3[s]['gen1'] for s in r3])
print(f"== 逐人增益（gen1，{len(deltas)} 人）==")
print(f"均值 {deltas.mean():+.4f} | 中位 {np.median(deltas):+.4f} | "
      f"min {deltas.min():+.4f} | max {deltas.max():+.4f}")
print(f"正向 {int((deltas > 0.005).sum())} 人 | 平手(|d|<=0.005) "
      f"{int((np.abs(deltas) <= 0.005).sum())} 人 | 回退(<-0.005) "
      f"{int((deltas < -0.005).sum())} 人\n")

print('== 回退被试明细（gen1 降幅 > 0.005）==')
for s in sorted(r3, key=lambda k: r4[k]['gen1'] - r3[k]['gen1'])[:6]:
    dd = r4[s]['gen1'] - r3[s]['gen1']
    print(f"  {s}: {r3[s]['gen1']:.4f} → {r4[s]['gen1']:.4f} ({dd:+.4f})")

print('\n== 高增益被试（前 6）==')
for s in sorted(r3, key=lambda k: r4[k]['gen1'] - r3[k]['gen1'], reverse=True)[:6]:
    dd = r4[s]['gen1'] - r3[s]['gen1']
    print(f"  {s}: {r3[s]['gen1']:.4f} → {r4[s]['gen1']:.4f} ({dd:+.4f})")

print('\n== 三/四轮逐导均值（gen1，50 人）==')
for l in LIMB + CHEST:
    m3 = np.mean([r3[s]['leads'][l] for s in r3])
    m4 = np.mean([r4[s]['leads'][l] for s in r4])
    print(f"  {l}: {m3:.3f} → {m4:.3f} ({m4 - m3:+.3f})")
limb3 = np.mean([np.mean([r3[s]['leads'][l] for s in r3]) for l in LIMB])
limb4 = np.mean([np.mean([r4[s]['leads'][l] for s in r4]) for l in LIMB])
ch3 = np.mean([np.mean([r3[s]['leads'][l] for s in r3]) for l in CHEST])
ch4 = np.mean([np.mean([r4[s]['leads'][l] for s in r4]) for l in CHEST])
print(f"肢体均值 {limb3:.3f} → {limb4:.3f} | 胸导均值 {ch3:.3f} → {ch4:.3f}\n")

s4 = np.array([r4[s]['gen1'] for s in r4])
i = s4.argmin()
sid = list(r4)[int(i)]
print(f"最难被试 {sid} (CC={s4.min():.3f}) 逐导:",
      {l: round(r4[sid]['leads'][l], 2) for l in LIMB + CHEST})
i = s4.argmax()
sid = list(r4)[int(i)]
print(f"最易被试 {sid} (CC={s4.max():.3f})")
print(f"分布: <0.5 {int((s4 < 0.5).sum())} 人 | 0.5-0.8 "
      f"{int(((s4 >= 0.5) & (s4 < 0.8)).sum())} 人 | >=0.8 {int((s4 >= 0.8).sum())} 人")
