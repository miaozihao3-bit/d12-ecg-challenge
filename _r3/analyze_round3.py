# -*- coding: utf-8 -*-
"""analyze_round3.py — 三轮逐导分解：找剩余迭代空间。"""
import json
import numpy as np

d = json.load(open(r'e:\Users\miao\Downloads\5617赛题一_20261017 (2).json', encoding='utf-8'))
subs = d['subjects']
LIMB = ('II', 'III', 'aVR', 'aVL', 'aVF')
CHEST = ('V1', 'V2', 'V3', 'V4', 'V5', 'V6')
t = 'gen1'
leads = {l: np.array([s['tasks'][t]['leads'][l]['correlation'] for s in subs]) for l in LIMB + CHEST}
print('== 三轮 gen1 逐导（50人） ==')
for l in LIMB + CHEST:
    print(f'  {l}: {leads[l].mean():.3f}')
limb_m = np.mean([leads[l].mean() for l in LIMB])
chest_m = np.mean([leads[l].mean() for l in CHEST])
print(f'肢体均值 {limb_m:.3f} | 胸导均值 {chest_m:.3f}')
print()

scores = np.array([s['tasks'][t]['mean_correlation'] for s in subs])
i = int(scores.argmin())
s = subs[i]
print(f'最难被试 {s["userid"]} (CC={scores[i]:.3f}) 逐导:',
      {l: round(s['tasks'][t]['leads'][l]['correlation'], 2) for l in LIMB + CHEST})
i = int(scores.argmax())
s = subs[i]
print(f'最易被试 {s["userid"]} (CC={scores[i]:.3f}) 逐导:',
      {l: round(s['tasks'][t]['leads'][l]['correlation'], 2) for l in LIMB + CHEST})
