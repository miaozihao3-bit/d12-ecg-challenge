# -*- coding: utf-8 -*-
"""analyze_round5.py — v15（五轮）vs v14（四轮）官方反馈逐人对比。"""
import json
import numpy as np

R4 = r'c:\Users\miao\.trae-cn\attachments\d9a0e247-df58-46db-87c7-f41c8f49f6f0_317f8aaf-fc80-41f9-9506-0cd3b5df272d_5617 (1)'
R5 = r'c:\Users\miao\.trae-cn\attachments\4b0e0053-3c53-49a9-9de1-5c80770d2711_8ea697c0-9439-4d00-a67f-72857a8349c0_5617 (2)'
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


summ4, r4 = load(R4)
summ5, r5 = load(R5)

print('== 总分 ==')
print(f"四轮(v14): {summ4['score']:.4f}")
print(f"五轮(v15): {summ5['score']:.4f}")
print(f"增益: {summ5['score'] - summ4['score']:+.4f}\n")

assert set(r4) == set(r5), "被试集不一致！"
deltas = np.array([r5[s]['gen1'] - r4[s]['gen1'] for s in r4])
print(f"== 逐人增益（gen1，{len(deltas)} 人）==")
print(f"均值 {deltas.mean():+.4f} | 中位 {np.median(deltas):+.4f} | "
      f"min {deltas.min():+.4f} | max {deltas.max():+.4f}")
print(f"正向(>0.005) {int((deltas > 0.005).sum())} 人 | 平手(|d|<=0.005) "
      f"{int((np.abs(deltas) <= 0.005).sum())} 人 | 回退(<-0.005) "
      f"{int((deltas < -0.005).sum())} 人\n")

print('== 高增益被试（前 6）==')
for s in sorted(r4, key=lambda k: r5[k]['gen1'] - r4[k]['gen1'], reverse=True)[:6]:
    dd = r5[s]['gen1'] - r4[s]['gen1']
    print(f"  {s}: {r4[s]['gen1']:.4f} → {r5[s]['gen1']:.4f} ({dd:+.4f})")

print('\n== 回退被试明细（若有）==')
for s in sorted(r4, key=lambda k: r5[k]['gen1'] - r4[k]['gen1'])[:3]:
    dd = r5[s]['gen1'] - r4[s]['gen1']
    print(f"  {s}: {r4[s]['gen1']:.4f} → {r5[s]['gen1']:.4f} ({dd:+.4f})")

print('\n== 四/五轮逐导均值（gen1，50 人）==')
for l in LIMB + CHEST:
    m4 = np.mean([r4[s]['leads'][l] for s in r4])
    m5 = np.mean([r5[s]['leads'][l] for s in r5])
    print(f"  {l}: {m4:.3f} → {m5:.3f} ({m5 - m4:+.3f})")
limb5 = np.mean([np.mean([r5[s]['leads'][l] for s in r5]) for l in LIMB])
ch5 = np.mean([np.mean([r5[s]['leads'][l] for s in r5]) for l in CHEST])
limb4 = np.mean([np.mean([r4[s]['leads'][l] for s in r4]) for l in LIMB])
ch4 = np.mean([np.mean([r4[s]['leads'][l] for s in r4]) for l in CHEST])
print(f"肢体均值 {limb4:.3f} → {limb5:.3f} | 胸导均值 {ch4:.3f} → {ch5:.3f}\n")

s5 = np.array([r5[s]['gen1'] for s in r5])
i = s5.argmin()
sid = list(r5)[int(i)]
print(f"最难被试 {sid} (CC={s5.min():.3f})")
print(f"分布: <0.5 {int((s5 < 0.5).sum())} 人 | 0.5-0.8 "
      f"{int(((s5 >= 0.5) & (s5 < 0.8)).sum())} 人 | >=0.8 {int((s5 >= 0.8).sum())} 人")
