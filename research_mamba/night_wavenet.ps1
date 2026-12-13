# -*- coding: utf-8 -*-
"""night_wavenet.ps1 — 夜间交付序列：三窗长 WaveNet 整段评估（串行自动跑）。

1. WaveNet@5000  ×30ep（基线完整上限）
2. WaveNet@20000 ×30ep（窗口长度效应）
3. WaveNet@60000 ×30ep（整段训练——真正的赌注，batch=2 控内存）

每步自动早停（patience 10）；完成后各自落盘 results txt。
对照（整段评估口径）：冒烟 2ep 基线已 0.8099 > 交付官方 0.7988。
"""
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$py = "python"

Write-Host "=== [1/3] WaveNet@5000 完整基线 30ep ===" -ForegroundColor Cyan
& $py train_win.py --kind wavenet --win 5000 --tag wn5 --epochs 30 --batch 8
if ($LASTEXITCODE -ne 0) { Write-Host "step1 失败 exit=$LASTEXITCODE"; exit 1 }

Write-Host "=== [2/3] WaveNet@20000 30ep ===" -ForegroundColor Cyan
& $py train_win.py --kind wavenet --win 20000 --tag wn20 --epochs 30 --batch 4
if ($LASTEXITCODE -ne 0) { Write-Host "step2 失败 exit=$LASTEXITCODE"; exit 1 }

Write-Host "=== [3/3] WaveNet@60000 整段训练 30ep ===" -ForegroundColor Cyan
& $py train_win.py --kind wavenet --win 60000 --tag wn60 --epochs 30 --batch 2
if ($LASTEXITCODE -ne 0) { Write-Host "step3 失败 exit=$LASTEXITCODE"; exit 1 }

Write-Host "=== 三窗全完成 ===" -ForegroundColor Green
