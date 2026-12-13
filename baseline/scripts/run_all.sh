#!/bin/bash
# run_all.sh —— 一键跑阶段② CNN + Transformer 的训练与评估
# 用法: bash run_all.sh  （在 scripts/ 目录下执行）

cd "$(dirname "$0")"

for task in single2twelve six2twelve; do
  echo "===== CNN  $task ====="
  python train.py --model cnn --task "$task" || echo "CNN $task 失败"
  python evaluate.py --model cnn --task "$task" || echo "evaluate CNN $task 失败"

  echo "===== Transformer  $task ====="
  python train.py --model transformer --task "$task" || echo "Transformer $task 失败"
  python evaluate.py --model transformer --task "$task" || echo "evaluate Transformer $task 失败"
done

echo "===== 全部完成，结果在 ../results/ ====="