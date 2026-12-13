# -*- coding: utf-8 -*-
"""night2.py — 夜间交付链·真正无人值守版（一次启动，全链自动决策）

链：build(200人) → train wn5v2 → eval S → (若S≥0.79) train res+eval → 总结
依据顾问指导：残差头在新主干上重新冻结训练（勿复用旧 v15 权重——数据源不匹配）。

启动：
  python night2.py   （全程自动，最终落盘 night2_summary.txt）
"""
import os
import sys
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ENV = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
SUMMARY = os.path.join(HERE, "night2_summary.txt")


def run(cmd, tag):
    print(f"\n=== [{tag}] {cmd} ===", flush=True)
    r = subprocess.run(cmd, shell=True, env=ENV, cwd=HERE)
    if r.returncode != 0:
        print(f"!!! [{tag}] 失败 exit={r.returncode}", flush=True)
        with open(SUMMARY, "a", encoding="utf-8") as f:
            f.write(f"[FAIL] {tag}: exit {r.returncode}\n")
        sys.exit(1)
    return r


def main():
    with open(SUMMARY, "w", encoding="utf-8") as f:
        f.write("=== night2 夜间交付链 ===\n")

    # 1. 构建 200 人整段数据集
    run(f"{PY} build_whole.py", "build 200人")

    # 2. 重训 WaveNet@5000 整段（200人数据，30ep）
    run(f"{PY} train_win.py --kind wavenet --win 5000 --tag wn5v2 "
        f"--epochs 30 --batch 8", "train wn5v2")

    # 3. S 协议 12 人评估
    eval_out = subprocess.run(
        f"{PY} eval_whole_s.py --kind wavenet --win 5000 --tag wn5v2",
        shell=True, env=ENV, cwd=HERE, capture_output=True, text=True)
    print(eval_out.stdout, flush=True)
    s = eval_out.stdout + eval_out.stderr
    # 提取 gen1 均值
    import re
    m = re.search(r"gen1 = ([+-]?\\d\\.\\d{4})", s)
    gen1 = float(m.group(1)) if m else None
    print(f"[eval] S 协议 gen1 = {gen1}", flush=True)
    with open(SUMMARY, "a", encoding="utf-8") as f:
        f.write(f"train wn5v2 S 协议 gen1 = {gen1}\n")

    # 4. 决策：S≥0.79 → 新主干上训残差头；<0.79 → 回退交付 v15 收官
    if gen1 is not None and gen1 >= 0.79:
        print(f"[决策] S 协议 {gen1} ≥ 0.79 → 整段路线成立，训残差头冲刺", flush=True)
        with open(SUMMARY, "a", encoding="utf-8") as f:
            f.write(f"决策: 整段路线成立，继续训残差头\n")
        run(f"{PY} train_win.py --kind wavenet_res --win 5000 --tag wn5v2r "
            f"--epochs 15 --batch 8 --base-win 5000 --base-tag wn5v2",
            "train res（冻结新主干）")
        eval2 = subprocess.run(
            f"{PY} eval_whole_s.py --kind wavenet_res --win 5000 "
            f"--tag wn5v2r",
            shell=True, env=ENV, cwd=HERE, capture_output=True, text=True)
        print(eval2.stdout, flush=True)
        m2 = re.search(r"gen1 = ([+-]?\\d\\.\\d{4})", eval2.stdout + eval2.stderr)
        gen1r = float(m2.group(1)) if m2 else None
        with open(SUMMARY, "a", encoding="utf-8") as f:
            f.write(f"train res S 协议 gen1 = {gen1r}\n")
    else:
        msg = (f"[决策] S 协议 {gen1} < 0.79 → 整段路线在数据量约束下不可行，"
               f"回退交付 v15（0.7988）收官，整段方向归入答辩展望")
        print(msg, flush=True)
        with open(SUMMARY, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    with open(SUMMARY, "a", encoding="utf-8") as f:
        f.write("=== night2 完成 ===\n")
    print(f"\n夜间链完成，总结 → {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
