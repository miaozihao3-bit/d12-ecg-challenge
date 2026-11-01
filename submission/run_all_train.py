"""run_all_train.py — 顺序训练最终 8 个模型（v2 配方：+对数方差幅度匹配）

训练集：six2twelve（3058段/727段）、single2twelve（同库 I 导）、tzc2twelve（490段/139段）
epochs=60，早停 patience=25，seed 0/1，tag=v2
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
LOG = os.path.join(HERE, "results", "train_log_v2.txt")

JOBS = [
    # (task, kind, seed)
    ("six2twelve",    "wavenet_e",  0),   # 主模型：Einthoven 头
    ("six2twelve",    "wavenet_e",  1),   # 主模型 seed1（集成）
    ("six2twelve",    "wavenet_se", 0),   # 主模型：E+肢体直连（集成）
    ("six2twelve",    "wavenet_se", 1),   # 主模型 seed1（集成）
    ("six2twelve",    "wavenet",    0),   # 消融对照：标准 WaveNet
    ("single2twelve", "wavenet_e",  0),   # 单导主模型
    ("single2twelve", "wavenet_e",  1),   # 单导主模型 seed1
    ("tzc2twelve",    "wavenet_se", 0),   # 体脂秤域模型
]


def main():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    for task, kind, seed in JOBS:
        tag = "v2"
        cmd = [PY, os.path.join(HERE, "train.py"),
               "--task", task, "--kind", kind, "--seed", str(seed),
               "--epochs", "60", "--tag", tag]
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{stamp}] START {kind}_{task}_{seed}")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"\n[{stamp}] START {kind}_{task}_{seed}\n")
        r = subprocess.run(cmd, cwd=HERE)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{stamp}] DONE {kind}_{task}_{seed} exit={r.returncode}")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"[{stamp}] DONE {kind}_{task}_{seed} exit={r.returncode}\n")
    print("全部训练完成")


if __name__ == "__main__":
    main()
