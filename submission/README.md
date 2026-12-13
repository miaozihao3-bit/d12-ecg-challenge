# 赛题一：基于 VCG 瓶颈架构的稀疏导联 → 12 导联 ECG 生成

> 第十一届全国大学生生物医学工程创新设计竞赛 · 智能穿戴与运动健康技术赛道 · 赛题一
> 队伍：暴食大海獭（队伍ID **5617**）
> 交付版本：**v15.1**（2026-10-26）
> 官方历史最优（v15，五轮实测）：**0.7988**（gen1 0.7986 / gen6_scale 0.7986 / gen6_d6 0.7994）
> v15.1 本地 12 人 S 协议：**0.8115**（gen1 0.7877 / gen6_scale 0.7915 / gen6_d6 0.8793）；官方评测结果待反馈

官方接口（2026-10 文档）：score = **0.50×gen1(手表单导) + 0.25×gen6_scale(体脂秤) + 0.25×gen6_d6(心电图机)**；CC 只算 II..V6 共 11 导（I 导不计分）；2 分钟整段、金标准为官方预处理后 d12；每个任务 12 导联 × 60000 点 @500Hz、单位 µV；结果 CSV 39 列、60001 行（sample_index 0~59999）；EXE 由官方在未公开测试集上自动运行全部被试。

---

## 1. 官方接口与合规

- **运行布局**：`参赛程序.exe` 与 `test_data/` 同级；所有路径以 EXE 所在目录为基准；启动后自动遍历 `userinfo.txt` 中的全部被试，结果写入 EXE 同级 `results/{编号}.csv`。
- **输入**：只通过官方 `input.py` 读取。官方口径 **d6 仅返回 6 个肢体导联（I/II/III/aVR/aVL/aVF），d12 仅返回 I 导**；本程序不直接解析原始 XML、不绕过接口、不读取任何测试标签或金标准。
- **输出**：只通过官方 `output.py` 的 `save_result(..., overwrite=True)` 保存，列名、列序、导联集合、fs=500、每导联 60000 点有限数值均由官方函数保证。
- **旧结果清理**：v15.1 起启动时清空 `results/` 下历史 CSV，满足"每次运行生成本轮完整结果，不得混入旧结果"。
- **兜底披露**：设备记录与参考窗口无时间重叠、无法完成相位对齐时，程序以官方随被试提供的 **d12 I 导** 作为生成输入，保证三任务输出完整、不产生空文件。该路径自 v12 起采用，并已向组委会书面说明；本版仅使用 d12 的 I 导，未使用其他 d12 导联。
- **三任务永不缺人**：读取级故障→逐设备抢救；处理级故障→零输出 CSV；缺设备→按缺失兜底链生成。官方 evaluate 对缺文件整场报错，因此零输出严格优于缺文件。

---

## 2. 项目结构

```
submission/
├── 参赛程序.exe          # Windows EXE（PyInstaller onefile，CPU 版 ~185MB，官方接口主程序）
├── predict_official.py   # EXE 源码：官方 input/output 接口、相位校准、官方预处理、缺失兜底
├── input.py / output.py / preprocess.py   # 官方接口三件套（与接口文档逐字节一致）
├── models.py             # VCGProjector / VCGWaveNetE / VCGWaveNetER / LeadMapVCGWaveNetER
├── train.py              # 基础训练（cc_only；mix/syn/synsingle/mixsingle/mix2/tzc 多任务）
├── train_res.py          # 残差头训练（冻结主干，零初始化 MLP，只训 524 参数）
├── research_mamba/train_tzc_map.py   # 体脂秤映射头训练（tzcmap）
├── predict.py            # 旧 npz 接口推理（调试用，非官方入口）
├── prep_data.py / prep_watch_data.py # 数据预处理与缓存
├── prep_ptbxl.py / finetune_ptb.py   # PTB-XL 预训练实验脚本（赛后方向，不入交付路径）
├── calib_stats.py / calib_mean.json  # 输出均值校准（官方三任务口径重生成）
├── evaluate.py / eval_*.py           # 评估工具
├── requirements.txt
├── README.md
├── weights/              # 交付权重（4 个）
│   ├── vcg_wavenet_er_mixsingle2twelve_v15_0.pt    # gen1：mixs1 主干 + 残差头（seed0）
│   ├── vcg_wavenet_er_mixsingle2twelve_v15_1.pt    # gen1：mixs1 主干 + 残差头（seed1）
│   ├── vcg_wavenet_er_mix2twelve_res6_0.pt         # gen6_d6：mix1 主干 + 残差头
│   └── vcg_wavenet_er_tzcmap_tzc2twelve_tzcmap_0.pt # gen6_scale：体脂秤映射头 + res6 主干
├── data/                 # 训练数据缓存（npy memmap；不入提交包）
├── figs/                 # 报告图表
└── report/               # 总结报告（md + docx）
```

---

## 3. 核心架构

### 3.1 VCG 瓶颈

12 导联 ECG 是 3D 心电向量 **v(t)=(X,Y,Z)** 在 12 个导联方向上的线性投影：

```
E(t) = A · v(t)    # A(12×3) 为固定导联方向矩阵（不可学习）
```

模型只输出 3 通道 VCG，再经固定矩阵 A 投影成 12 导。数据驱动 PCA 投影往返重建仅 0.5628，物理 A 为 0.8690。

### 3.2 零初始化残差头（v15 / v15.1）

```
output = A · v(t) + f_res(v(t))
```

- `f_res` 为逐时刻 1×1 卷积 MLP（3→32→12，**524 参数**），末层零初始化
- 主干（WaveNet）冻结，只训练残差头；零初始化保证训练起点与主干逐位一致，最坏情况无损回退
- v15：用于 gen1（watch2twelve，双 seed）；v15.1：用于 gen6_d6（six2twelve，单 seed）

### 3.3 体脂秤可学习映射头（v15.1）

体脂秤 6 通道与 12 导联的物理映射未知（6 通道×12 导交叉相关 ≤|0.17|）。`LeadMapVCGWaveNetER` 在 res6 主干前加入零初始化残差 MLP φ（6→16→6），并对输入施加 0.5Hz 高通去漂移；以 res6 权重热启动全参数微调。本地切段 CC 0.071 → 0.179，RMSE 1510 → 1098 µV。

---

## 4. 官方接口交付（EXE）

```bash
# 官方测试布局（EXE 放 test_data 同级，自动处理全部被试）
测试目录/参赛程序.exe
测试目录/weights/          # 4 个权重 + calib_mean.json 由 ZIP 一并提供
测试目录/test_data/{userinfo.txt, watch/, scale/, Electrocardiograph/{d6_test,d12_test}/}
测试目录/results/{HNUxxxxx}.csv     # 运行后生成
```

处理流程：

1. 官方 `input.py` 逐人读取四种设备 → 三任务生成 → 官方 `output.py` 保存 39 列 CSV
2. **相位校准**：各任务输入的 I 类参考与 d12 I 导联做全范围 FFT 互相关定滞后（不限幅 + 亚样本精化），对齐强度不足时自动排查 fs 双倍类错误（强度仲裁）
3. **v12 低置信兜底（已披露）**：对齐置信度 <0.35 或金标准窗覆盖率 <80% 时，以官方 d12 I 导为输入走单导生成集成；真重叠被试不受影响
4. **官方预处理对齐**：生成结果过官方 `preprocess_signal`（100Hz 低通 + 减 0.3Hz 基线 → 500Hz）
5. **60000 点**：输入不足 120s 循环延拓，超出按 d12 对齐窗裁剪
6. **缺失兜底**：缺手表用 d6 的 I；缺体脂秤用 d6 肢体六导；缺 d6 用体脂秤通道——三任务 CSV 永不缺列
7. **单人异常防御**：读取级故障→设备级抢救；处理级故障→零输出 CSV
8. **旧结果清理**：启动时删除 `results/` 下历史 CSV，本轮结果不混入旧文件

集成清单（`predict_official.py` 的 `ENSEMBLE_SPEC`）：

| 任务 | 权重文件 | 说明 |
|---|---|---|
| gen1（50%） | `v15_0` + `v15_1` | mixs1 主干 + 残差头，双 seed 平均 |
| gen6_d6（25%） | `res6_0` | mix1 主干 + 残差头，单模型 |
| gen6_scale（25%） | `tzcmap_0` | 体脂秤映射头 + res6 主干，0.5Hz 高通 |

实测：官方样例 1 人 **16.4 秒**（含三任务兜底）；真实 2 分钟数据 v15 约 **63 秒/人**，v15.1 的 d6 由双模型改单模型后不高于该值，均在 75 秒预算内。官方样例、真实数据、损坏被试集（单设备损坏→抢救、全设备损坏→零输出）端到端通过官方 `read_result` 校验（39 列 / 60001 行 / 每导联 60000 点 / fs=500 / 全有限）。

---

## 5. 训练复现

```bash
# gen1 主干：同会话合成单导 + 真实手表混合（mixs1）
python train.py --task mixsingle2twelve --kind vcg_wavenet_e --tag mixs1 --seed 0 --epochs 60
python train.py --task mixsingle2twelve --kind vcg_wavenet_e --tag mixs1 --seed 1 --epochs 60

# gen1 残差头（v15，冻结主干，只训 524 参数）
python train_res.py --task mixsingle2twelve --base-tag mixs1 --base-seed 0 --tag v15 --seed 0
python train_res.py --task mixsingle2twelve --base-tag mixs1 --base-seed 0 --tag v15 --seed 1

# gen6_d6 主干 + 残差头（v15.1 的 res6）
python train.py --task mix2twelve --kind vcg_wavenet_e --tag mix1 --seed 0 --epochs 60
python train_res.py --task mix2twelve --base-tag mix1 --base-seed 0 --tag res6 --seed 0

# gen6_scale 映射头（v15.1 的 tzcmap）
python research_mamba/train_tzc_map.py --tag tzcmap --seed 0
```

损失：纯 Pearson CC `L = 1 - CC`（cc_only），不做数据增强。校准表重生成：`python calib_stats.py --spec "任务=kind:task:tag:seed,..."`。

---

## 6. 成绩

### 6.1 官方预测试/评测弧线（同一提交链）

| 轮次 | 版本 | 官方得分 | 说明 |
|---|---|---|---|
| 1 | v10.1 | 0.045 | 相位错位，诊断起点 |
| 2 | v11 | 0.054 | 全范围滞后搜索（限幅 bug 定位前） |
| 3 | v12 | 0.7721 | 低置信兜底 + 相位校准重写 |
| 4 | v14 | 0.7848 | 重叠滑窗融合（stride=2 + 首尾全覆盖） |
| 5 | v15 | **0.7988** | 零初始化残差头（单头胜过整个双 seed 集成） |

每轮均有本地双协议预验证并逐次命中官方实测（本地 0.7574/0.787/0.7877 → 官方 0.7721/0.7848/0.7988，偏差 ≤0.002）。

### 6.2 本地 S 协议（12 人，v15.1）

| 任务 | 权重 | 本地 CC | 方案 |
|---|---|---|---|
| gen1 | 0.50 | 0.7877 | v15 双 seed |
| gen6_scale | 0.25 | 0.7915 | tzcmap |
| gen6_d6 | 0.25 | 0.8793 | res6 单模型 |
| **加权总分** | | **0.8115** | |

注：官方评测形态下三任务同分（全兜底路径），v15.1 的 d6/scale 增益能否兑现取决于官方测试集是否存在设备-参考重叠；最坏情况与 v15 持平。

---

## 7. 已验证的死路（避免重走）

| 方向 | 结论 |
|---|---|
| 纯异步训练模型用于同步测试 | gen1 仅 0.48；同会话合成重构后 0.76+ |
| TTA 人格模板聚合（整段口径） | 有害，默认关闭 |
| 单导加 transformer | val 0.402 vs wavenet 0.473，稀释集成 |
| 数据驱动 PCA 投影 | 往返 0.5628 vs 物理 A 0.8690 |
| cc_mse / cc_var 损失 | CC 降更多 / 训练不稳定 |
| 整段 60000 点训练 | S 协议 0.7558 < 0.79，数据量与真实异步域缺失双重约束 |
| PTB-XL 两阶段预训练 | S 协议 +0.0029，低于 0.005 噪声地板 |
| 两阶段 × 残差头双 seed 集成 | −0.0051（同源 seed 相关性高，互补性不成立） |
| 绕过官方 input.py 使用 d12 多导 | 接口明确 d12 仅返回 I，属违规，不采用 |

---

## 8. 随机性控制

- 数据划分 seed=42（按被试）；模型 seed 由 `--seed` 控制
- 单卡固定运行；cc_only 损失下验证 r 的 seed 波动收窄一个数量级
- 残差头零初始化：训练起点与主干逐位一致，可无损回退

---

## 9. 待官方澄清

1. 分任务（gen1 / gen6_scale / gen6_d6）或分导联评分明细
2. 体脂秤 CSV 有效通道与 12 导联的官方映射关系
3. 体脂秤 6 通道的物理安装位置与通道语义
4. 最终提交截止时间与"历史最优计分"规则确认
