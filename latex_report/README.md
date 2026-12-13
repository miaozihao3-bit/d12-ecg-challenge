# 竞赛报告 LaTeX 仓库

把 `报告_赛题一_12导联ECG生成` 的 Word 报告整理成 XeLaTeX 论文仓库，供 `latex-defense-zh` 技能提取并生成 Beamer 答辩稿。

## 结构

```text
latex_report/
├── main.tex                 # 主文件（ctexrep，\include 分章）
├── chapters/
│   ├── 01-overview.tex      # 作品概述
│   ├── 02-method.tex        # 方案设计与实现
│   ├── 03-results.tex       # 测试方案与结果
│   └── 04-conclusion.tex    # 总结与展望
├── figures/                 # 5 幅图（技术路线、消融、信息论上限、分导联、波形）
├── references.bib           # 11 条参考文献
└── README.md
```

## 编译

需要 TeX Live（XeLaTeX、latexmk、ctex、beamer）：

```bash
latexmk -xelatex main.tex
```

或手动：

```bash
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

当前机器缺少 `xelatex`/`latexmk`，所以尚未实编译；仓库结构与提取脚本已验证。

## 用答辩技能

```bash
SKILL_DIR=~/.trae-cn/skills/latex-defense-zh
THESIS=/path/to/latex_report
OUT=/path/to/latex_report/defense

uv run python -B $SKILL_DIR/scripts/extract_thesis.py \
  --thesis $THESIS --out $OUT/inventory.json --json

uv run python -B $SKILL_DIR/scripts/plan_deck.py \
  --inventory $OUT/inventory.json --out $OUT/slide_plan.yaml \
  --minutes 8 --stage defense --theme generic

uv run python -B $SKILL_DIR/scripts/build_deck.py \
  --plan $OUT/slide_plan.yaml --inventory $OUT/inventory.json \
  --out $OUT/deck --compile
```

`plan_deck.py` 生成骨架后，需要把 `〔待填写〕` 替换为结论句、要点与讲稿；`build_deck.py` 会做保真校验，只允许使用本仓库中出现过的图、数字、公式与表体。

## 说明

- 这是**竞赛报告**，不是学位论文；`\documentclass` 未指定 `master`/`doctor`，提取器会把学位标记为 `unknown`。
- 报告中的 d12-I 兜底、官方六轮成绩、49/50 逐人证据均已写入正文，答辩稿可据此生成。
- `\chapter*{成果与交付}` 用于填充答辩框架中的“论文/成果”框，内容为交付程序、官方成绩与复现链。
