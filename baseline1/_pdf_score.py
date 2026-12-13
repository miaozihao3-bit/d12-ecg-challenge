"""_pdf_score.py — 从赛题 PDF 里抽出评分规则原文（核实「RMSE 加分是否只有六导有」）"""
from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.stdout.reconfigure(encoding="utf-8")

pdfs = []
for dirpath, _dirs, files in os.walk(ROOT):
    for f in files:
        if f.lower().endswith(".pdf"):
            pdfs.append(os.path.join(dirpath, f))
print("找到 PDF：")
for p in pdfs:
    print("   ", p)

reader = None
for mod in ("pypdf", "PyPDF2", "fitz", "pdfminer.high_level"):
    try:
        if mod == "fitz":
            import fitz  # type: ignore
            reader = ("fitz", fitz)
        elif mod == "pdfminer.high_level":
            from pdfminer.high_level import extract_text  # type: ignore
            reader = ("pdfminer", extract_text)
        else:
            m = __import__(mod)
            reader = (mod, m.PdfReader)
        print(f"\n使用 {mod} 解析")
        break
    except Exception as e:  # noqa: BLE001
        print(f"  {mod} 不可用: {e}")

if not reader:
    print("\n没有可用的 PDF 解析库。")
    raise SystemExit(0)

for p in pdfs:
    print("\n" + "=" * 70)
    print(os.path.basename(p))
    print("=" * 70)
    try:
        if reader[0] == "fitz":
            doc = reader[1].open(p)
            text = "\n".join(page.get_text() for page in doc)
        elif reader[0] == "pdfminer":
            text = reader[1](p)
        else:
            doc = reader[1](p)
            text = "\n".join((pg.extract_text() or "") for pg in doc.pages)
    except Exception as e:  # noqa: BLE001
        print("  解析失败:", e)
        continue
    # 只打印含评分关键词的段落
    keys = ["评分", "得分", "加分", "RMSE", "均方根", "相关系数", "准确性", "总分"]
    for block in re.split(r"\n(?=\s*\n)", text):
        b = block.strip()
        if b and any(k in b for k in keys):
            print("-" * 60)
            print(b[:1500])
