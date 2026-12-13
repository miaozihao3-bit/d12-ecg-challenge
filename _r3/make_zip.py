# -*- coding: utf-8 -*-
"""make_zip.py — 打包交付 ZIP（answer_暴食大海獭_赛题一_日期.zip）"""
import os
import zipfile

ROOT = r"d:\obsidian\obsidian\竞赛"
SRC = os.path.join(ROOT, "竞赛提交包_赛题一")
DST = os.path.join(ROOT, "answer_暴食大海獭_赛题一_20261021.zip")

n = 0
with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for dirpath, _, files in os.walk(SRC):
        for f in sorted(files):
            p = os.path.join(dirpath, f)
            arc = os.path.relpath(p, SRC)
            z.write(p, arc)
            n += 1
mb = os.path.getsize(DST) / 1024 / 1024
print(f"ZIP OK: {DST}")
print(f"{n} files, {mb:.1f} MB")

# md5 一致性抽查：EXE 双份（源 dist 与包内）应一致
import hashlib


def md5(p, limit=None):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


exe_pkg = os.path.join(SRC, "参赛程序.exe")
exe_src = os.path.join(ROOT, "submission", "dist", "competitor_build.exe")
m1, m2 = md5(exe_pkg), md5(exe_src)
print(f"EXE md5 包内={m1}")
print(f"EXE md5 源 ={m2}")
print("EXE 一致" if m1 == m2 else "EXE 不一致！！")
