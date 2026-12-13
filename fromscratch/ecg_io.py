"""ecg_io.py — Step1：把华为 XML 心电记录读成 numpy 数组（从零手搓版）

只解决一件事：**一个 .xml 文件 → (12导联数组, 采样率, 单位缩放)**。
先把这一层做对、验证对，后面切段/训练/评估才有意义。

华为 XML 的关键结构（自己动手验证过）：
  <AnnotatedECG> 里有一串 <sequence>，每个 <sequence> 代表「一段信号里的一个导联」：
      <sequence>
        <code code="MDC_ECG_LEAD_I"/>          ← 这是哪个导联
        <value xsi:type="SLIST_PQ">
          <origin value="0" unit="uV"/>        ← 基线
          <scale  value="0.1575" unit="uV"/>   ← 整数码 → µV 的缩放因子
          <digits>505 535 550 ...</digits>     ← 真正的采样值（整数码）
        </value>
      </sequence>
  分隔符 <code code="TIME_ABSOLUTE"/> 把文件切成多段：
      段1 = 12 个导联，各约 120505 点（≈120 s @1000 Hz）  ← 我们只要这段
      段2 = 12 个导联，各 1200 点（1.2 s 节律条）          ← 丢弃
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET

import numpy as np

NS = "{urn:hl7-org:v3}"                      # XML 命名空间，所有标签都带这个前缀
LEAD_CODES = [                                # 12 导联标准顺序（XML 里的 code 名）
    "MDC_ECG_LEAD_I", "MDC_ECG_LEAD_II", "MDC_ECG_LEAD_III",
    "MDC_ECG_LEAD_AVR", "MDC_ECG_LEAD_AVL", "MDC_ECG_LEAD_AVF",
    "MDC_ECG_LEAD_V1", "MDC_ECG_LEAD_V2", "MDC_ECG_LEAD_V3",
    "MDC_ECG_LEAD_V4", "MDC_ECG_LEAD_V5", "MDC_ECG_LEAD_V6",
]
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]
FS_DEFAULT = 1000.0                           # 华为心电机器/手表都是 ≈1000 Hz
SCALE_DEFAULT = 0.1575                        # 整数码 → µV


def parse_ecg_xml(path: str, longest: bool = True):
    """读一个 AnnotatedECG XML。

    返回 (sig, fs, scale)：
      sig   : (12, N) float64，单位 µV，导联顺序 = LEAD_NAMES
      fs    : 采样率 Hz（先尝试从 XML 里读，读不到用 1000.0）
      scale : 整数码 → µV 的缩放因子

    关于「一个文件里有多段」的处理：
      每遇到一个 TIME_ABSOLUTE，就认为「当前这一段信号结束了，下面是新一段」。
      同一导联可能出现多次（段1 的 I、段2 的 I），按 longest=True 取最长的那段
      ——也就是我们要的 120 s 那段；短节律条被自动淘汰。
    """
    root = ET.parse(path).getroot()

    segments: list[dict] = []        # [{lead_code: 整数码数组}]
    cur: dict = {}
    for seq in root.iter(NS + "sequence"):
        code_el = seq.find(NS + "code")
        code = code_el.get("code") if code_el is not None else None

        if code == "TIME_ABSOLUTE":                 # 分段标记
            if cur:
                segments.append(cur)
                cur = {}
            continue
        if code not in LEAD_CODES:
            continue                                # 跳过非导联 sequence

        digits_el = seq.find(".//" + NS + "digits")
        if digits_el is None or not digits_el.text:
            continue
        values = np.fromstring(digits_el.text, sep=" ", dtype=np.float64)
        # 同一段内同导联只出现一次；若重复出现，保留更长的（防御性写法）
        if code not in cur or len(values) > len(cur[code]):
            cur[code] = values
    if cur:
        segments.append(cur)

    if not segments:
        raise ValueError(f"没有解析到任何信号序列: {path}")

    seg = max(segments, key=lambda d: max(len(v) for v in d.values())) if longest \
        else segments[0]

    N = max(len(v) for v in seg.values())
    sig = np.full((len(LEAD_CODES), N), np.nan, dtype=np.float64)
    for i, code in enumerate(LEAD_CODES):
        v = seg.get(code)
        if v is not None:
            sig[i, :len(v)] = v
        # 若该导联在本段缺失 → 保持 NaN，不要填 0：
        # 0 会被后续当成“真实的 0 µV 信号”，NaN 才能表达“没有这段数据”。
    return sig, _read_fs(root), _read_scale(root)


def _read_scale(root) -> float:
    """从 <scale value="0.1575" unit="uV"/> 读缩放因子。"""
    for el in root.iter(NS + "scale"):
        v = el.get("value")
        if v:
            return float(v)
    return SCALE_DEFAULT


def _read_fs(root) -> float:
    """采样率的常见两种记法：<value increment="0.001"> 或 GLIST_TS。"""
    for el in root.iter(NS + "increment"):
        v = el.get("value")
        if v and float(v) > 0:
            return 1.0 / float(v)
    for el in root.iter(NS + "GLIST_TS"):
        inc = el.get("increment")
        if inc and float(inc) > 0:
            return 1.0 / float(inc)
    return FS_DEFAULT


def subject_id(path: str) -> str | None:
    """文件名 `20260721-151009_HNU11001.xml` → `HNU11001`。

    配对 d6 与 d12 靠的就是这个编号：同一被试的两次采集，
    文件时间戳不同，但 HNU 编号相同。
    """
    m = re.search(r"(HNU\d+)", os.path.basename(path))
    return m.group(1) if m else None


def to_uV(sig: np.ndarray, scale: float) -> np.ndarray:
    """整数码 → µV。d6/d12/手表 XML 都走这一步。"""
    return sig * scale


# ----------------------------------------------------------------------
# 自己跑一下：读一个 d6 和一个 d12，打印形状、单位、看波形数值
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import glob
    import sys

    # Windows 终端默认 GBK，打不出 µ / 中文，这里强制 UTF-8 输出
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "..", "数据集", "华为官方数据")
    for folder in ("d6", "d12"):
        files = sorted(glob.glob(os.path.join(data_root, folder, "*.xml")))
        path = files[0]
        sig, fs, scale = parse_ecg_xml(path)
        uv = to_uV(sig, scale)
        print(f"\n=== {folder} / {os.path.basename(path)} ===")
        print(f"  形状 {sig.shape}   fs={fs} Hz   scale={scale}")
        print(f"  被试ID={subject_id(path)}   时长={sig.shape[1] / fs:.1f} s")
        for i, name in enumerate(LEAD_NAMES):
            row = uv[i]
            if np.allclose(np.nan_to_num(row), 0):
                print(f"  {name:4s}: 全 0（占位/无信号）")
            else:
                print(f"  {name:4s}: 范围 [{np.nanmin(row):8.1f}, {np.nanmax(row):8.1f}] µV"
                      f"  std={np.nanstd(row):7.1f}")