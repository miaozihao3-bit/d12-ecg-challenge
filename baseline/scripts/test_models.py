"""test_models.py —— 阶段②两个模型的形状与数值测试"""
import torch
from models import CNNBaseline, MiniTransformer


def _std_check(model, n_in):
    """统一检查：forward(x) 输出 (batch,12,5000) 且有限"""
    x = torch.randn(2, n_in, 5000)
    y = model(x)
    assert y.shape == (2, 12, 5000), f"输出形状应 (2,12,5000)，实际 {y.shape}"
    assert torch.isfinite(y).all(), "输出不应含 NaN/Inf"


def test_cnn_single():
    _std_check(CNNBaseline(1), 1)


def test_cnn_six():
    _std_check(CNNBaseline(6), 6)


def test_transformer_single():
    _std_check(MiniTransformer(1), 1)


def test_transformer_six():
    _std_check(MiniTransformer(6), 6)


def test_cnn_param_count():
    """CNN v2 参数量应适中（<50万），CPU 可跑（v2 解码器使其略超 v1 的 10 万）"""
    n = sum(p.numel() for p in CNNBaseline(1).parameters())
    assert n < 500_000, f"CNN v2 参数过多: {n}"


def test_transformer_param_count():
    """Transformer 参数量应 <50万"""
    n = sum(p.numel() for p in MiniTransformer(1).parameters())
    assert n < 500_000, f"Transformer 参数过多: {n}"