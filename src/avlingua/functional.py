"""底层数值算子。

本框架的核心刻意保持纯 NumPy 实现，这样在没有 GPU、没有 PyTorch、
甚至没有网络的机器上也能完整跑通「音视频编码器 → 投影器 → 大语言模型」
的前向流程。所有可选的 torch 后端都复用这里定义的语义，以保证两条
实现路径给出一致的形状与数值约定。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

__all__ = [
    "gelu",
    "l2_normalize",
    "layer_norm",
    "linear",
    "scaled_dot_product_attention",
    "softmax",
]


def gelu(x: FloatArray) -> FloatArray:
    """GELU 激活的 tanh 近似，与 GPT/BERT 系列一致。"""
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * np.power(x, 3))))


def softmax(x: FloatArray, axis: int = -1) -> FloatArray:
    """数值稳定的 softmax：先减去最大值再取指数。"""
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def layer_norm(
    x: FloatArray,
    gamma: FloatArray | None = None,
    beta: FloatArray | None = None,
    eps: float = 1e-5,
) -> FloatArray:
    """在最后一维上做层归一化。gamma/beta 缺省时退化为标准化。"""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    normed = (x - mean) / np.sqrt(var + eps)
    if gamma is not None:
        normed = normed * gamma
    if beta is not None:
        normed = normed + beta
    return normed


def linear(x: FloatArray, weight: FloatArray, bias: FloatArray | None = None) -> FloatArray:
    """仿射变换 ``x @ weight.T + bias``，权重按 (out, in) 存放。"""
    out = x @ weight.T
    if bias is not None:
        out = out + bias
    return out


def scaled_dot_product_attention(
    query: FloatArray,
    key: FloatArray,
    value: FloatArray,
    mask: FloatArray | None = None,
) -> FloatArray:
    """标准缩放点积注意力。

    query: (..., Lq, d)，key/value: (..., Lk, d)。返回 (..., Lq, d)。
    mask 为可加性掩码（被屏蔽位置取 ``-inf``），形状可广播到打分矩阵。
    """
    d = query.shape[-1]
    scores = query @ np.swapaxes(key, -1, -2) / np.sqrt(d)
    if mask is not None:
        scores = scores + mask
    weights = softmax(scores, axis=-1)
    return weights @ value


def l2_normalize(x: FloatArray, axis: int = -1, eps: float = 1e-12) -> FloatArray:
    """沿给定轴做 L2 归一化，常用于对比检索前的向量整理。"""
    norm = np.sqrt(np.sum(np.square(x), axis=axis, keepdims=True))
    return x / np.maximum(norm, eps)
