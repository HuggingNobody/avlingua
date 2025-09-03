"""时序池化工具。

在把逐帧特征喂给投影器之前，常先做一次时间维的聚合以压缩长度。
这里提供均值池化与注意力池化两种策略，二者都返回 (K, D) 的短序列。
"""

from __future__ import annotations

import numpy as np

from ..functional import softmax
from ..types import FloatArray

__all__ = ["attentive_pool", "mean_pool"]


def mean_pool(features: FloatArray, num_segments: int) -> FloatArray:
    """把 (T, D) 均分成 ``num_segments`` 段并对每段取均值。"""
    if features.ndim != 2:
        raise ValueError("features 必须是 2 维 (T, D)")
    if num_segments <= 0:
        raise ValueError("num_segments 必须为正")
    chunks = np.array_split(features, min(num_segments, features.shape[0]), axis=0)
    return np.stack([c.mean(axis=0) for c in chunks])


def attentive_pool(features: FloatArray, query: FloatArray) -> FloatArray:
    """用单个查询向量对 (T, D) 做注意力加权求和，返回 (1, D)。"""
    if query.shape[-1] != features.shape[-1]:
        raise ValueError("query 维度必须与特征维度一致")
    scores = features @ query / np.sqrt(features.shape[-1])
    weights = softmax(scores, axis=0)
    pooled = (weights[:, None] * features).sum(axis=0, keepdims=True)
    return pooled
