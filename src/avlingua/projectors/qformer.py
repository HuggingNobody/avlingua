"""Q-Former 风格的查询重采样投影器。

用一组可学习的查询向量对编码器特征做交叉注意力，把变长的 (T, D_in)
序列压缩成固定 M 个 (M, D_out) 查询 token。这正是 BLIP-2 / Video-LLaMA
用来「桥接冻结视觉编码器与冻结 LLM」的核心组件。这里给出单层、纯 NumPy
的确定性前向实现：结构是 ``交叉注意力 -> 残差 LN -> 前馈 -> 残差 LN``。
"""

from __future__ import annotations

import numpy as np

from ..functional import gelu, layer_norm, linear, scaled_dot_product_attention
from ..types import FloatArray
from .base import BaseProjector

__all__ = ["QFormerProjector"]


class QFormerProjector(BaseProjector):
    """可学习查询 + 交叉注意力的序列重采样器。"""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_query_tokens: int = 32,
        num_heads: int = 4,
        ffn_mult: int = 4,
        seed: int = 0,
    ) -> None:
        super().__init__(input_dim, output_dim)
        if output_dim % num_heads != 0:
            raise ValueError("output_dim 必须能被 num_heads 整除")
        self.num_query_tokens = num_query_tokens
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads

        self.queries = self._init_weight((num_query_tokens, output_dim), seed)
        self.w_q = self._init_weight((output_dim, output_dim), seed + 1)
        self.w_k = self._init_weight((output_dim, input_dim), seed + 2)
        self.w_v = self._init_weight((output_dim, input_dim), seed + 3)
        self.w_o = self._init_weight((output_dim, output_dim), seed + 4)
        hidden = output_dim * ffn_mult
        self.w_ff1 = self._init_weight((hidden, output_dim), seed + 5)
        self.w_ff2 = self._init_weight((output_dim, hidden), seed + 6)

    def project(self, features: FloatArray) -> FloatArray:
        self._check_input(features)
        q = linear(self.queries, self.w_q)
        k = linear(features, self.w_k)
        v = linear(features, self.w_v)

        attn = self._multi_head(q, k, v)
        attn = linear(attn, self.w_o)
        hidden = layer_norm(self.queries + attn)  # 残差 + 层归一化

        ff = linear(gelu(linear(hidden, self.w_ff1)), self.w_ff2)
        return layer_norm(hidden + ff)

    def _multi_head(self, q: FloatArray, k: FloatArray, v: FloatArray) -> FloatArray:
        """把 (L, D) 拆成多头，逐头做缩放点积注意力再拼回。"""
        m, t = q.shape[0], k.shape[0]
        q = q.reshape(m, self.num_heads, self.head_dim).transpose(1, 0, 2)
        k = k.reshape(t, self.num_heads, self.head_dim).transpose(1, 0, 2)
        v = v.reshape(t, self.num_heads, self.head_dim).transpose(1, 0, 2)
        out = scaled_dot_product_attention(q, k, v)  # (H, M, head_dim)
        return np.ascontiguousarray(out.transpose(1, 0, 2)).reshape(m, self.output_dim)
