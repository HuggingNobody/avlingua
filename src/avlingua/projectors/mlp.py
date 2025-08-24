"""两层 MLP 投影器。

在两次线性变换之间插入 GELU 非线性，是 LLaVA-1.5 之后主流的视觉/音频
投影结构（``Linear -> GELU -> Linear``）。相比纯线性层，它能拟合更复杂的
模态间分布错配。
"""

from __future__ import annotations

from ..functional import gelu, linear
from ..types import FloatArray
from .base import BaseProjector

__all__ = ["MLPProjector"]


class MLPProjector(BaseProjector):
    """``Linear -> GELU -> Linear`` 投影器，逐 token 作用。"""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int | None = None,
        seed: int = 0,
    ) -> None:
        super().__init__(input_dim, output_dim)
        self.hidden_dim = hidden_dim or output_dim
        self.w1 = self._init_weight((self.hidden_dim, input_dim), seed)
        self.b1 = self._init_weight((self.hidden_dim,), seed + 1)
        self.w2 = self._init_weight((output_dim, self.hidden_dim), seed + 2)
        self.b2 = self._init_weight((output_dim,), seed + 3)

    def project(self, features: FloatArray) -> FloatArray:
        self._check_input(features)
        hidden = gelu(linear(features, self.w1, self.b1))
        return linear(hidden, self.w2, self.b2)
