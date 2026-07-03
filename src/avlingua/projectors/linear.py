"""线性投影器：最轻量的模态适配层。

对每个时间步做一次仿射变换，把 D_in 维特征映射到 D_llm 维，逐 token
保留时序。等价于 LLaVA 早期版本里那层 ``nn.Linear`` 视觉投影。
"""

from __future__ import annotations

from ..functional import linear
from ..types import FloatArray
from .base import BaseProjector

__all__ = ["LinearProjector"]


class LinearProjector(BaseProjector):
    """逐 token 的单层线性投影。"""

    def __init__(self, input_dim: int, output_dim: int, seed: int = 0) -> None:
        super().__init__(input_dim, output_dim)
        self.weight = self._init_weight((output_dim, input_dim), seed)
        self.bias = self._init_weight((output_dim,), seed + 1)

    def project(self, features: FloatArray) -> FloatArray:
        self._check_input(features)
        return linear(features, self.weight, self.bias)
