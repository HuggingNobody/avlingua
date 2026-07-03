"""投影器子包：把编码器特征适配进 LLM 词嵌入空间。"""

from __future__ import annotations

from .base import BaseProjector
from .linear import LinearProjector
from .mlp import MLPProjector
from .pooling import attentive_pool, mean_pool
from .qformer import QFormerProjector

__all__ = [
    "BaseProjector",
    "LinearProjector",
    "MLPProjector",
    "QFormerProjector",
    "attentive_pool",
    "mean_pool",
]
