"""框架配置对象。

用一组可序列化的 dataclass 描述「音频编码器 / 视频编码器 / 投影器 /
语言模型 / 解码」的全部超参。核心只依赖 JSON（标准库）做读写；若安装了
PyYAML，也可直接读 ``.yaml`` 配置。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .generation import GenerationConfig

__all__ = [
    "AVLinguaConfig",
    "EncoderConfig",
    "LLMConfig",
    "ProjectorConfig",
]


@dataclass
class EncoderConfig:
    """单个模态编码器的配置。"""

    name: str = "mock"
    dim: int = 256
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProjectorConfig:
    """投影器配置。"""

    kind: str = "mlp"  # linear / mlp / qformer
    num_query_tokens: int = 32
    hidden_dim: int | None = None
    num_heads: int = 4


@dataclass
class LLMConfig:
    """语言模型后端配置。"""

    backend: str = "mock"  # mock / torch
    hidden_dim: int = 384
    model_name: str | None = None


@dataclass
