"""AVLingua：把预训练音视频编码器接入大语言模型的多模态框架。

框架把「视听问答、视频描述、多模态指令跟随」统一成一条链路：

    信号 → 编码器 → 投影器 → 多模态提示词 → 语言模型 → 文本

核心为纯 NumPy 实现，可在无 GPU / 无 torch / 无网络的环境下完整运行；
安装 ``avlingua[torch]`` 后可把编码器与语言模型替换为真实预训练权重。
"""

from __future__ import annotations

from .alignment import RetrievalReport, info_nce_loss
from .config import (
    AVLinguaConfig,
    EncoderConfig,
    LLMConfig,
    ProjectorConfig,
)
from .encoders import MockAudioEncoder, MockVideoEncoder
from .generation import GenerationConfig, GenerationOutput
from .llm import MockLLM
from .model import AVLinguaModel, AVSample
from .projectors import LinearProjector, MLPProjector, QFormerProjector
from .tokenizer import SimpleTokenizer

__version__ = "0.3.0"

__all__ = [
    "AVLinguaConfig",
    "AVLinguaModel",
    "AVSample",
    "EncoderConfig",
    "GenerationConfig",
    "GenerationOutput",
    "LLMConfig",
    "LinearProjector",
    "MLPProjector",
    "MockAudioEncoder",
    "MockLLM",
    "MockVideoEncoder",
    "ProjectorConfig",
    "QFormerProjector",
    "RetrievalReport",
    "SimpleTokenizer",
    "__version__",
    "info_nce_loss",
]
