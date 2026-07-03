"""AVLingua：把预训练音视频编码器接入大语言模型的多模态框架。"""

from __future__ import annotations

from .config import AVLinguaConfig, EncoderConfig, LLMConfig, ProjectorConfig
from .encoders import MockAudioEncoder, MockVideoEncoder
from .generation import GenerationConfig, GenerationOutput
from .model import AVLinguaModel, AVSample
from .projectors import LinearProjector, MLPProjector, QFormerProjector

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AVLinguaModel",
    "AVSample",
    "AVLinguaConfig",
    "EncoderConfig",
    "ProjectorConfig",
    "LLMConfig",
    "GenerationConfig",
    "GenerationOutput",
    "MockAudioEncoder",
    "MockVideoEncoder",
    "LinearProjector",
    "MLPProjector",
    "QFormerProjector",
]
