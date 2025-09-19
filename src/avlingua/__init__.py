"""AVLingua：把预训练音视频编码器接入大语言模型的多模态框架。"""

from __future__ import annotations

from .config import AVLinguaConfig, EncoderConfig, LLMConfig, ProjectorConfig
from .encoders import MockAudioEncoder, MockVideoEncoder

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AVLinguaConfig",
    "EncoderConfig",
    "ProjectorConfig",
    "LLMConfig",
    "MockAudioEncoder",
    "MockVideoEncoder",
]
