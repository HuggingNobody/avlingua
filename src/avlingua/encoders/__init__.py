"""编码器子包：把原始音视频信号映射为定长特征序列。"""

from __future__ import annotations

from .base import BaseEncoder
from .mock_audio import MockAudioEncoder
from .mock_video import MockVideoEncoder

__all__ = ["BaseEncoder", "MockAudioEncoder", "MockVideoEncoder"]
