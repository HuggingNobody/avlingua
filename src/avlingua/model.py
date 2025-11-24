"""AVLingua 顶层模型：把编码器、投影器与语言模型串成一条推理链路。

调用流程：
    原始音/视频信号 → 各模态编码器 → 投影器（映射进 LLM 空间）
    → PromptBuilder（把模态嵌入织进文本模板）→ LLM.generate → 文本。
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import AVLinguaConfig
from .encoders import BaseEncoder, MockAudioEncoder, MockVideoEncoder
from .generation import GenerationConfig, GenerationOutput
from .llm import BaseLLM, MockLLM
from .projectors import (
    BaseProjector,
    LinearProjector,
    MLPProjector,
    QFormerProjector,
)
from .prompt import PromptBuilder
from .tokenizer import AUDIO_TOKEN, VIDEO_TOKEN, SimpleTokenizer
from .types import EncodedSegment, FloatArray, Modality, ModalityFeatures

__all__ = ["AVLinguaModel", "AVSample"]


@dataclass
class AVSample:
    """一次推理的输入：可选的音频波形与视频帧序列。"""

    audio: FloatArray | None = None
    audio_sr: float = 16000.0
    video: FloatArray | None = None
    video_fps: float = 1.0

    def __post_init__(self) -> None:
        if self.audio is None and self.video is None:
            raise ValueError("AVSample 至少要包含一路模态")


class AVLinguaModel:
    """编排「编码 → 投影 → 组装 → 生成」的完整多模态模型。"""

    def __init__(
        self,
        audio_encoder: BaseEncoder | None,
        video_encoder: BaseEncoder | None,
        projector: BaseProjector,
        llm: BaseLLM,
        tokenizer: SimpleTokenizer | None = None,
    ) -> None:
        if audio_encoder is None and video_encoder is None:
            raise ValueError("至少要提供一路模态编码器")
        self.audio_encoder = audio_encoder
        self.video_encoder = video_encoder
        self.projector = projector
        self.llm = llm
        self.tokenizer = tokenizer or SimpleTokenizer()
        self.prompt_builder = PromptBuilder(self.tokenizer)

    # ---- 分步 API -------------------------------------------------------
