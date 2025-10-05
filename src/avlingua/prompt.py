"""多模态提示词组装。

大语言模型只接受一维 token/嵌入序列，因此我们要把文本与投影后的
模态嵌入交织成一条序列：文本里的 ``<audio>`` / ``<video>`` 占位符会被
展开成对应数目的嵌入 token，其余文字照常编码。这与 LLaVA / Video-LLaMA
在 ``prepare_inputs_labels_for_multimodal`` 里做的「占位符替换」一致。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tokenizer import AUDIO_TOKEN, VIDEO_TOKEN, SimpleTokenizer
from .types import FloatArray, Modality

__all__ = ["MultimodalPrompt", "PromptBuilder", "PromptSegment"]


@dataclass
class PromptSegment:
    """提示词中的一段：要么是文本，要么是某模态的嵌入块。"""

    kind: str  # "text" 或 "modality"
    text: str = ""
    modality: Modality | None = None
    embeddings: FloatArray | None = None

    @property
    def length(self) -> int:
        if self.kind == "modality" and self.embeddings is not None:
            return int(self.embeddings.shape[0])
        return 0


@dataclass
class MultimodalPrompt:
    """组装完成的多模态提示词。"""

    segments: list[PromptSegment] = field(default_factory=list)
    text: str = ""

    @property
    def num_modality_tokens(self) -> int:
        return sum(s.length for s in self.segments if s.kind == "modality")

    def modality_embeddings(self) -> FloatArray:
        """把所有模态段的嵌入按出现顺序拼成 (N, D)。"""
        blocks = [
            s.embeddings for s in self.segments if s.kind == "modality" and s.embeddings is not None
        ]
        if not blocks:
            return np.zeros((0, 0))
        return np.concatenate(blocks, axis=0)


