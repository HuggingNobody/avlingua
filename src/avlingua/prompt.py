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


class PromptBuilder:
    """按模板把文本与模态嵌入组装成 :class:`MultimodalPrompt`。"""

    def __init__(self, tokenizer: SimpleTokenizer | None = None) -> None:
        self.tokenizer = tokenizer or SimpleTokenizer()

    def build(
        self,
        template: str,
        modality_embeddings: dict[Modality, FloatArray],
    ) -> MultimodalPrompt:
        """展开模板中的模态占位符。

        template 中出现 ``<audio>`` / ``<video>`` 处会被替换成对应嵌入块；
        缺失的模态占位符会被静默丢弃（其文本位置留空）。
        """
        segments: list[PromptSegment] = []
        rendered_parts: list[str] = []
        marker_map: dict[str, Modality] = {AUDIO_TOKEN: "audio", VIDEO_TOKEN: "video"}
        for piece in _split_markers(template):
            modality = marker_map.get(piece)
            if modality is not None:
                emb = modality_embeddings.get(modality)
                if emb is None or emb.shape[0] == 0:
                    continue
                segments.append(PromptSegment(kind="modality", modality=modality, embeddings=emb))
                rendered_parts.append(f"{piece}*{emb.shape[0]}")
            elif piece:
                segments.append(PromptSegment(kind="text", text=piece))
                rendered_parts.append(piece)
        return MultimodalPrompt(segments=segments, text="".join(rendered_parts))


def _split_markers(template: str) -> list[str]:
    """按模态占位符把模板切成「文本 / 占位符」交替的片段列表。"""
    import re

    pattern = re.compile(f"({re.escape(AUDIO_TOKEN)}|{re.escape(VIDEO_TOKEN)})")
    return [p for p in pattern.split(template) if p != ""]
