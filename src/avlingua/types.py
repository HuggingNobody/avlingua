"""框架内部使用的类型别名与轻量数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

Modality = Literal["audio", "video"]

__all__ = [
    "EncodedSegment",
    "FloatArray",
    "Modality",
    "ModalityFeatures",
]


@dataclass(frozen=True)
class ModalityFeatures:
    """单一模态编码器输出的特征序列。

    Attributes:
        modality: 模态名，``"audio"`` 或 ``"video"``。
        features: 形状 (T, D) 的特征，T 为时间步（帧/窗口），D 为特征维。
        timestamps: 长度 T 的秒级时间戳，便于跨模态对齐与可解释性。
    """

    modality: Modality
    features: FloatArray
    timestamps: FloatArray

    def __post_init__(self) -> None:
        if self.features.ndim != 2:
            raise ValueError(f"features 必须是 2 维 (T, D)，收到 {self.features.shape}")
        if self.timestamps.shape[0] != self.features.shape[0]:
            raise ValueError("timestamps 长度必须等于时间步数 T")

    @property
    def num_steps(self) -> int:
        return int(self.features.shape[0])

    @property
    def dim(self) -> int:
        return int(self.features.shape[1])


@dataclass
class EncodedSegment:
    """一段素材经全部模态编码后的容器。"""

    audio: ModalityFeatures | None = None
    video: ModalityFeatures | None = None
    meta: dict[str, str] = field(default_factory=dict)

    def available(self) -> list[Modality]:
        out: list[Modality] = []
        if self.audio is not None:
            out.append("audio")
        if self.video is not None:
            out.append("video")
        return out
