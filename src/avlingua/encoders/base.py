"""编码器基类。

真实场景里这里会包一层 CLIP/BEATs/Whisper/VideoMAE 等预训练权重；
为了让框架在离线环境下可测试，我们额外提供确定性的 mock 编码器，
它们用固定随机种子把原始信号哈希成稳定特征，形状与真实编码器一致。
"""

from __future__ import annotations

import abc

from ..types import FloatArray, Modality, ModalityFeatures

__all__ = ["BaseEncoder"]


class BaseEncoder(abc.ABC):
    """所有模态编码器的抽象基类。

    子类需声明自身模态与输出维度，并实现 :meth:`encode`。
    """

    modality: Modality
    output_dim: int

    def __init__(self, output_dim: int) -> None:
        self.output_dim = output_dim

    @abc.abstractmethod
    def encode(self, signal: FloatArray, sample_rate: float) -> ModalityFeatures:
        """把原始信号编码成 (T, D) 的特征序列。"""
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - 仅用于调试展示
        return f"{type(self).__name__}(modality={self.modality!r}, dim={self.output_dim})"
