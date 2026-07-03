"""投影器基类。

投影器负责把模态编码器的特征序列 (T, D_enc) 映射进大语言模型的
词嵌入空间 (M, D_llm)，是「音视频接入 LLM」的关键适配层。不同投影器
在压缩率、参数量、时序建模能力上各有取舍：线性/MLP 保留逐帧 token，
Q-Former/重采样器则把变长序列压成固定数目的查询 token。
"""

from __future__ import annotations

import abc

import numpy as np

from ..types import FloatArray

__all__ = ["BaseProjector"]


class BaseProjector(abc.ABC):
    """把 (T, D_in) 特征投影到 (M, D_out) 的抽象基类。"""

    input_dim: int
    output_dim: int

    def __init__(self, input_dim: int, output_dim: int) -> None:
        self.input_dim = input_dim
        self.output_dim = output_dim

    @abc.abstractmethod
    def project(self, features: FloatArray) -> FloatArray:
        """输入 (T, D_in)，返回投影后的 (M, D_out) token 序列。"""
        raise NotImplementedError

    def _check_input(self, features: FloatArray) -> None:
        if features.ndim != 2:
            raise ValueError(f"投影器输入必须是 2 维 (T, D)，收到 {features.shape}")
        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"输入特征维 {features.shape[1]} 与投影器 input_dim {self.input_dim} 不符"
            )

    @staticmethod
    def _init_weight(shape: tuple[int, ...], seed: int) -> FloatArray:
        """Xavier 风格的确定性初始化，保证前向可复现。"""
        rng = np.random.default_rng(seed)
        fan_in = shape[-1]
        scale = np.sqrt(1.0 / fan_in)
        return (rng.standard_normal(shape) * scale).astype(np.float64)
