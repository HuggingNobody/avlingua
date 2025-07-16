"""确定性 mock 音频编码器。

把一维波形切成重叠窗口，对每个窗口做简单的谱统计再投到固定的随机基上。
它不追求语义质量，只保证：给定相同输入产生相同输出、形状与真实音频
编码器（如 Whisper/BEATs）一致，从而让下游投影器与 LLM 能被稳定测试。
"""

from __future__ import annotations

import numpy as np

from ..types import FloatArray, ModalityFeatures
from .base import BaseEncoder

__all__ = ["MockAudioEncoder"]


class MockAudioEncoder(BaseEncoder):
    """基于滑窗谱统计的确定性音频编码器。"""

    modality = "audio"

    def __init__(
        self,
        output_dim: int = 256,
        window_seconds: float = 0.5,
        hop_seconds: float = 0.25,
        seed: int = 0,
    ) -> None:
        super().__init__(output_dim)
        self.window_seconds = window_seconds
        self.hop_seconds = hop_seconds
        # 固定投影基，令「谱统计 → 特征」的映射稳定可复现。
        rng = np.random.default_rng(seed)
        self._basis = rng.standard_normal((self._num_stats, output_dim)) / np.sqrt(output_dim)

    _num_stats = 16

    def encode(self, signal: FloatArray, sample_rate: float) -> ModalityFeatures:
        if signal.ndim != 1:
            raise ValueError(f"音频信号必须是一维波形，收到形状 {signal.shape}")
        win = max(1, int(self.window_seconds * sample_rate))
        hop = max(1, int(self.hop_seconds * sample_rate))
        frames = []
        stamps = []
        for start in range(0, max(1, len(signal) - win + 1), hop):
            chunk = signal[start : start + win]
            frames.append(self._window_stats(chunk))
            stamps.append(start / sample_rate)
        stats = np.stack(frames) if frames else np.zeros((1, self._num_stats))
        feats = np.tanh(stats @ self._basis)
        return ModalityFeatures(
            modality="audio",
            features=feats.astype(np.float64),
            timestamps=np.asarray(stamps, dtype=np.float64),
        )

