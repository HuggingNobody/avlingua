"""确定性 mock 视频编码器。

输入是形如 (T, H, W, C) 的帧序列（或灰度 (T, H, W)）。对每一帧提取
低维空间统计（网格均值、边缘响应、颜色直方图矩），再投到固定随机基上，
产出与真实视觉编码器（如 CLIP-ViT/VideoMAE 逐帧特征）同构的 (T, D) 序列。
"""

from __future__ import annotations

import numpy as np

from ..types import FloatArray, ModalityFeatures
from .base import BaseEncoder

__all__ = ["MockVideoEncoder"]


class MockVideoEncoder(BaseEncoder):
    """基于逐帧空间统计的确定性视频编码器。"""

    modality = "video"

    def __init__(
        self,
        output_dim: int = 256,
        grid: int = 4,
        fps: float = 1.0,
        seed: int = 1,
    ) -> None:
        super().__init__(output_dim)
        self.grid = grid
        self.fps = fps
        self._num_stats = grid * grid + 6
        rng = np.random.default_rng(seed)
        self._basis = rng.standard_normal((self._num_stats, output_dim)) / np.sqrt(output_dim)

    def encode(self, signal: FloatArray, sample_rate: float) -> ModalityFeatures:
        frames = self._as_gray(signal)
        stamps = np.arange(frames.shape[0], dtype=np.float64) / max(self.fps, 1e-6)
        stats = np.stack([self._frame_stats(f) for f in frames])
        feats = np.tanh(stats @ self._basis)
        return ModalityFeatures(
            modality="video",
            features=feats.astype(np.float64),
            timestamps=stamps,
        )

    def _as_gray(self, signal: FloatArray) -> FloatArray:
        if signal.ndim == 4:  # (T, H, W, C)
            return signal.mean(axis=-1)
        if signal.ndim == 3:  # (T, H, W)
            return signal
        raise ValueError(f"视频张量必须是 3 或 4 维，收到形状 {signal.shape}")

    def _frame_stats(self, frame: FloatArray) -> FloatArray:
        h, w = frame.shape
        gh, gw = max(1, h // self.grid), max(1, w // self.grid)
        cells = []
        for i in range(self.grid):
            for j in range(self.grid):
                cell = frame[i * gh : (i + 1) * gh, j * gw : (j + 1) * gw]
                cells.append(float(np.mean(cell)) if cell.size else 0.0)
        gy, gx = np.gradient(frame)
        edges = float(np.mean(np.hypot(gy, gx)))
        extra = [
            float(np.mean(frame)),
            float(np.std(frame)),
            edges,
            float(np.max(frame)),
            float(np.min(frame)),
            float(np.median(frame)),
        ]
        return np.asarray(cells + extra, dtype=np.float64)
