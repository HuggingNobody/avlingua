"""视频抽帧与音频分块策略。

长视频送入编码器前通常要先抽帧降采样。这里给出三种确定性策略：
均匀抽帧、按目标帧率抽帧、以及基于帧间差分的关键帧抽取。
"""

from __future__ import annotations

import numpy as np

from .types import FloatArray

__all__ = [
    "fps_indices",
    "keyframe_indices",
    "sample_frames",
    "uniform_indices",
]


def uniform_indices(num_frames: int, num_samples: int) -> list[int]:
    """在 ``[0, num_frames)`` 上等距取 ``num_samples`` 个下标。"""
    if num_frames <= 0:
        raise ValueError("num_frames 必须为正")
    if num_samples >= num_frames:
        return list(range(num_frames))
    positions = np.linspace(0, num_frames - 1, num_samples)
    return sorted({round(p) for p in positions})


def fps_indices(num_frames: int, src_fps: float, target_fps: float) -> list[int]:
    """把 ``src_fps`` 的序列重采样到 ``target_fps`` 对应的帧下标。"""
    if src_fps <= 0 or target_fps <= 0:
        raise ValueError("帧率必须为正")
    step = src_fps / target_fps
    idx = np.arange(0, num_frames, step)
    return sorted({int(i) for i in idx if i < num_frames})


