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


def keyframe_indices(frames: FloatArray, max_frames: int = 8, threshold: float = 0.0) -> list[int]:
    """基于相邻帧平均绝对差挑选变化显著的关键帧。

    始终保留首帧；随后累计帧间差分，超过阈值即记为关键帧。若关键帧数量
    超过 ``max_frames``，再按差分大小做一次均匀下采样。
    """
    if frames.ndim < 1 or frames.shape[0] == 0:
        raise ValueError("frames 至少要有一帧")
    n = frames.shape[0]
    flat = frames.reshape(n, -1)
    diffs = np.mean(np.abs(np.diff(flat, axis=0)), axis=1)
    selected = [0]
    for i, d in enumerate(diffs, start=1):
        if d > threshold:
            selected.append(i)
    if len(selected) > max_frames:
        pick = uniform_indices(len(selected), max_frames)
        selected = [selected[p] for p in pick]
    return selected


def sample_frames(frames: FloatArray, indices: list[int]) -> FloatArray:
    """按下标取帧，保持原有的空间维度。"""
    if not indices:
        raise ValueError("indices 不能为空")
    return frames[np.asarray(indices, dtype=int)]
