"""合成数据与素材清单读写。

真实数据管线读取视频文件、抽帧、抽音轨；离线核心则用确定性的合成
信号驱动演示与测试。这里同时提供一个极简的 JSONL 清单读取器，方便把
「素材路径 + 指令 + 参考答案」组织成可迭代的评测集。
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import AVSample
from .types import FloatArray

__all__ = ["AVExample", "read_manifest", "synth_audio", "synth_sample", "synth_video"]


def synth_audio(seconds: float = 2.0, sample_rate: float = 16000.0, seed: int = 0) -> FloatArray:
    """生成带若干正弦成分与噪声的确定性波形。"""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, seconds, int(seconds * sample_rate), endpoint=False)
    freqs = rng.uniform(120, 4000, size=3)
    wave = sum(np.sin(2 * np.pi * f * t) for f in freqs) / 3.0
    wave = wave + 0.05 * rng.standard_normal(t.shape)
    return wave.astype(np.float64)


def synth_video(
    num_frames: int = 8, height: int = 32, width: int = 32, seed: int = 1
) -> FloatArray:
    """生成一段有平移运动的确定性灰度帧序列 (T, H, W)。"""
    rng = np.random.default_rng(seed)
    frames = np.zeros((num_frames, height, width), dtype=np.float64)
    cx, cy = width // 4, height // 4
    step = max(1, width // (num_frames + 1))
    for i in range(num_frames):
        f = 0.1 * rng.standard_normal((height, width))
        x = (cx + i * step) % width
        f[cy : cy + height // 2, x : min(x + width // 4, width)] += 1.0
        frames[i] = f
    return frames


def synth_sample(seed: int = 0) -> AVSample:
    """打包一段合成的音视频样本。"""
    return AVSample(
        audio=synth_audio(seed=seed),
        audio_sr=16000.0,
        video=synth_video(seed=seed + 1),
        video_fps=2.0,
    )


@dataclass
class AVExample:
    """评测集中的一条：素材标识 + 指令 + 参考答案。"""

    uid: str
    instruction: str
    reference: str = ""
    audio_path: str | None = None
    video_path: str | None = None


def read_manifest(path: str | Path) -> Iterator[AVExample]:
    """逐行读取 JSONL 清单，产出 :class:`AVExample`。"""
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            yield AVExample(
                uid=str(data.get("uid", "")),
                instruction=str(data["instruction"]),
                reference=str(data.get("reference", "")),
                audio_path=data.get("audio_path"),
                video_path=data.get("video_path"),
            )
