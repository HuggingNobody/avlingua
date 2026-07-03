"""共享测试夹具。"""

from __future__ import annotations

import numpy as np
import pytest

from avlingua.data import synth_audio, synth_sample, synth_video
from avlingua.model import AVSample


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def audio_wave() -> np.ndarray:
    return synth_audio(seconds=1.0, seed=0)


@pytest.fixture
def video_frames() -> np.ndarray:
    return synth_video(num_frames=6, height=24, width=24, seed=2)


@pytest.fixture
def sample() -> AVSample:
    return synth_sample(seed=7)
