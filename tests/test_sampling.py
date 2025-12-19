import numpy as np
import pytest

from avlingua.sampling import (
    fps_indices,
    keyframe_indices,
    sample_frames,
    uniform_indices,
)


def test_uniform_indices_endpoints():
    idx = uniform_indices(100, 5)
    assert idx[0] == 0
    assert idx[-1] == 99
    assert len(idx) == 5


def test_uniform_fewer_frames_than_samples():
    assert uniform_indices(3, 10) == [0, 1, 2]


def test_uniform_rejects_nonpositive():
    with pytest.raises(ValueError):
        uniform_indices(0, 3)


def test_fps_downsample():
    idx = fps_indices(num_frames=30, src_fps=30.0, target_fps=10.0)
    assert idx[0] == 0
    assert len(idx) == 10


def test_fps_rejects_bad_rate():
    with pytest.raises(ValueError):
        fps_indices(10, 0.0, 5.0)


def test_keyframe_always_keeps_first():
    frames = np.zeros((5, 4, 4))
    assert keyframe_indices(frames)[0] == 0


def test_keyframe_detects_changes():
    frames = np.zeros((6, 4, 4))
    frames[3:] = 1.0  # 第 3 帧发生突变
    idx = keyframe_indices(frames, threshold=0.1)
    assert 3 in idx


def test_keyframe_caps_max_frames():
    rng = np.random.default_rng(0)
    frames = rng.standard_normal((50, 4, 4))
    idx = keyframe_indices(frames, max_frames=5, threshold=0.0)
    assert len(idx) <= 5


def test_sample_frames_selects():
    frames = np.arange(5 * 4).reshape(5, 4)
    picked = sample_frames(frames, [0, 2, 4])
    assert picked.shape == (3, 4)


def test_sample_frames_empty_raises():
    with pytest.raises(ValueError):
        sample_frames(np.zeros((3, 2)), [])
