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


