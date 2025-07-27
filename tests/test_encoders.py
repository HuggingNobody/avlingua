import numpy as np
import pytest

from avlingua.encoders import MockAudioEncoder, MockVideoEncoder
from avlingua.types import ModalityFeatures


def test_audio_encoder_shape_and_determinism(audio_wave):
    enc = MockAudioEncoder(output_dim=128)
    a = enc.encode(audio_wave, 16000.0)
    b = enc.encode(audio_wave, 16000.0)
    assert isinstance(a, ModalityFeatures)
    assert a.dim == 128
    assert a.num_steps > 1
    assert np.array_equal(a.features, b.features)


def test_audio_encoder_rejects_2d():
    enc = MockAudioEncoder()
    with pytest.raises(ValueError):
        enc.encode(np.zeros((2, 100)), 16000.0)


def test_video_encoder_gray_and_color_equivalent_shape(video_frames):
    enc = MockVideoEncoder(output_dim=96)
    gray = enc.encode(video_frames, 1.0)
    color = enc.encode(np.stack([video_frames] * 3, axis=-1), 1.0)
    assert gray.features.shape == color.features.shape == (video_frames.shape[0], 96)


def test_video_timestamps_follow_fps(video_frames):
    enc = MockVideoEncoder(fps=2.0)
    feats = enc.encode(video_frames, 1.0)
    assert np.isclose(feats.timestamps[1] - feats.timestamps[0], 0.5)


def test_video_encoder_rejects_bad_ndim():
    enc = MockVideoEncoder()
    with pytest.raises(ValueError):
        enc.encode(np.zeros((10,)), 1.0)


def test_encoder_repr_mentions_modality():
    enc = MockAudioEncoder()
    assert "audio" in repr(enc)
