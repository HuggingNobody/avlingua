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


