import numpy as np
import pytest

from avlingua.generation import (
    GenerationConfig,
    apply_repetition_penalty,
    sample_next_token,
)


def test_config_validation():
    with pytest.raises(ValueError):
        GenerationConfig(max_new_tokens=0)
    with pytest.raises(ValueError):
        GenerationConfig(top_p=1.5)
    with pytest.raises(ValueError):
        GenerationConfig(repetition_penalty=0)
    with pytest.raises(ValueError):
        GenerationConfig(temperature=-1)


def test_greedy_picks_argmax():
    logits = np.array([0.1, 5.0, 0.2])
    cfg = GenerationConfig(greedy=True)
    assert sample_next_token(logits, cfg) == 1


def test_temperature_zero_is_greedy():
    logits = np.array([0.1, 0.2, 9.0])
    cfg = GenerationConfig(greedy=False, temperature=0.0)
    assert sample_next_token(logits, cfg) == 2


def test_repetition_penalty_downweights_seen():
    logits = np.array([2.0, 2.0, 2.0])
    penalized = apply_repetition_penalty(logits, [0], penalty=2.0)
    assert penalized[0] < penalized[1]


def test_repetition_penalty_noop_when_one():
    logits = np.array([1.0, 2.0])
    assert np.array_equal(apply_repetition_penalty(logits, [0], 1.0), logits)


