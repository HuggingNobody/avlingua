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


def test_top_k_restricts_support():
    logits = np.array([1.0, 2.0, 3.0, 4.0])
    cfg = GenerationConfig(greedy=False, temperature=1.0, top_k=1, seed=0)
    # top_k=1 只保留最大 logit，采样必然落在下标 3。
    assert sample_next_token(logits, cfg) == 3


def test_sampling_is_seed_deterministic():
    logits = np.array([1.0, 1.0, 1.0, 1.0])
    cfg = GenerationConfig(greedy=False, temperature=1.0, seed=42)
    a = sample_next_token(logits, cfg, rng=np.random.default_rng(42))
    b = sample_next_token(logits, cfg, rng=np.random.default_rng(42))
    assert a == b


def test_top_p_keeps_at_least_one():
    logits = np.array([10.0, 0.0, 0.0])
    cfg = GenerationConfig(greedy=False, temperature=1.0, top_p=0.1, seed=1)
    assert sample_next_token(logits, cfg) == 0
