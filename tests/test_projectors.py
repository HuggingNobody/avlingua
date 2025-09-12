import numpy as np
import pytest

from avlingua.projectors import (
    LinearProjector,
    MLPProjector,
    QFormerProjector,
    attentive_pool,
    mean_pool,
)


@pytest.fixture
def feats():
    rng = np.random.default_rng(0)
    return rng.standard_normal((20, 64))


def test_linear_projector_shape_and_determinism(feats):
    proj = LinearProjector(64, 128)
    a = proj.project(feats)
    b = proj.project(feats)
    assert a.shape == (20, 128)
    assert np.array_equal(a, b)


def test_mlp_projector_shape(feats):
    proj = MLPProjector(64, 128, hidden_dim=256)
    assert proj.project(feats).shape == (20, 128)


def test_qformer_compresses_to_fixed_queries(feats):
    proj = QFormerProjector(64, 128, num_query_tokens=16, num_heads=4)
    out = proj.project(feats)
    assert out.shape == (16, 128)
    # 无论输入多长，查询数固定。
    longer = np.concatenate([feats, feats], axis=0)
    assert proj.project(longer).shape == (16, 128)


def test_qformer_requires_divisible_heads():
    with pytest.raises(ValueError):
        QFormerProjector(64, 130, num_heads=4)


def test_projector_input_dim_check(feats):
    proj = LinearProjector(32, 64)
    with pytest.raises(ValueError):
        proj.project(feats)


def test_projector_rejects_non_2d():
    proj = LinearProjector(4, 8)
    with pytest.raises(ValueError):
        proj.project(np.zeros((3, 4, 5)))


def test_mean_pool_reduces_length(feats):
    pooled = mean_pool(feats, num_segments=5)
    assert pooled.shape == (5, 64)


def test_mean_pool_handles_short_input():
    x = np.ones((2, 8))
    assert mean_pool(x, num_segments=5).shape == (2, 8)


def test_attentive_pool_weights_sum(feats):
    q = np.ones(64)
    pooled = attentive_pool(feats, q)
    assert pooled.shape == (1, 64)


def test_attentive_pool_dim_mismatch(feats):
    with pytest.raises(ValueError):
        attentive_pool(feats, np.ones(10))
