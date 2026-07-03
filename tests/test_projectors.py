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


