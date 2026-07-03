import numpy as np

from avlingua.alignment import (
    RetrievalReport,
    cosine_similarity_matrix,
    info_nce_loss,
    median_rank,
    recall_at_k,
)


def test_cosine_matrix_diagonal_is_one():
    x = np.random.default_rng(0).standard_normal((5, 16))
    sim = cosine_similarity_matrix(x, x)
    assert np.allclose(np.diag(sim), 1.0, atol=1e-6)


def test_info_nce_lower_when_aligned():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((8, 32))
    aligned = info_nce_loss(a, a.copy())
    shuffled = info_nce_loss(a, rng.standard_normal((8, 32)))
    assert aligned < shuffled


