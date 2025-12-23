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


def test_recall_perfect_when_identity():
    x = np.random.default_rng(1).standard_normal((10, 16))
    sim = cosine_similarity_matrix(x, x)
    assert recall_at_k(sim, 1) == 1.0


def test_median_rank_zero_when_perfect():
    x = np.random.default_rng(2).standard_normal((6, 8))
    sim = cosine_similarity_matrix(x, x)
    assert median_rank(sim) == 0.0


def test_retrieval_report_fields():
    x = np.random.default_rng(3).standard_normal((12, 8))
    report = RetrievalReport.from_similarity(cosine_similarity_matrix(x, x))
    assert report.recall_at_1 == 1.0
    assert isinstance(report.median_rank, float)


def test_info_nce_shape_mismatch():
    import pytest

    with pytest.raises(ValueError):
        info_nce_loss(np.zeros((4, 8)), np.zeros((3, 8)))
