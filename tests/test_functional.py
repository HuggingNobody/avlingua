import numpy as np

from avlingua import functional as F


def test_softmax_sums_to_one():
    x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    out = F.softmax(x, axis=-1)
    assert np.allclose(out.sum(axis=-1), 1.0)
    assert np.all(out > 0)


def test_softmax_is_shift_invariant():
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(F.softmax(x), F.softmax(x + 100.0))


def test_gelu_monotonic_on_positive_half():
    # GELU 在负半轴有一小段非单调（约 x=-0.75 处最低），
    # 但在 x>=0 上严格单调递增，且逼近恒等映射。
    x = np.linspace(0, 3, 50)
    y = F.gelu(x)
    assert np.all(np.diff(y) > 0)
    assert y[0] == 0.0
    assert abs(y[-1] - 3.0) < 0.02


def test_gelu_small_negative_dip():
    # 负半轴存在一个浅谷，数值上略小于 0。
    assert F.gelu(np.array([-0.75]))[0] < 0.0
    assert F.gelu(np.array([-0.75]))[0] > -0.2


