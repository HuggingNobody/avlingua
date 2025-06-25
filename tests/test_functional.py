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


def test_layer_norm_zero_mean_unit_var():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 16))
    out = F.layer_norm(x)
    assert np.allclose(out.mean(axis=-1), 0.0, atol=1e-6)
    assert np.allclose(out.std(axis=-1), 1.0, atol=1e-3)


def test_layer_norm_affine():
    x = np.ones((2, 4))
    gamma = np.full(4, 2.0)
    beta = np.full(4, 1.0)
    out = F.layer_norm(x, gamma, beta)
    # 常数输入归一化后为 0，再做仿射得到 beta。
    assert np.allclose(out, 1.0)


def test_linear_shapes():
    x = np.ones((3, 5))
    w = np.ones((7, 5))
    b = np.arange(7.0)
    out = F.linear(x, w, b)
    assert out.shape == (3, 7)
    assert np.allclose(out[:, 0], 5.0)


def test_attention_uniform_when_keys_equal():
    q = np.ones((2, 4))
    k = np.zeros((3, 4))
    v = np.arange(12.0).reshape(3, 4)
    out = F.scaled_dot_product_attention(q, k, v)
    assert np.allclose(out, v.mean(axis=0))


def test_l2_normalize_unit_norm():
    x = np.array([[3.0, 4.0]])
    out = F.l2_normalize(x)
    assert np.allclose(np.linalg.norm(out, axis=-1), 1.0)
