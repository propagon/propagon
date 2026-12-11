import numpy as np

from propagon.random_fields import FieldBank, GaussianField


def test_unit_variance_and_gaussian():
    rng = np.random.default_rng(0)
    v = np.concatenate([GaussianField(30, rng)(rng.uniform(-2e3, 2e3, (20, 2)))
                        for _ in range(300)])
    assert abs(v.mean()) < 0.05
    assert abs(v.std() - 1) < 0.05
    kurt = np.mean((v - v.mean()) ** 4) / v.var() ** 2
    assert abs(kurt - 3) < 0.2


def test_exponential_acf():
    lag, d = 20.0, 20.0
    cs = []
    for k in range(300):
        g = GaussianField(d, np.random.default_rng(k))
        x = np.random.default_rng(k + 10_000).uniform(-500, 500, (40, 2))
        cs.append(np.mean(g(x) * g(x + [lag, 0])))
    assert abs(np.mean(cs) - np.exp(-1)) < 0.05


def test_bank_reproducible():
    a = FieldBank(7).get(("x",), 10)([1.0, 2.0])
    b = FieldBank(7).get(("x",), 10)([1.0, 2.0])
    assert a == b
