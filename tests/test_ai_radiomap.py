import warnings

import numpy as np
import pytest

from propagon import ai
from propagon.ai import radiomap as R
from propagon.scene import Scene

warnings.simplefilter("ignore")


def test_random_city_is_reproducible_and_dense():
    a, b = R.random_city(seed=3), R.random_city(seed=3)
    assert len(a.buildings) == len(b.buildings) > 5
    assert np.allclose(a.buildings[0].footprint, b.buildings[0].footprint)
    def area(fp):
        x, y = np.asarray(fp)[:, 0], np.asarray(fp)[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    cover = sum(area(bd.footprint) for bd in a.buildings) / 256.0 ** 2
    assert 0.1 < cover < 0.5


def test_features_in_empty_and_blocked_scenes():
    x, y = R.map_grid(64.0, 4.0)
    f = R.map_features(Scene(), [0.0, 0.0, 10.0], x, y)
    assert f.shape == (16, 16, len(R.FEATURES))
    assert np.all(f[..., 2] == 1) and np.all(f[..., 6] == 0) and np.all(f[..., 1] == 0)
    s = Scene()
    s.add_building([[8, -30], [14, -30], [14, 30], [8, 30]], height=30.0)
    f = R.map_features(s, [0.0, 0.0, 10.0], x, y)
    right = x > 16
    assert np.all(f[:, right, 2] == 0) and np.all(f[:, right, 6] > 0)      # behind the wall: blocked
    assert np.all(f[:, x < 6, 2] == 1)


def test_numpy_network_matches_torch_twin():
    torch = pytest.importorskip("torch")
    net = R.build_network(channels=8, dilations=(1, 2), seed=1)
    for la in R._walk(net):                       # non-zero residual branches
        if hasattr(la, "w"):
            la.w.value = (la.w.value + 0.01).astype(np.float32)
    x = np.random.default_rng(0).standard_normal((2, 12, 12, len(R.FEATURES))).astype(np.float32)
    tm = R._torch_twin(net)
    y_t = tm(torch.tensor(x.transpose(0, 3, 1, 2))).detach().numpy().transpose(0, 2, 3, 1)
    assert np.allclose(net.forward(x), y_t, atol=1e-4)
    R._copy_back(tm, net)
    assert np.allclose(net.forward(x), y_t, atol=1e-4)


def test_bundled_model_on_unseen_cities(tmp_path):
    m = ai.neural_radio_map()
    r = ai.evaluate_radio_map(m, n_maps=2, seed=900_000)
    assert r["rmse_los_db"] < 3.0 and r["nopath_recall"] > 0.5 and r["path_recall"] > 0.8
    assert r["rmse_db"] < 14.0
    assert r["t_model_s"] < r["t_tracer_s"]
    m.save(tmp_path / "m.json")
    m2 = R.NeuralRadioMap.load(tmp_path / "m.json")
    sc = R.random_city(seed=5)
    tx = R.random_tx(sc, np.random.default_rng(5))
    p1, p2 = m.predict(sc, tx, 128.0), m2.predict(sc, tx, 128.0)
    assert p1["gain_db"].shape == (32, 32)
    assert np.allclose(p1["gain_db"], p2["gain_db"], equal_nan=True)
    assert np.all(np.isnan(p1["gain_db"]) == (p1["features"][..., 1] > 0.5))
