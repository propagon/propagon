import warnings

import numpy as np
import pytest

from propagon import ai
from propagon.ai import datasets as ds

warnings.simplefilter("ignore")


def test_csi_compression_shapes_and_eigenvectors():
    d = ai.csi_dataset(8, seed=1)
    U, T, P, R, N = d["H"].shape
    assert (U, T, R, N) == (8, 1, 4, 32) and P == 55
    assert d["W"].shape == (8, 1, 14, 2, 32)
    # W rows are orthonormal and are the dominant eigenvectors of the subband covariance
    w = d["W"][:, 0]
    g = np.einsum("usrp,uskp->usrk", w, w.conj())
    assert np.allclose(g, np.eye(2), atol=1e-4)
    h = d["H"][0, 0, :4].astype(complex)
    Rm = np.einsum("frp,frq->pq", h.conj(), h)
    v = w[0, 0, 0].conj()
    assert np.isclose(np.real(v.conj() @ Rm @ v), d["eigval"][0, 0, 0, 0], rtol=1e-3)
    assert np.isclose(np.linalg.eigvalsh(Rm)[-1], d["eigval"][0, 0, 0, 0], rtol=1e-3)
    assert set(np.unique(d["speed_kmh"])) <= {3.0, 30.0}
    assert np.all(d["speed_kmh"][d["indoor"]] == 3.0)
    r = np.hypot(d["position"][:, 0, 0], d["position"][:, 0, 1])
    assert r.min() >= 35.0 and r.max() <= 200 / np.sqrt(3) + 1e-9


def test_csi_prediction_track_and_16_ports():
    d = ai.csi_dataset(3, purpose="prediction", ports=16, ue_antennas=2, n_snapshots=6,
                       speed_kmh=[60.0], seed=2)
    assert d["H"].shape[1:] == (6, 55, 2, 16)
    step = np.linalg.norm(np.diff(d["position"], axis=1), axis=-1)
    assert np.allclose(step, 60 / 3.6 * 5e-3)
    assert not d["indoor"].any()
    # consecutive CSI snapshots stay correlated at 60 km/h and 5 ms
    h = d["H"][0, :, :, 0, :].reshape(6, -1)
    c = np.abs(np.vdot(h[0], h[1])) / (np.linalg.norm(h[0]) * np.linalg.norm(h[1]))
    assert c > 0.2


def test_subarray_port_weights():
    W = ds._subarray_ports(8, 8, 2, 4, 0.8, 90.0)       # no tilt: plain sums
    assert W.shape == (128, 32)
    assert np.allclose(np.abs(W).sum(0), 4 / 2)        # 4 elements of weight 1/2 per port
    assert np.allclose(np.count_nonzero(W, axis=1), 1)


def test_beam_dataset_spatial():
    b = ai.beam_dataset(5, seed=3)
    R = b["rsrp_dbm"]
    assert R.shape == (5, 1, 32, 8)
    for u in range(5):
        i, j = b["best_pair"][u, 0]
        assert R[u, 0, i, j] == R[u, 0].max()
        assert b["best_tx"][u, 0] == i
    assert np.all(R.max(axis=(2, 3)) > -170) and np.all(R.max(axis=(2, 3)) < -30)
    assert sorted(b.meta["config"]["set_b"]) == [0, 2, 4, 6, 16, 18, 20, 22]
    # beams resolve direction: best minus median Tx beam well above zero
    spread = R.max(axis=(2, 3)) - np.median(R.max(axis=3), axis=2)
    assert np.median(spread) > 3.0


def test_beam_dataset_temporal_64_beams():
    b = ai.beam_dataset(2, mode="temporal", n_tx_beams=64, n_rx_beams=8, n_snapshots=6,
                        speed_kmh=60.0, seed=4)
    assert b["rsrp_dbm"].shape == (2, 6, 64, 16)
    step = np.linalg.norm(np.diff(b["position"][..., :2], axis=1), axis=-1)
    assert np.allclose(step, 60 / 3.6 * 0.04, rtol=0.02)
    assert ds._in_hexagon(b["position"][..., :2], 200.0).all()


@pytest.mark.parametrize("option", [1, 2, 3])
def test_trajectory_options(option):
    P, h = ai.trajectory([0, 0, 1.5], 10.0, 30.0, 0.1, option, rng=5)
    v = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1) / 0.1
    assert np.allclose(v, 10.0, rtol=0.03)
    if option == 3:
        assert np.allclose(h, h[0])
    else:
        assert np.abs(np.diff(h)).max() <= 45.0 + 1e-9
    if option == 2:
        assert np.abs(np.diff(h)).max() < 45.0     # turns are spread over sub-intervals


def test_positioning_layout_and_cir():
    trp = ds.inf_trp_positions()
    assert trp.shape == (18, 3)
    assert trp[:, 0].min() == 10 and trp[:, 0].max() == 110 and trp[:, 1].max() == 50
    assert len(ds.inf_trp_positions((300.0, 150.0))) == 18
    p = ai.positioning_dataset(2, seed=6)
    assert p["cir"].shape == (2, 18, 1, 256)
    assert np.all(p["first_path_ns"] >= p["toa_ns"] - 1e-6)    # no path before the LOS time
    h = np.abs(p["cir"][:, :, 0]) ** 2
    first = np.argmax(h > h.max(-1, keepdims=True) * 0.05, axis=-1) * 10.0
    assert np.median(np.abs(first - p["first_path_ns"])) < 40.0
    pos = p["position"]
    assert np.all((pos[:, 0] >= 0) & (pos[:, 0] <= 120) & (pos[:, 1] >= 0) & (pos[:, 1] <= 60))


def test_save_load_split(tmp_path):
    d = ai.beam_dataset(4, seed=7)
    path = d.save(tmp_path / "beams")
    e = ai.load_dataset(path)
    assert e.kind == "beam" and len(e) == 4
    assert np.array_equal(e["rsrp_dbm"], d["rsrp_dbm"])
    assert e.meta["references"][0].startswith("3GPP TR 38.843")
    tr, te = d.split(0.25, seed=1)
    assert len(tr) == 3 and len(te) == 1
    assert len(d.to_bytes()) > 1000


def test_to_torch():
    torch = pytest.importorskip("torch")
    d = ai.csi_dataset(2, seed=8)
    t = d.to_torch("H", "W")
    x, y = t[0]
    assert x.shape == (1, 55, 4, 32, 2) and y.dtype == torch.float32


def test_cli_dataset(tmp_path, capsys):
    from propagon.config import main
    out = tmp_path / "pos.npz"
    assert main(["dataset", "positioning", "-n", "1", "--out", str(out)]) == 0
    assert ai.load_dataset(out)["cir"].shape == (1, 18, 1, 256)


def test_metrics():
    w = np.random.default_rng(0).standard_normal((3, 4, 2, 8)) + 0j
    assert np.allclose(ai.sgcs(w, 2j * w), 1.0)
    v = np.zeros((1, 1, 8)); v[..., 0] = 1
    u = np.zeros((1, 1, 8)); u[..., 1] = 1
    assert np.allclose(ai.sgcs(v, u), 0.0)
    r = np.array([[[-80.0, -90], [-70, -95], [-85, -99]]])     # genie Tx beam 1
    m = ai.beam_metrics([[0.2, 0.5, 0.7]], r, k=2)
    assert m["top1"] == 0 and m["top2/1"] == 100 and np.isclose(m["rsrp_diff_db"], 15.0)
