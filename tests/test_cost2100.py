"""COST 2100: the statistics its publications state, on the published parameter sets."""
import numpy as np
import pytest

import propagon as pg
from propagon.cost2100 import COST2100Model, parameter_sets, visibility_gain

AREA = ((20, 60), (-20, 20))


def _positions(seed, n=20):
    return np.random.default_rng(seed).uniform([20, -20], [60, 20], (n, 2))


def test_published_sets():
    s = parameter_sets()
    assert set(s) == {"outdoor-large-array-nlos", "indoor-los", "outdoor-los", "outdoor-nlos"}
    assert s["indoor-los"]["N_MPC"] == 1000 and s["indoor-los"]["R_L"] == 30          # footnote marks removed
    assert s["outdoor-large-array-nlos"]["birth_rate"] == 2.9


@pytest.mark.parametrize("name", ["indoor-los", "outdoor-los", "outdoor-nlos"])
def test_number_of_visible_clusters(name):
    n = [COST2100Model(name, seed=s, area=AREA).visible(_positions(s), threshold=0.5).sum(1).mean() for s in range(25)]
    assert np.mean(n) == pytest.approx(parameter_sets()[name]["N_C"], rel=0.12)


def test_visibility_along_the_array():
    # arXiv:1905.04931 eq. (4): Poisson with mean rate x (L + L_BS) over the array, rate x L_BS at one point
    L, p = 7.5, parameter_sets()["outdoor-large-array-nlos"]
    whole, point, corr = [], [], []
    for s in range(25):
        m = COST2100Model("outdoor-large-array-nlos", seed=s, area=AREA, array_length=L)
        seen = m.visible(_positions(s), threshold=0.5)
        lo, hi = np.array([c.bs_range for c in m.clusters[0]]).T
        at = lambda x: (lo <= x) & (hi >= x)                                      # noqa: E731
        whole.append(seen.sum(1).mean())
        point.append((seen & at(0.0)).sum(1).mean())
        corr.append((seen & at(-1.6) & at(1.6)).sum(1).mean())
    assert np.mean(whole) == pytest.approx(2.9 * (L + p["L_BS"]), rel=0.1)
    assert np.mean(point) == pytest.approx(2.9 * p["L_BS"], rel=0.1)
    # the shared part of two points 3.2 m apart falls as exp(-dx / L_BS)
    assert np.mean(corr) / np.mean(point) == pytest.approx(np.exp(-1), rel=0.12)


def test_nearby_users_share_clusters():
    m = [COST2100Model("outdoor-nlos", seed=s, area=AREA) for s in range(20)]
    share = {}
    for d in (0.5, 8.0, 30.0):
        a = np.concatenate([k.visible([[30, 0]], threshold=0.5)[0] for k in m])
        b = np.concatenate([k.visible([[30 + d, 0]], threshold=0.5)[0] for k in m])
        share[d] = (a & b).sum() / a.sum()
    chi = np.arccos(8.0 / 2 / 8.0)                                 # overlap of two discs of 8 m radius
    assert share[0.5] > 0.9 and share[30.0] == 0
    assert share[8.0] == pytest.approx((2 * chi - np.sin(2 * chi)) / np.pi, abs=0.1)


def test_visibility_gain():
    lam = 0.115
    assert visibility_gain(8.0, 10.0, 2.0, lam) == pytest.approx(0.5)
    assert visibility_gain(0.0, 10.0, 2.0, lam) > 0.97 and visibility_gain(14.0, 10.0, 2.0, lam) < 0.03


def test_power_follows_the_path_loss():
    r = []
    for s in range(60):
        m = COST2100Model("outdoor-nlos", seed=s, area=AREA)
        c = m.channel(pg.Receiver(position=[40.0, 5.0, 1.5]))
        r.append(np.sum(np.abs(c.coeff[0, 0, 0]) ** 2) * 10 ** (c.loss_db[0] / 10))
    assert 10 * np.log10(np.mean(r)) == pytest.approx(-0.7, abs=1.5)     # soft edges of the discs cost 0.7 dB


def test_common_clusters_link_two_base_stations():
    bs = [(0, 0, 10), (80, 0, 10)]
    m = COST2100Model("outdoor-nlos", seed=1, bs=bs, area=AREA, bs_common=0.5)
    n = [len(c) for c in m.clusters]
    common = [sum(c.common for c in k) for k in m.clusters]
    assert common[0] == common[1] and common[0] / n[0] == pytest.approx(0.5, abs=0.1)
    assert n[1] == pytest.approx(n[0], rel=0.25)
    a = next(c for c in m.clusters[0] if c.common)
    assert any(c.bs_points is a.bs_points for c in m.clusters[1])
    assert not any(c.common for k in COST2100Model("outdoor-nlos", seed=1, bs=bs, area=AREA).clusters for c in k)


def test_track_is_continuous_and_spherical():
    m = COST2100Model("indoor-los", seed=3, bs=(0, 0, 3.0), area=((4, 12), (-4, 4)))
    lam = m.wavelength
    tr = pg.Track.linear([8, 0, 1.5], distance=0.25, speed=1.0, samples_per_meter=20 / lam) \
        if "samples_per_meter" in pg.Track.linear.__code__.co_varnames else pg.Track.linear([8, 0, 1.5], distance=0.25)
    tx = pg.Transmitter(position=(0, 0, 3.0), array=pg.AntennaArray(rows=1, cols=4))
    c = m.channel(pg.Receiver(track=tr), tx)
    step = np.abs(np.diff(c.coeff, axis=0)).max((1, 2, 3)) / np.abs(c.coeff).max()
    assert step.max() < 2.2 * np.pi * np.linalg.norm(np.diff(tr.positions, axis=0), axis=1).max() / lam * 2
    assert np.ptp(c.element_delays[0, 0, :, 0]) > 0                     # each antenna has its own delay
    with pytest.raises(ValueError):
        m.channel(pg.Receiver(position=[8, 0, 1.5]), pg.Transmitter(position=(1, 0, 3.0)))


def test_component_gain_separates_close_users():
    """arXiv:1905.04931 Fig. 9: one twin cluster, nine users within 2 m, 128 antennas. The
    gain function lowers the condition number, more so at small user-side angular spread."""
    def params(on, spread_ms):
        d = dict(parameter_sets()["indoor-los"])
        d.update(mu_K=None, sigma_K=None, mu_RMPC=None, sigma_g=0.5 if on else None, N_MPC=4000 if on else 400,
                 m_psiBS=60.0, m_psiMS=spread_ms, m_thetaBS=0.0, m_thetaMS=0.0, sigma_S=0.0, T_C=0.0, tau_B=0.1,
                 S_psiBS=0, S_psiMS=0, S_tau=0, S_thetaBS=0, S_thetaMS=0)
        return d

    def condition(on, spread_ms):
        out = []
        for s in range(10):
            m = COST2100Model(params(on, spread_ms), seed=s, area=((9.9, 10.1), (-0.1, 0.1)), bs=(0, 0, 1.5),
                              single_bounce=0, pathloss=None, bs_sector=20)
            m.clusters = [[m._cluster(m.bs[0], np.array([[10.0, 0.0]]))]]
            r = np.random.default_rng(100 + s)
            a, rad = r.uniform(0, 2 * np.pi, 9), 2 * np.sqrt(r.random(9))
            tx = pg.Transmitter(position=(0, 0, 1.5), array=pg.AntennaArray(rows=1, cols=128))
            H = np.stack([m.channel(pg.Receiver(position=[10 + u * np.cos(b), u * np.sin(b), 1.5]), tx,
                                    threshold_db=40).coeff[0, 0].sum(-1) for u, b in zip(rad, a)])
            H /= np.linalg.norm(H, axis=1, keepdims=True)
            sv = np.linalg.svd(H, compute_uv=False)
            out.append(20 * np.log10(sv[0] / sv[-1]))
        return np.mean(out)

    gap = {w: condition(False, w) - condition(True, w) for w in (15.0, 60.0)}
    assert gap[15.0] > 2.0 and gap[15.0] > gap[60.0]
