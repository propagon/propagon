"""Propagon System 2.0 module 3, part 1: TR 38.858 deployments, CLI links and calibration."""
import math

import numpy as np
import pytest

from propagon.system import Network
from propagon.system import duplex as DX


# --------------------------------------------------------------------------- #
# bundled company results (R1-2304212)
# --------------------------------------------------------------------------- #

def test_reference_data():
    r = DX.reference_38858("UMa-FR1", "gnb_ue")
    assert len(r["companies"]) == 21
    assert len(r["mean"]) == 101
    assert np.all(np.diff(r["mean"][5:96]) > 0)                  # a CDF
    assert np.all(r["min"] <= r["mean"] + 1e-9) and np.all(r["mean"] <= r["max"] + 1e-9)
    assert -118 < r["mean"][50] < -116
    for case in ("UMa-FR1", "InH-FR1", "DenseUrban-FR2", "InH-FR2"):
        for m in DX.METRICS:
            assert len(DX.reference_38858(case, m)["companies"]) >= 10
    # the sheet's L+S inter-UE block repeats its gNB-UE block: left out
    with pytest.raises(ValueError, match="repeats"):
        DX.reference_38858("InH-FR1", "inter_ue", "L+S")
    with pytest.raises(ValueError):
        DX.reference_38858("RMa", "gnb_ue")


def test_polarization_average():
    assert DX.POL_AVG_DB == pytest.approx(-3.0103, abs=1e-4)


# --------------------------------------------------------------------------- #
# layouts
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("rotation", [0.0, 30.0])
def test_cell_areas_tile_the_site(rotation):
    net = Network.hexagonal(500.0, n_rings=1, wrap_around=True, rotation=rotation)
    assert net.lattice_rotation == rotation
    want = math.sqrt(3) / 6 * 500.0 ** 2                          # a third of the site hexagon
    for ci in range(net.n_cells):
        p = net.cell_polygon(ci)
        x, y = p[:, 0], p[:, 1]
        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        assert area == pytest.approx(want, rel=1e-9)                # counter-clockwise, right size
        # the boresight runs through the middle of the area
        c = net.cells[ci]
        a = math.radians(c.azimuth)
        mid = np.asarray(c.position[:2]) + 100.0 * np.array([math.cos(a), math.sin(a)])
        assert DX._inside(mid[None], p)[0]


def test_clover_leaf_sectors_point_at_neighbours():
    net = Network.hexagonal(500.0, n_rings=1, wrap_around=True, rotation=30.0)
    pos = net.positions[:, :2]
    site = net.site_of_cell
    o = pos[0]
    nb = np.unique(np.round(pos[site != site[0]] - o, 6), axis=0)
    ang = np.sort(np.rad2deg(np.arctan2(nb[:, 1], nb[:, 0])) % 360)
    assert np.allclose(ang, [30, 90, 150, 210, 270, 330], atol=1e-6)
    for c in net.cells[:3]:
        assert any(abs(((c.azimuth - x) + 180) % 360 - 180) < 1e-6 for x in ang)
    # users drawn by the default rule stay in the rotated hexagons
    ues = net.drop_ues(per_cell=30, seed=1)
    assert len(ues) == 30 * net.n_cells


def test_cluster_drop_rules():
    net = DX.network_38858("UMa-FR1")
    ues = DX.drop_38858(net, "UMa-FR1", seed=4)
    assert len(ues) == 20 * net.n_cells
    cl = np.asarray(ues.cluster)
    assert np.sum(cl >= 0) == 16 * net.n_cells                   # 80 % in clusters
    assert np.all(ues.indoor == (cl >= 0)) and np.all(ues.in_car == (cl < 0))
    xy = ues.position[:, :2]
    D, _ = DX._wrap_xy(net, xy, xy)
    np.fill_diagonal(D, np.inf)
    assert D.min() >= 1.0                                         # users at least 1 m apart
    sites = np.array([c.position[:2] for c in net.cells])
    out = cl < 0
    assert DX._wrap_xy(net, xy[out], sites)[0].min() >= 35.0     # outdoor users 35 m from every site
    for ci in range(net.n_cells):
        poly = net.cell_polygon(ci)
        o = np.asarray(net.cells[ci].position[:2])
        mine = np.flatnonzero(ues.dropped_in == ci)
        assert np.all(DX._inside(xy[mine], poly, -1e-6))
        ctrs = []
        for k in np.unique(cl[mine][cl[mine] >= 0]):
            pts = xy[cl == k]
            assert len(pts) == 8
            ctrs.append(pts.mean(0))
            assert np.max(np.hypot(*(pts - pts.mean(0)).T)) <= 2 * 25.0
        assert len(ctrs) == 2
        assert np.hypot(*(ctrs[0] - ctrs[1])) > 50.0 - 2 * 25.0 * 0.5   # centres 50 m apart (means jitter)
        assert min(np.hypot(*(c - o)) for c in ctrs) > 60.0 - 25.0


def test_inh_bearing_and_pole_convention():
    net = DX.network_38858("InH-FR1")
    assert net.n_cells == 12 and all(c.azimuth == 90.0 and c.downtilt == 90.0 for c in net.cells)
    # boresight down: 5 dBi; horizontal: 5 - 12 dB, the same along the pole (y) and across it (x)
    g = DX._cell_gain_db(net, 0, np.array([[0, 0, -1.0], [1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]]))
    assert g[0] == pytest.approx(5.0, abs=0.05)
    assert np.allclose(g[1:], -7.0, atol=0.05)


# --------------------------------------------------------------------------- #
# cross-link interference links
# --------------------------------------------------------------------------- #

def test_gnb_gnb_links_are_reciprocal():
    net = DX.network_38858("UMa-FR1")
    g = DX.gnb_gnb_links(net, seed=2, h_rx=25.0)
    C = net.n_cells
    assert np.all(np.isnan(g.cl_db[g.co_site]))
    assert np.allclose(g.cl_db, g.cl_db.T, equal_nan=True)
    assert np.allclose(g.gain_tx_db, g.gain_rx_db.T, equal_nan=True)
    pairs = g.pairs()
    assert len(pairs) == C * (C - 3) and np.all(np.isfinite(pairs))
    # one LOS state and shadowing per site pair: equal for the 9 cell pairs of two sites
    s = net.site_of_cell
    a, b = np.flatnonzero(s == 0), np.flatnonzero(s == 1)
    assert len(np.unique(g.sf_db[np.ix_(a, b)])) == 1 and len(np.unique(g.los[np.ix_(a, b)])) == 1
    # LOS probability 0.75 up to one ISD
    los = [DX.gnb_gnb_links(net, seed=k, h_rx=25.0).los for k in range(30)]
    d = g.d2d
    near = (d > 0) & (d <= 501.0) & ~g.co_site
    share = np.mean([L[near].mean() for L in los])
    assert 0.65 < share < 0.85


def test_ue_ue_links():
    net = DX.network_38858("UMa-FR1")
    ues = DX.drop_38858(net, "UMa-FR1", seed=5)
    u = DX.ue_ue_links(net, ues, seed=5)
    assert np.all(u.d2d <= 50.0) and np.all(u.i < u.j)
    assert np.allclose(u.cl_db, -u.pl_db + u.sf_db - u.pen_db + DX.POL_AVG_DB)
    cl = np.asarray(ues.cluster)
    same = (cl[u.i] >= 0) & (cl[u.i] == cl[u.j])
    assert np.array_equal(same, u.same_building)
    assert np.all(u.pen_db[same] == 0.0)                         # one floor of one building
    other = (cl[u.i] >= 0) & (cl[u.j] >= 0) & ~same
    assert not np.any(u.los[other])                               # different buildings: NLOS
    M = u.matrix(len(ues))
    assert M.shape == (len(ues), len(ues)) and np.allclose(M, M.T)


# --------------------------------------------------------------------------- #
# calibration (TR 38.858 Annex C)
# --------------------------------------------------------------------------- #

def test_calibration_uma():
    r = DX.calibrate_38858("UMa-FR1", drops=10, seed=1)
    e = r.errors("gnb_ue")
    assert abs(e[9]) < 1.0 and np.max(np.abs(e)) < 2.0
    assert np.max(np.abs(r.errors("inter_gnb"))) < 3.5            # 21 site pairs per drop: noisy tails
    for m in DX.METRICS:
        assert r.within_spread(m) >= 0.9, m
    s = r.summary()
    assert s["gnb_ue"]["companies"] == 21 and "UMa-FR1" in r.table()


def test_calibration_inh():
    r = DX.calibrate_38858("InH-FR1", drops=10, seed=1)
    for m, tol in (("gnb_ue", 1.5), ("inter_gnb", 3.5), ("inter_ue", 1.5)):
        assert np.max(np.abs(r.errors(m))) < tol, m
        assert r.within_spread(m) >= 0.9, m
