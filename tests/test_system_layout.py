"""Propagon System module 1: layouts, user drops, link budget."""
import numpy as np
import pytest

from propagon.coverage import Site
from propagon.system import DropRule, Network, calibrate_layout, link_budget, sinr_map


def test_preset_sizes():
    assert Network.preset("38.901-UMa").n_cells == 57
    assert Network.preset("38.901-InH").n_cells == 36
    assert Network.preset("M.2412-InH-A").n_cells == 12
    du = Network.preset("M.2412-DenseUrban-C")
    assert len(du.cells_in("macro")) == 57 and len(du.cells_in("micro")) == 171
    for p in Network.PRESETS:
        net = Network.preset(p)
        assert net.summary()["cells"] == net.n_cells
    with pytest.raises(ValueError):
        Network.preset("nope")


def test_m2412_parameters():
    du = Network.preset("M.2412-DenseUrban-B")
    c = du.cells[0]
    assert c.fc == 30e9 and c.power_dbm == 40.0 and c.bandwidth == 80e6 and c.height == 25.0
    assert du.ue_noise_figure_db == 10.0 and du.ue_antenna_gain_db == 5.0
    assert du.area[2] == 200.0
    r = Network.preset("M.2412-Rural-C")
    assert r.area[2] == 6000.0 and r.cells[0].scenario == "RMa-LMLC" and r.ue_rule.d_in_max == 10.0
    # Table 5e: URLLC is 80 % outdoor, low loss, ISD 500 m in both configurations
    for conf, fc in (("A", 4e9), ("B", 0.7e9)):
        u = Network.preset(f"M.2412-UMa-URLLC-{conf}")
        assert u.area[2] == 500.0 and u.cells[0].fc == fc
        assert u.ue_rule.indoor == 0.2 and u.ue_rule.high_loss == 0.0
    m = Network.preset("M.2412-UMa-mMTC-B")
    assert m.area[2] == 1732.0 and m.ue_rule.indoor == 0.8 and m.ue_rule.floors == (1, 1)
    assert Network.preset("M.2412-InH-A").cells[0].scenario == "InH-Office-Open"


def test_drop_rule_and_wraparound():
    net = Network.preset("38.901-UMa")
    u = net.drop_ues(40, seed=3)
    assert len(u) == 57 * 40
    assert abs(u.indoor.mean() - 0.8) < 0.03
    assert abs(u.high_loss[u.indoor].mean() - 0.5) < 0.04
    assert np.all(u.height[~u.indoor] == 1.5)
    assert set(np.unique(u.floor[u.indoor])) <= set(range(1, 9))
    d = net.distances_2d(u.position[:, :2])
    assert d.min() >= 35.0 - 1e-9
    # with wrap-around no cell is farther than the cluster allows
    assert d.max() < 3 * 500.0
    # the nearest image of the own site is the site itself for central users
    c = u.position[np.hypot(*u.position[:, :2].T) < 100, :2]
    img = net.cell_images(c)
    assert np.allclose(img[:, 0], net.cells[0].position[:2])


def test_calibration_38901():
    for scen, cl_tol in (("UMa", 2.0), ("UMi", 2.0), ("InH", 1.0)):
        r = calibrate_layout(scen, 6e9, drops=6, seed=1)
        assert abs(r["coupling_loss"]["median_error_db"]) < cl_tol, scen
        assert abs(r["geometry"]["median_error_db"]) < 1.0, scen
        assert r["geometry"]["max_error_db"] < 1.5, scen


def test_small_cells_and_bias():
    net = Network.preset("M.2412-DenseUrban-C", seed=2)
    micro = net.cells_in("micro")
    pos = net.positions
    # every micro cell is inside the macro hexagon area, away from the macro site
    for i in micro:
        d = np.linalg.norm(pos[:57, :2] - pos[i, :2], axis=1)
        assert d.min() >= 40.0 - 1e-9 and d.min() < 200.0 / np.sqrt(3) + 1e-6
    u = net.drop_ues(seed=4)
    assert (u.cluster >= 0).mean() > 0.9
    a = link_budget(net, u, seed=4)
    b = link_budget(net, u, seed=4, bias_db={"micro": 6.0})
    share = lambda lb: np.isin(lb.serving, micro).mean()
    assert share(b) > share(a)
    s = a.summary()
    assert set(s["layers"]) == {"macro", "micro"}


def test_sinr_noise_and_load():
    net = Network.preset("38.901-UMi")
    u = net.drop_ues(10, seed=1)
    lb = link_budget(net, u, seed=1)
    assert np.all(lb.sinr_db() <= lb.geometry_db + 1e-9)
    assert np.all(lb.sinr_db(load=0.5) >= lb.sinr_db() - 1e-9)
    assert np.all(lb.rx_dbm[np.arange(len(u)), lb.serving] >= lb.rx_dbm.max(1) - 1e-9)


def test_sinr_map_spatial_consistency():
    net = Network.hexagonal(200.0, n_rings=1, h_bs=10.0, scenario="UMi", fc=3.5e9, power_dbm=44.0)
    x = np.arange(-60.0, 60.0, 2.0)
    m = sinr_map(net, x, np.array([150.0]), seed=2)
    sf = m["budget"].info["sf_db"][:, 0]
    los = m["budget"].los[:, 0]
    nl = ~los[:-1] & ~los[1:]
    a, b = sf[:-1][nl], sf[1:][nl]
    assert np.corrcoef(a, b)[0, 1] > 0.6   # NLOS SF decorrelation distance is 13 m in UMi
    assert m["sinr_db"].shape == (1, len(x))


def test_from_sites_and_indoor():
    sites = Site.tri_sector([0, 0, 30], 40.0) + Site.tri_sector([300, 0, 30], 40.0, name="b")
    net = Network.from_sites(sites, scenario="UMa", fc=3.5e9)
    assert net.n_cells == 6 and net.n_sites == 2 and net.wrap is None
    u = net.drop_ues(20, seed=1)
    lb = link_budget(net, u, seed=1)
    assert lb.coupling_db.shape == (120, 6)
    ind = Network.indoor(sectors=1, ue_rule=DropRule(indoor=0.0, min_distance=0.0, h_ut=1.0, floors=(1, 1)))
    u = ind.drop_ues(10, seed=1)
    assert np.all(np.abs(u.position[:, 0]) <= 60) and np.all(np.abs(u.position[:, 1]) <= 25)
    lb = link_budget(ind, u, seed=1)
    assert lb.los_serving.mean() > 0.5


def test_average_map_is_smooth():
    net = Network.preset("38.901-UMa", fc=3.5e9)
    x = np.linspace(-400, 400, 41)
    a = sinr_map(net, x, x, shadowing=False, los_mode="expected", seed=1)
    b = sinr_map(net, x, x, shadowing=False, los_mode="expected", seed=7)
    assert np.allclose(a["sinr_db"], b["sinr_db"])          # deterministic
    c = sinr_map(net, x, x, seed=1)                            # one realisation with shadowing

    def changes(bs):
        return (bs[:, 1:] != bs[:, :-1]).sum() + (bs[1:] != bs[:-1]).sum()

    assert changes(a["best_server"]) < 0.6 * changes(c["best_server"])
