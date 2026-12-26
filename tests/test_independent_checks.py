"""Checks against geometry and power budgets that do not use the code they test.

Each of these errors was in a release up to 9.0.0 while the tests of the module passed."""
import dataclasses

import numpy as np
import pytest

import propagon as pg
from propagon import ai, cdl, orbit
from propagon.system import DuplexSimulation, FrameConfig, Network, SystemSimulation, ftp3_traffic, link_budget
from propagon.system import planning
from propagon.system.fading import NetworkChannel


@pytest.fixture(scope="module")
def site():
    net = Network.hexagonal(isd=500, scenario="UMa", fc=3.5e9, n_rings=0)
    ues = net.drop_ues(6, seed=1)
    return net, ues, link_budget(net, ues, seed=1)


def test_best_beam_points_at_the_user():
    """A line-of-sight user is served by the beam whose azimuth and zenith are nearest to its direction."""
    b = ai.beam_dataset(150, "temporal", n_snapshots=1, speed_kmh=3.0, seed=5)
    los = b["los"]
    p = b["position"][los, 0]
    boresight = np.array([30.0, 150.0, 270.0])[b["sector"][los]]
    az = (np.degrees(np.arctan2(p[:, 1], p[:, 0])) - boresight + 180) % 360 - 180
    zen = np.degrees(np.arccos((p[:, 2] - 25.0) / np.linalg.norm(p - [0, 0, 25.0], axis=1)))
    az_grid = np.degrees(np.arcsin(np.linspace(-1, 1, 8) * np.sin(np.radians(60.0))))     # azimuth runs fastest
    zen_grid = np.linspace(95.0, 110.0, 4)
    i = b["best_tx"][los, 0]
    assert los.sum() > 20 and np.median(np.abs(az_grid[i % 8] - az)) < 8.0
    assert np.corrcoef(az, az_grid[i % 8])[0, 1] > 0.9
    near = zen > 105                                                       # users below the lower beams
    assert near.sum() > 5 and np.median(zen_grid[i // 8][near]) >= 105


def test_uplink_user_never_exceeds_its_maximum_power(site, monkeypatch):
    """A repeated and a new block in one slot share the maximum power of the user."""
    seen = []
    phy = SystemSimulation._ul_phy

    def spy(self, H, owner, p_prb):
        for u in np.unique(owner[owner >= 0]):
            prbs = self.rbg_prb[np.nonzero(owner == u)[1]].sum()
            seen.append(10 * np.log10(p_prb[u] * prbs))
        return phy(self, H, owner, p_prb)

    monkeypatch.setattr(SystemSimulation, "_ul_phy", spy)
    sim = SystemSimulation(site[2], direction="UL", n_slots=200, seed=2)
    sim.run()
    assert sim.p_max_dbm - 0.5 < max(seen) <= sim.p_max_dbm + 1e-6


def test_duplex_uplink_user_never_exceeds_its_maximum_power(site, monkeypatch):
    seen, blocks = [], []
    cov = DuplexSimulation._ul_cov

    def spy(self, H, tbs, p_ul, ul_ok):
        for u in {tb.u for tb in tbs}:
            mine = [self.rbg_prb[tb.rbgs].sum() for tb in tbs if tb.u == u]
            blocks.append(len(mine))
            seen.append(10 * np.log10(p_ul[u] * sum(mine)))
        return cov(self, H, tbs, p_ul, ul_ok)

    monkeypatch.setattr(DuplexSimulation, "_ul_cov", spy)
    pk = ftp3_traffic(len(site[1]), 0.1, 1e6, 8e6, seed=1)
    sim = DuplexSimulation(site[2], traffic=pk, frame=FrameConfig.tdd(), n_slots=200, seed=1)
    sim.run()
    assert max(blocks) > 1                                                 # the case is in the run
    assert max(seen) <= sim.p_max_dbm + 1e-6


def test_cells_on_different_carriers_are_refused(site):
    net, ues, lb = site
    plan = dataclasses.replace(lb, network=planning.plan_frequencies(lb, 3, anneal_steps=200).network)
    for run in (lambda: SystemSimulation(plan, n_slots=5).run(), lambda: DuplexSimulation(plan, n_slots=5).run(),
                lambda: NetworkChannel(plan, n_sites=1)):
        with pytest.raises(ValueError, match="same carrier"):
            run()


def test_ris_path_delay_relative_to_the_direct_path():
    ant = pg.AntennaArray(1, 1, "V", "omni")
    tx, rx = pg.Transmitter([0, 0, 10], ant), pg.Receiver(position=[60, 0, 1.5], array=ant)
    srf = pg.RIS([30, 30, 5], rows=4, cols=4, fc=28e9)
    d_ris = np.linalg.norm([30, 30, -5]) + np.linalg.norm([30, -30, -3.5])
    d_los = np.linalg.norm([60, 0, -8.5])
    for absolute, d in ((True, d_ris), (False, d_ris - d_los)):
        ch = pg.Simulation("LOSonly", fc=28e9, seed=1, absolute_delays=absolute).run_ris(tx, rx, srf)
        assert ch.delays[0, ..., -1] == pytest.approx(d / 299792458.0, abs=1e-13)


def test_explicit_delay_spread_of_100_ns():
    for ds in (99e-9, 100e-9, 101e-9):
        assert cdl.TDL.from_3gpp("EVA", ds).rms_delay_spread() == pytest.approx(ds, rel=1e-6)
        assert cdl.CDL.from_3gpp("V2X-Urban-NLOS", ds).rms_delay_spread() == pytest.approx(ds, rel=1e-6)
        assert cdl.TDL.from_3gpp("A", ds).rms_delay_spread() == pytest.approx(ds, rel=1e-3)
    assert cdl.TDL.from_3gpp("EVA").rms_delay_spread() == pytest.approx(357e-9, abs=1e-9)
    assert cdl.TDL.from_3gpp("A").delay_spread == cdl.CDL.from_3gpp("A").delay_spread == 100e-9


def test_minimum_elevation_of_zero_is_the_horizon():
    c = orbit.Constellation.walker_delta(550e3, 53.0, 12, 12, 1)
    el = c.ue_perspective(48.0, 11.0, 0.0, [0.0])["elevation"][:, 0]
    tr = c.tracks(48.0, 11.0, [0.0], min_elevation_deg=0.0)
    assert sorted(t.par["index"] for t in tr) == list(np.flatnonzero(el >= 0)) and 0 < len(tr) < 144


def test_csi_delay_of_zero_warns(site):
    with pytest.warns(UserWarning, match="one slot old"):
        SystemSimulation(site[2], n_slots=3, csi_delay=0, seed=1).run()


def test_edge_uplink_shares_the_power_over_its_resource_blocks():
    """No user sends more bits than Shannon allows for its whole power in the band it uses (up to 9.1.1 the power was
    that of 10 resource blocks and the rate that of the whole carrier)."""
    from propagon.system import mec
    net = Network.hexagonal(isd=2000, scenario="UMa", fc=3.5e9, n_rings=0, bandwidth=100e6)
    lb = link_budget(net, net.drop_ues(20, seed=2), seed=2)
    rate, _ = mec.uplink_rates(lb, ul_share=1.0, overhead=0.0)
    gain = lb.coupling_db[np.arange(lb.n_ues), lb.serving]
    noise = np.array([net.cells[c].noise_figure_db for c in lb.serving]) - 174.0
    b = 250 * 12 * 30e3                                                         # 90 % of 100 MHz
    snr = 10 ** ((23.0 + gain - noise - 10 * np.log10(b)) / 10)
    assert np.all(rate <= b * np.log2(1 + snr))
    far = (rate > 0) & (snr < 1)
    assert far.sum() >= 3
    ten, _ = mec.uplink_rates(lb, ul_share=1.0, overhead=0.0, n_prb=10)
    assert np.all(rate >= ten) and np.all(ten <= 10 * 12 * 30e3 * 8)
    # two users of one cell get half the band each: at least half the rate, at most the rate alone
    both = np.zeros(lb.n_ues, bool)
    both[np.flatnonzero(lb.serving == lb.serving[0])[:2]] = True
    half, _ = mec.uplink_rates(lb, both, ul_share=1.0, overhead=0.0)
    assert np.all(half[both] <= rate[both]) and np.all(half[both] >= 0.45 * rate[both])


def test_network_tools_refuse_mixed_carriers(site):
    """These tools put every cell on the first cell's carrier: a cell on another one would interfere in error."""
    from propagon.system import MobilitySimulation, network_map, rt_link_budget
    from propagon.system.duplex import gnb_gnb_links, ue_ue_links
    net, ues = site[0].copy(), site[1]
    net.cells[1] = dataclasses.replace(net.cells[1], fc=2.1e9)
    for f in (lambda: MobilitySimulation(net), lambda: gnb_gnb_links(net), lambda: ue_ue_links(net, ues),
              lambda: rt_link_budget(net, ues), lambda: network_map(net, None)):
        with pytest.raises(ValueError, match="same carrier"):
            f()


def test_ns3_export_keeps_to_what_the_file_can_say(tmp_path):
    """The file has one downtilt, and only the exported cells interfere in the comparison."""
    from propagon import AntennaArray
    from propagon.system import ns3
    net = Network.hexagonal(500.0, n_rings=1, scenario="UMa", fc=3.5e9, wrap_around=False, downtilt=12.0,
                            antenna=AntennaArray(1, 1, "V", "3gpp", fc=3.5e9))
    lb = link_budget(net, net.drop_ues(20, seed=1), seed=1)
    ns3.export_network(lb, tmp_path, cells=[4])
    users = np.load(tmp_path / "propagon_users.npy")
    (tmp_path / "results.txt").write_text("".join(f"{i} 1 {i + 1} 0 5 9 9 1 5 9\n" for i in range(len(users))),
                                          encoding="utf-8")
    c = ns3.compare(lb, ns3.read_results(tmp_path / "results.txt"), realizations=2)
    # a cell without neighbours has no interference, only noise
    around = ns3.compare(lb, ns3.read_results(tmp_path / "results.txt"), realizations=2, cells=range(21))
    assert c["n_propagon"] == 2 * len(users) and c["propagon_db"][3] > around["propagon_db"][3] + 8
    net.cells[5] = dataclasses.replace(net.cells[5], downtilt=6.0)
    with pytest.raises(ValueError, match="downtilt"):
        ns3.export_network(dataclasses.replace(lb, network=net), tmp_path)
    ns3.export_network(dataclasses.replace(lb, network=net), tmp_path, cells=range(5))


def test_large_scene_misses_no_corner(monkeypatch):
    """In a large scene only the edges that the transmitter sees are tried. Trying every edge gives the same power (up
    to 9.1.1 a path was missing now and then, because an edge was looked at in five points only)."""
    from propagon import raytrace
    rng = np.random.default_rng(3)
    s = pg.Scene()
    for x in range(-90, 91, 20):
        for y in range(-90, 91, 20):
            w, d = rng.uniform(8, 17, 2) / 2
            s.add_building([(x - w, y - d), (x + w, y - d), (x + w, y + d), (x - w, y + d)], height=rng.uniform(4, 25))
    rx = np.c_[rng.uniform(-90, 90, (2000, 2)), np.full(2000, 1.5)]
    rx = rx[s.inside(rx) < 0]
    rt = pg.RayTracer(s, max_depth=0, diffraction=True)
    for tx in np.array([(0.0, 0.0, 1.5), (0.0, 40.0, 10.0), (-20.0, 20.0, 1.5)]):
        n, power = [], []
        for most in (10 ** 9, 0):
            monkeypatch.setattr(raytrace, "ALL_FACES", most)
            n.append(len(rt._lit_edges(tx)))
            power.append(np.sum(np.abs(rt.trace(tx, rx, 3.5e9).a) ** 2, axis=(1, 2, 3)))
        assert n[1] < 0.8 * n[0]
        assert np.allclose(power[0], power[1], rtol=1e-9, atol=0)
