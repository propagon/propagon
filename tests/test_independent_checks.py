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
