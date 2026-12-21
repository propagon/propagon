"""System 3.2: Poisson layouts, planning, CA/DC, sidelink and edge computing."""

import dataclasses
import math

import numpy as np
import pytest

import propagon.system as ps
from propagon.system import carriers, mec, planning, sidelink, stochastic


def test_ppp_closed_forms():
    # alpha = 4 without noise: 1 / (1 + sqrt(T) (pi/2 - atan(1/sqrt(T))))
    T = np.array([-5.0, 0.0, 5.0, 10.0])
    t = 10 ** (T / 10)
    ref = 1 / (1 + np.sqrt(t) * (math.pi / 2 - np.arctan(1 / np.sqrt(t))))
    assert np.allclose(stochastic.ppp_coverage(T, 5.0, 4.0), ref, atol=1e-6)
    assert abs(stochastic.mean_rate(alpha=4.0) - 1.49 / math.log(2)) < 0.01      # 1.49 nats/s/Hz
    assert stochastic.misr_ppp(4.0) == 1.0
    # multi-tier: densities and powers cancel, and agrees with one tier at high T
    h = stochastic.hetnet_coverage([10.0], [1, 10], [46, 30], 4.0)
    assert abs(h[0] - 2 / (math.pi * math.sqrt(10))) < 1e-9


def test_ppp_monte_carlo_matches():
    for c in stochastic.coverage_check(T_db=np.arange(-6.0, 13.0, 3.0), n_drops=6000, seed=1):
        assert c.max_error < 0.03, c.label


def test_poisson_network_runs():
    net = stochastic.poisson_network(10.0, 1200.0, sectors=3, seed=2)
    assert net.wrap is not None and net.n_cells % 3 == 0
    ues = stochastic.poisson_users(net, n=net.n_cells * 3, seed=3)
    lb = ps.link_budget(net, ues, seed=1)
    r = ps.BatchedSimulation([lb], n_slots=40).run()
    assert r.delivered_bits.sum() > 0
    ues2 = stochastic.poisson_users(net, n=200, clusters_per_km2=5, seed=1)
    assert len(ues2) == 200


@pytest.fixture(scope="module")
def hexlb():
    net = ps.Network.hexagonal(isd=500, n_rings=2, sectors=3)
    ues = net.drop_ues(per_cell=8, seed=1)
    return ps.link_budget(net, ues, seed=1)


def test_pci_plan_is_clean(hexlb):
    nb = planning.neighbour_relations(hexlb)
    assert nb.adjacency.any() and (nb.adjacency == nb.adjacency.T).all()
    net = hexlb.network
    p = planning.plan_pci(nb, net.site_of_cell, [c.azimuth for c in net.cells], iters=500)
    assert p.conflicts["collisions"] == 0 and p.conflicts["confusions"] == 0
    assert p.conflicts["mod3_cosite"] == 0
    assert p.conflicts["mod3_weight"] < p.random_conflicts["mod3_weight"]
    assert p.pci.min() >= 0 and p.pci.max() < 1008


def test_frequency_plan_beats_reuse1(hexlb):
    fp = planning.plan_frequencies(hexlb, 3, anneal_steps=4000)
    lb3 = dataclasses.replace(hexlb, network=fp.network)
    assert np.median(lb3.sinr_db()) > np.median(hexlb.sinr_db()) + 6.0
    assert fp.objective > fp.history[0] - 1e-9
    assert set(np.unique(fp.channel)) <= {0, 1, 2}


def test_capacity_plan(hexlb):
    cp = planning.capacity_plan(hexlb, demand_mbps=0.5, target=0.9)
    assert len(cp.sites) >= 1 and cp.info["served_share"][-1] >= cp.info["served_share"][0]
    r, srv, sinr, load = planning.user_rates(hexlb, np.ones(hexlb.network.n_cells, bool), 0.5e6)
    assert (load <= 1 + 1e-9).all() and r.max() <= 0.5e6 + 1


def test_carrier_aggregation():
    net = ps.Network.hexagonal(isd=200, n_rings=1, sectors=3, h_bs=10, scenario="UMi", fc=3.5e9,
                               bandwidth=20e6, power_dbm=44)
    ues = net.drop_ues(per_cell=2, seed=1)
    cars = [dict(fc=3.5e9), dict(fc=2.1e9)]
    one = carriers.carrier_aggregation(net, ues, cars[:1], n_slots=60, seed=1)
    two = carriers.carrier_aggregation(net, ues, cars, n_slots=60, seed=1)
    half = carriers.carrier_aggregation(net, ues, cars, ca_share=0.5, n_slots=60, seed=1)
    assert two.throughput_bps.mean() > 1.6 * one.throughput_bps.mean()
    assert (half.per_carrier[1][~half.capable] == 0).all()
    assert half.summary()["legacy_users"]["n"] == int((~half.capable).sum())


def test_dual_connectivity_and_split():
    mac = ps.Network.hexagonal(isd=500, n_rings=1, sectors=3, fc=2.1e9)
    sc = mac.add_small_cells(per_cell=1, fc=3.5e9, power_dbm=30, seed=1)
    small = ps.Network([c for c in sc.cells if c.layer == "micro"], mac.area, mac.wrap, mac.ue_rule)
    ues = mac.drop_ues(per_cell=3, seed=2)
    r = carriers.dual_connectivity(mac, small, ues, n_slots=50, seed=1)
    assert (r.dc >= r.mcg - 1e-6).all()
    sb = carriers.split_bearer([10e6, 10e6], [10e6, 1e3], file_bits=1e6, backhaul_ms=0.0)
    assert abs(sb["split"][0] - 0.5) < 1e-9 and sb["gain"][0] == pytest.approx(2.0)
    assert sb["split"][1] > 0.99


def test_sidelink_closed_form_and_sensing():
    rng = np.random.default_rng(10)
    Lh = 10000.0
    n = rng.poisson(0.02 * Lh)
    V = dict(x=rng.uniform(0, Lh, n), y=np.zeros(n), direction=np.ones(n), speed=np.zeros(n))
    cfg = sidelink.SidelinkConfig(channel="ideal", scheme="random", ideal_threshold_db=3.0, packet_bytes=(300,),
                                  packet_prob=(1.0,), mcs=4)
    r = sidelink.simulate_sidelink(cfg, sidelink.Highway(length=Lh), duration_s=6.0, warmup_s=0.5, seed=1,
                                   vehicles=V)
    noise = -174 + 10 * np.log10(r.info["subchannels_per_tx"] * 10 * 12 * 30e3) + 9
    snr1 = 23 - (32.4 + 20 * np.log10(6)) - noise
    a = r.info["transmitters"] / r.info["vehicles"]
    cf = sidelink.prr_random_closed_form(r.edges[:-1] + 10, n / Lh, a, r.info["resources"],
                                         r.info["slots_per_period"], 3.0, snr1)
    assert np.nanmax(np.abs(r.prr - cf)) < 0.04
    s = sidelink.simulate_sidelink(sidelink.SidelinkConfig(), duration_s=2.5, warmup_s=1.0, seed=1)
    q = sidelink.simulate_sidelink(sidelink.SidelinkConfig(scheme="random"), duration_s=2.5, warmup_s=1.0, seed=1)
    assert s.prr_at(310) > q.prr_at(310)
    assert 0.0 <= s.failures["collision"] < q.failures["collision"]
    assert sidelink.los_probability_highway(100.0) == pytest.approx(min(1, 2.1013e-6 * 1e4 - 0.2 + 1.0193))


def test_mec_queue_and_plan():
    net = ps.Network.hexagonal(isd=200, n_rings=1, sectors=3, h_bs=10, scenario="UMi", bandwidth=100e6,
                               power_dbm=44)
    lb = ps.link_budget(net, net.drop_ues(per_cell=3, seed=1), seed=1)
    tk = mec.Tasks(f_server_hz=10e9, independent_work=True)
    res = mec.simulate_offloading(lb, tk, "edge", duration_s=300, seed=3)
    site = net.site_of_cell[lb.serving]
    on = mec.uplink_rates(lb)[0] > 0
    s0 = np.bincount(site[on]).argmax()
    m = res.edge & (site[res.user] == s0)
    lam = ((site == s0) & on).sum() * tk.rate_hz
    assert res.server_sojourn_s[m].mean() == pytest.approx(float(mec.mm1_sojourn(lam, tk.f_server_hz / tk.cycles)),
                                                           rel=0.15)
    plan = mec.plan_offloading(lb, mec.Tasks())
    loc = mec.simulate_offloading(lb, mec.Tasks(), "local", duration_s=30, seed=1).summary()
    pl = mec.simulate_offloading(lb, mec.Tasks(), plan.offload, duration_s=30, seed=1).summary()
    assert pl["mean_ms"] < loc["mean_ms"]
