"""Propagon System 3.1: batched (GPU) loop and ray-traced networks."""
import numpy as np
import pytest

import propagon as pg
from propagon.antenna import AntennaArray
from propagon.coverage import Site
from propagon.radiomap import MapSurface
from propagon.system import Network, SystemSimulation, link_budget
from propagon.system.batched import (
    BatchedSimulation,
    coverage_utility,
    expected_goodput,
    fair_power_allocation,
    optimize_sites,
)
from propagon.system.rtnet import (
    RTNetworkChannel,
    network_map,
    rt_link_budget,
    rt_trajectory,
    rt_users,
    sample_frequencies,
)

try:
    import torch
except ImportError:                                                     # pragma: no cover
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="PyTorch not installed")


@pytest.fixture(scope="module")
def small_net():
    net = Network.hexagonal(isd=200.0, n_rings=1, sectors=3, h_bs=10.0, scenario="UMi", fc=3.5e9,
                            bandwidth=10e6, power_dbm=41.0)
    lbs = [link_budget(net, net.drop_ues(per_cell=3, seed=s), seed=s) for s in range(2)]
    return net, lbs


def test_batched_matches_reference(small_net):
    _, lbs = small_net
    bs = BatchedSimulation(lbs, n_slots=60)
    r = bs.run()
    for b, lb in enumerate(lbs):
        ref = SystemSimulation(lb, n_slots=60, seed=bs.sims[b].seed).run()
        assert (r.serving[b] == ref.serving).all()
        a, c = r.results()[b].summary(), ref.summary()
        assert a["cell_throughput_mbps"] == pytest.approx(c["cell_throughput_mbps"], rel=0.05)
        assert np.corrcoef(r.delivered_bits[b], ref.delivered_bits)[0, 1] > 0.97
        assert abs(a["initial_bler"] - c["initial_bler"]) < 0.04
    p = r.pooled()
    assert p["drops"] == 2 and p["users"] == r.delivered_bits.size


@needs_torch
def test_torch_equals_numpy(small_net):
    _, lbs = small_net
    a = BatchedSimulation(lbs, n_slots=30, backend="numpy").run()
    b = BatchedSimulation(lbs, n_slots=30, backend="torch", device="cpu", precision="double").run()
    assert np.allclose(a.delivered_bits, b.delivered_bits)
    assert np.allclose(a.olla_db, b.olla_db)
    c = BatchedSimulation(lbs, n_slots=30, backend="torch", precision="single").run()
    assert c.pooled()["cell_throughput_mbps"] == pytest.approx(a.pooled()["cell_throughput_mbps"], rel=0.05)


@pytest.mark.parametrize("sched", ["rr", "max-rate"])
def test_other_schedulers(small_net, sched):
    _, lbs = small_net
    r = BatchedSimulation(lbs[:1], n_slots=40, scheduler=sched, record=True).run()
    ref = SystemSimulation(lbs[0], n_slots=40, scheduler=sched, seed=r.config and None or 0)
    assert r.trace["grid"].shape == (40, 1, lbs[0].network.n_cells, r.config["n_rbg"])
    if sched == "rr":
        # full buffer round robin: one user per cell and slot gets every RBG it can use
        g = r.trace["grid"][:, 0]
        per = [len(set(row[row >= 0])) for row in g.reshape(-1, g.shape[-1])]
        assert np.mean(np.array(per) <= 1) > 0.95
    else:
        tp = r.delivered_bits[0]
        assert np.sum(tp > 0) < len(tp)          # max-rate starves some users
    assert ref is not None


def test_fair_power_allocation():
    g = np.array([[100.0, 10.0, 1.0, 5.0]])
    n = np.array([[2.0, 2.0, 2.0, 0.0]])
    P = np.array([6.0])
    for alpha in (0.0, 1.0, 4.0):
        p = fair_power_allocation(g, n, P, alpha=alpha)
        assert (n * p).sum() == pytest.approx(6.0, rel=1e-6)
        assert p[0, 3] == 0.0
    r = lambda p: n[0, :3] * np.log2(1 + p[0, :3] * g[0, :3])
    p0, p4 = fair_power_allocation(g, n, P, alpha=0.0), fair_power_allocation(g, n, P, alpha=8.0)
    assert r(p0).sum() >= r(p4).sum()                       # alpha = 0 maximises the sum rate
    assert r(p4).min() >= r(p0).min()                       # large alpha lifts the weakest user
    assert p4[0, 2] > p4[0, 0]                              # ... by giving it more power
    if torch is not None:
        pt = fair_power_allocation(torch.tensor(g), torch.tensor(n), torch.tensor(P), alpha=1.0)
        assert np.allclose(pt.numpy(), fair_power_allocation(g, n, P, alpha=1.0))


def test_fair_power_in_loop(small_net):
    _, lbs = small_net
    eq = BatchedSimulation(lbs[:1], n_slots=40, power_control="equal").run().results()[0].summary()
    fr = BatchedSimulation(lbs[:1], n_slots=40, power_control="fair", fairness=1.0).run().results()[0].summary()
    assert fr["cell_throughput_mbps"] > 0.7 * eq["cell_throughput_mbps"]


@needs_torch
def test_expected_goodput_gradient():
    rng = np.random.default_rng(0)
    x0 = 10 ** (rng.normal(8, 3, (2, 12)) / 10)
    x = torch.tensor(x0, requires_grad=True)
    g = expected_goodput(x, n_prb=10)
    assert np.allclose(g.detach().numpy(), expected_goodput(x0, n_prb=10))
    g.sum().backward()
    h = 1e-5
    for i, j in ((0, 3), (1, 7)):
        xp, xm = x0.copy(), x0.copy()
        xp[i, j] += h
        xm[i, j] -= h
        fd = (expected_goodput(xp, n_prb=10)[i] - expected_goodput(xm, n_prb=10)[i]) / (2 * h)
        assert x.grad[i, j].item() == pytest.approx(fd, rel=1e-3, abs=1e-6)
    # soft maximum is smooth and close to the hard one
    s = expected_goodput(torch.tensor(x0), n_prb=10, temperature=20.0)
    assert np.all(np.abs(s.numpy() - g.detach().numpy()) < 20.0 * np.log(29) + 1e-9)
    # utility from gains
    G = torch.tensor([[1e-9, 1e-11], [1e-11, 1e-9], [3e-10, 2e-10]], requires_grad=True)
    u, rate, srv = coverage_utility(G, torch.tensor([1.0, 1.0]), 1e-12, n_prb=20)
    u.backward()
    assert list(srv.numpy()) == [0, 1, 0] and torch.isfinite(G.grad).all()


@pytest.fixture(scope="module")
def city():
    sc = pg.city_grid(3, 3, seed=2)                    # streets at x, y = +-40 m
    sites = Site.tri_sector((40.0, 40.0, 25.0), 40.0, AntennaArray(2, 1, "V", "3gpp"), downtilt_deg=8, name="s")
    net = Network.from_sites(sites, fc=3.5e9, bandwidth=10e6)
    ues = rt_users(sc, n=12, seed=1, min_distance_to=[(40, 40, 0)])
    rt = pg.RayTracer(sc, max_depth=1, diffraction=True)
    lb = rt_link_budget(net, ues, tracer=rt)
    return sc, net, ues, rt, lb


def test_rt_link_budget_and_channel(city):
    sc, net, ues, rt, lb = city
    assert lb.coupling_db.shape == (12, 3) and lb.info["model"] == "ray-traced"
    assert (sc.inside(ues.position) < 0).all()
    srv_c = lb.coupling_db[np.arange(12), lb.serving]
    ok = srv_c > -250
    assert ok.mean() > 0.8
    ch = RTNetworkChannel(lb, n_sites=1)
    assert all(len(l) == 3 for l in ch.links)
    # wideband channel power (mean over ports and frequencies) ~ the non-coherent coupling
    w = ch.wideband_power_db(rx_sum=False) - 10 * np.log10(ch.response(0.0)[0].shape[-1])
    d = (w - lb.coupling_db)[ok, :][np.isfinite((w - lb.coupling_db)[ok, :])]
    assert np.median(np.abs(d)) < 3.0
    C, tau, nu = ch.user_coefficients(0)[0]
    assert C.ndim == 3 and len(tau) == len(nu) == len(C)
    r = SystemSimulation(lb, channel=ch, n_slots=40, n_links=3).run().summary()
    assert r["cell_throughput_mbps"] > 0
    b = BatchedSimulation([lb], channels=[ch], n_slots=40, sim_kw=dict(n_links=3)).run().results()[0].summary()
    assert b["cell_throughput_mbps"] == pytest.approx(r["cell_throughput_mbps"], rel=0.15)


def test_trajectory_and_batched(city):
    sc, _, _, rt, _ = city
    one = Network.from_sites([Site((40.0, 40.0, 25.0), 30.0, AntennaArray(2, 1, "V", "omni"), 0.0, 0.0, "bs")],
                             fc=3.5e9, bandwidth=10e6)
    start = np.array([[40.0, 70.0, 1.5], [70.0, 40.0, 1.5]])
    tr = rt_trajectory(one, start, velocity=[[0, 10, 0], [10, 0, 0]], n_slots=30, tracer=rt, retrace_every=10)
    assert tr.H.shape[:3] == (30, 2, 1) and tr.retraced.sum() == 3
    assert np.allclose(tr.freqs, sample_frequencies(tr.n_prb, tr.scs, 2))
    assert np.allclose(tr.positions[-1], start + 29 * tr.slot_s * np.array([[0, 10, 0], [10, 0, 0]]))
    r = BatchedSimulation.from_trajectory(tr, record=True).run()
    assert r.trace["eff_db"].shape == (30, 1, 2)
    assert r.delivered_bits.sum() > 0


def test_network_map(city):
    sc, net, _, rt, _ = city
    xs = np.arange(-100.0, 100.1, 20.0)
    X, Y = np.meshgrid(xs, xs)
    P = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 1.5)]
    surf = MapSurface(P, np.tile([0, 0, 1.0], (len(P), 1)), np.full(len(P), 400.0), sc.inside(P) < 0,
                      kind="grid", shape=X.shape, u=xs, v=xs)
    nm = network_map(net, surf, tracer=rt)
    assert nm.rx_dbm.shape == (3, len(P)) and nm.grid(nm.sinr_db).shape == X.shape
    s = nm.summary()
    assert 0 <= s["coverage"] <= 1 and s["points"] == int(surf.valid.sum())
    assert np.all(nm.se[~surf.valid] == 0)


@needs_torch
def test_optimize_sites_raises_utility():
    sc = pg.city_grid(3, 3, seed=2)
    rt = pg.RayTracer(sc, max_depth=1, diffraction=True)
    users = rt_users(sc, n=20, seed=5).position
    res = optimize_sites(rt, [(-40.0, -40.0, 45.0), (-50.0, -45.0, 45.0)], users, 3.5e9, steps=3, max_step=32.0)
    assert res.utility[-1] >= res.utility[0]
    assert res.positions.shape[1:] == (2, 3) and np.all(res.positions[:, :, 2] == 45.0)
