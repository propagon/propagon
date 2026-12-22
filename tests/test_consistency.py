"""v1.4: SoS generators, small-scale spatial consistency, ATOA, sub-path methods,
multi-bounce drifting and builder tools."""
import numpy as np
import pytest

import propagon as pg
from propagon.clusters import LAPLACIAN_DECAY, RAY_OFFSETS, ray_offsets, wideband_ray_count
from propagon.drifting import multi_bounce
from propagon.geometry import SPEED_OF_LIGHT as C
from propagon.geometry import unit_vector
from propagon.sos import DualSoS, SoS, rand, randi, randn


@pytest.mark.parametrize("acf", ["exp", "gauss", "comb"])
@pytest.mark.parametrize("dims", [1, 2, 3])
def test_sos_follows_target_acf(acf, dims):
    s = SoS(10.0, acf, 300, dims, rng=1)
    d = np.linspace(0, 30, 13)
    assert np.max(np.abs(s.acf_approx(d) - s.target_acf(d))) < 0.05
    v = s.normal(np.random.default_rng(2).random((20000, 3)) * 1e6)
    assert abs(v.mean()) < 0.05 and abs(v.std() - 1) < 0.05


def test_sos_estimate_and_variates():
    s = SoS(10.0, "comb", 300, 3, rng=3)
    d, r = s.acf_estimate(3000, rng=0)
    assert np.max(np.abs(r - s.target_acf(d))) < 0.1
    pos = np.random.default_rng(1).random((20000, 3)) * 3000
    u = s.uniform(pos)
    assert u.min() >= 0 and u.max() < 1
    assert np.all(np.abs(np.histogram(u, 5)[0] / 20000 - 0.2) < 0.02)
    k = s.integers(pos, 4)
    assert set(np.unique(k)) == {0, 1, 2, 3}
    assert randn([5, 20], pos[:10], seed=1).shape == (2, 10)
    assert np.all((rand(5, pos[:10], seed=1) >= 0) & (rand(5, pos[:10], seed=1) < 1))
    ri = randi(5, pos[:500], 6, seed=1)
    assert ri.min() >= 1 and ri.max() <= 6


def test_dual_sos_is_reciprocal_and_correlated():
    ds = DualSoS(10.0, "exp", 300, 3, rng=3)
    r = np.random.default_rng(4)
    A, B = r.random((4000, 3)) * 2000, r.random((4000, 3)) * 2000
    assert np.allclose(ds(A, B), ds(B, A))
    v0, v1 = ds(A, B), ds(A, B + [5.0, 0, 0])
    assert abs(v0.std() - 1) < 0.05
    assert abs(np.corrcoef(v0, v1)[0, 1] - np.exp(-0.5)) < 0.06


def test_default_fields_unchanged_and_new_acfs_run():
    tx = pg.Transmitter([0, 0, 25])
    rx = pg.Receiver(position=[150, 30, 1.5])
    a = pg.Simulation("UMa", fc=3.5e9, seed=1).run(tx, rx)
    b = pg.Simulation("UMa", fc=3.5e9, seed=1, autocorrelation="exp", n_sinusoids=512,
                      sos_dims=2).run(tx, rx)
    assert np.allclose(a.coeff, b.coeff)
    for acf in ("gauss", "comb"):
        ch = pg.Simulation("UMa", fc=3.5e9, seed=1, autocorrelation=acf, sos_dims=3).run(tx, rx)
        assert np.isfinite(ch.coeff).all()
    with pytest.raises(ValueError):
        pg.Simulation("UMa", autocorrelation="nope")


def _clusters(sim, tx, x):
    rx = pg.Receiver(position=[x, 20.0, 1.5], name="r")
    return sim._segment(tx, rx, np.arange(1), sim._link_rng(tx, rx), 1e7)["channel"].clusters


def test_small_scale_spatial_consistency():
    tx = pg.Transmitter([0, 0, 25])
    sim = pg.Simulation("UMa", fc=3.5e9, seed=1, ssf_consistency=True,
                        autocorrelation="comb", sos_dims=3)
    a, b, far = _clusters(sim, tx, 200.0), _clusters(sim, tx, 200.25), _clusters(sim, tx, 600.0)
    n = min(a.n_clusters, b.n_clusters)
    assert np.allclose(a.delays[:n], b.delays[:n], rtol=0.03, atol=2e-9)  # 25 cm apart
    assert np.allclose(np.sort(a.aoa[:, 0])[:n], np.sort(b.aoa[:, 0])[:n], atol=2.0)
    m = min(a.n_clusters, far.n_clusters)
    assert not np.allclose(a.delays[:m], far.delays[:m], atol=3e-9)
    off = pg.Simulation("UMa", fc=3.5e9, seed=1, autocorrelation="comb", sos_dims=3)
    a2, b2 = _clusters(off, tx, 200.0), _clusters(off, tx, 200.25)
    k = min(a2.n_clusters, b2.n_clusters)
    assert not np.allclose(a2.delays[:k], b2.delays[:k], atol=3e-9)      # independent draws


def test_ssf_corr_distances_from_spec():
    from propagon.consistency import ssf_corr_dist
    assert ssf_corr_dist(pg.get_scenario("UMa"), "NLOS") == 50.0
    assert ssf_corr_dist(pg.get_scenario("UMi"), "LOS") == 12.0
    assert ssf_corr_dist(pg.get_scenario("InH"), "LOS") == 10.0


def test_absolute_time_of_arrival():
    from propagon.consistency import atoa_params
    assert atoa_params(pg.get_scenario("UMa")) == {"mu_lg": -7.4, "sigma_lg": 0.2, "corr_dist": 50.0}
    tx = pg.Transmitter([0, 0, 25])
    lg = []
    for k in range(150):
        r, a = 80 + 4 * k, 0.37 * k
        rx = pg.Receiver(position=[r * np.cos(a), r * np.sin(a), 1.5], name=f"u{k}")
        sim0 = pg.Simulation("UMa", fc=3.5e9, seed=k)
        sim1 = pg.Simulation("UMa", fc=3.5e9, seed=k, absolute_toa=True)
        c0, c1 = sim0.run(tx, rx), sim1.run(tx, rx)
        if c1.state == "LOS":
            assert np.allclose(c0.delays, c1.delays)
        else:
            dt = c1.delays - c0.delays
            assert np.allclose(dt, dt.flat[0])
            lg.append(np.log10(dt.flat[0]))
    assert abs(np.mean(lg) + 7.4) < 0.1
    with pytest.raises(ValueError):
        pg.Simulation("NTN-Urban", fc=2e9, absolute_toa=True)


def test_laplacian_and_wideband_subpaths():
    x = RAY_OFFSETS * np.sqrt(2)
    r = np.random.default_rng(0)
    v = []
    for _ in range(3000):
        X = np.stack([r.permutation(x) for _ in range(4)])
        w = np.exp(-LAPLACIAN_DECAY * np.abs(X).sum(0))
        v.append((w * X[0] ** 2).sum() / w.sum())
    assert abs(np.sqrt(np.mean(v)) - 1) < 0.02
    off = ray_offsets(10)
    assert off.size == 10 and abs(np.sqrt(np.mean(off ** 2)) - 1) < 1e-9
    assert wideband_ray_count(5e-9, 2, 3, 400e6, 0.0, 0.0, 0.1) == 20      # M_min
    assert wideband_ray_count(10e-9, 5, 3, 2e9, 1.0, 0.0, 0.01, m_max=1000) == 40 * 18
    tx = pg.Transmitter([0, 0, 25], array=pg.AntennaArray(4, 16, "V", "3gpp"))
    rx = pg.Receiver(position=[150, 30, 1.5])
    lap = pg.Simulation("UMa", fc=28e9, seed=2, subpath_method="laplacian").run(tx, rx)
    w = lap.clusters.ray_weights
    assert np.allclose(w.sum(1), 1) and w.std() > 0
    wb = pg.Simulation("UMa", fc=28e9, seed=2, subpath_method="wideband",
                       bandwidth=2e9).run(tx, rx)
    cl = wb.clusters
    rel = cl.ray_delays - cl.delays[:, None]
    assert rel.min() >= -1e-15 and np.all(rel.max(1) <= 2 * 10e-9)   # tau'' < 2 c_DS
    assert wb.n_paths == cl.n_clusters * cl.n_rays + (1 if wb.state == "LOS" else 0)
    p = pg.Simulation("UMa", fc=28e9, seed=2).run(tx, rx)
    assert abs(10 * np.log10(np.sum(np.abs(wb.coeff) ** 2) / np.sum(np.abs(p.coeff) ** 2))) < 3
    mm = pg.Simulation("UMa", fc=28e9, seed=2, subpath_method="mmmagic").run(tx, rx).clusters
    assert np.allclose(mm.ray_weights.sum(1), 1) and (mm.ray_delays >= mm.delays[:, None]).all()


def test_generic_tables_with_other_subpath_counts():
    from propagon.scenarios.generic import bundled_table
    t = bundled_table("3GPP_38.901_UMi_NLOS").copy()
    t["NumSubPaths"] = 10
    ch = pg.Simulation(pg.GenericScenario(t), fc=3.5e9, seed=1).run(
        pg.Transmitter([0, 0, 10]), pg.Receiver(position=[80, 10, 1.5]))
    assert ch.clusters.n_rays == 10 and np.isfinite(ch.coeff).all()


def test_multi_bounce_geometry():
    rng = np.random.default_rng(0)
    R = 300
    prx, ptx = np.array([100.0, 0, 1.5]), np.array([0, 0, 25.0])
    uA = unit_vector(np.deg2rad(rng.uniform(60, 120, R)), np.deg2rad(rng.uniform(-180, 180, R)))
    uD = unit_vector(np.deg2rad(rng.uniform(90, 110, R)), np.deg2rad(rng.uniform(-30, 30, R)))
    L = np.linalg.norm(ptx - prx) + rng.exponential(60, R) + 1.0
    a, b, c, single = multi_bounce(prx, ptx, uA, uD, L, d_min=1.0)
    lbs, fbs = prx + a[:, None] * uA, ptx + b[:, None] * uD
    fbs[single] = lbs[single]
    tot = (np.linalg.norm(fbs - ptx, axis=1) + np.linalg.norm(lbs - fbs, axis=1)
           + np.linalg.norm(lbs - prx, axis=1))
    ok = ~single
    assert ok.mean() > 0.8
    assert np.allclose(tot[ok], L[ok], atol=1e-6)
    assert np.all(a[ok] >= 1.0 - 1e-9) and np.all(b[ok] >= 1.0 - 1e-9) and np.all(c >= 0)


def test_multi_bounce_drifting_runs_and_keeps_power():
    tx = pg.Transmitter([0, 0, 10], array=pg.AntennaArray(2, 8, "V", "3gpp"))
    rx = pg.Receiver(track=pg.Track.linear([60, 0, 1.5], heading=90, distance=5, spacing=0.05))
    a = pg.Simulation("UMi", fc=3.5e9, seed=4).run(tx, rx)
    b = pg.Simulation("UMi", fc=3.5e9, seed=4, drifting="multi").run(tx, rx)
    pa, pb = np.mean(np.abs(a.coeff) ** 2), np.mean(np.abs(b.coeff) ** 2)
    assert abs(10 * np.log10(pb / pa)) < 1.0
    assert np.allclose(a.delays[0], b.delays[0])
    assert "first_bounce" in b.path_info


def test_scatterer_channel_and_add_paths():
    sim = pg.Simulation("UMi", fc=28e9, seed=2, atmosphere=None)
    tx = pg.Transmitter([0, 0, 10])
    rx = pg.Receiver(track=pg.Track.linear([50, 0, 1.5], heading=90, distance=2, spacing=0.05))
    sc = np.array([[30.0, 20, 5], [60, -15, 3]])
    ch = pg.scatterer_channel(sim, tx, rx, sc, powers=[1.0, 0.5])
    P = rx.track.positions
    exp = (np.linalg.norm(sc[None] - tx.position, axis=-1)
           + np.linalg.norm(sc[None] - P[:, None], axis=-1)) / C
    assert np.allclose(ch.delays[:, 1:], exp)
    assert np.allclose(ch.delays[:, 0], np.linalg.norm(P - tx.position, axis=1) / C)
    tot = np.sum(np.abs(ch.coeff) ** 2, axis=-1)[:, 0, 0]
    assert np.all(np.isfinite(tot))
    st = sim.run(tx, rx, segment_length=None)
    both = pg.add_paths(st, ch)
    assert both.n_paths == st.n_paths + ch.n_paths
    assert np.allclose(both.coeff[..., :st.n_paths], st.coeff)
    lin = 10 ** (-st.loss_db / 10) + 10 ** (-ch.loss_db / 10)
    assert np.allclose(both.loss_db, -10 * np.log10(lin))
    assert set(("DS", "P")) <= set(both.lsp)


def test_lsp_map_and_force_state():
    sim = pg.Simulation("UMa", fc=3.5e9, seed=3)
    tx = pg.Transmitter([0, 0, 25])
    m = pg.lsp_map(sim, tx, np.linspace(50, 300, 6), np.linspace(-40, 40, 3), state="NLOS")
    assert m["DS"].shape == (3, 6) and np.all(m["state"] == 0)
    assert np.all(np.isinf(m["K"]))
    m2 = pg.lsp_map(sim, tx, np.linspace(50, 300, 6), [0.0], state="LOS")
    assert np.all(m2["state"] == 1) and np.all(np.isfinite(m2["K"]))
