"""Editable builders, spatial consistency at both ends and segment transitions (2.17)."""
import copy

import numpy as np
import pytest

import propagon as pg
from propagon.geometry import SPEED_OF_LIGHT, angles_of

TX = pg.Transmitter([0.0, 0.0, 10.0])


def _rx(x=60.0, y=40.0, **kw):
    return pg.Receiver(position=[x, y, 1.5], **kw)


def _track(distance=60.0, spacing=0.5, state=None, start=(60.0, 40.0, 1.5)):
    t = pg.Track.linear(start=start, heading=0.3, distance=distance, speed=3, spacing=spacing)
    return t if state is None else t.add_segment(0, state=state)


def _gain(ch):
    return ch.path_powers().sum()


# ------------------------------------------------------------------ builders
@pytest.mark.parametrize("kw", [
    {}, dict(ground_reflection="wet-ground"), dict(near_field="3gpp", spherical_waves=True),
    dict(ssf_consistency=True, drifting="multi", polarization="geometric")])
def test_unedited_builder_equals_run(kw):
    sim = pg.Simulation("UMi", fc=28e9, seed=3, **kw)
    rx = pg.Receiver(_track())
    b = pg.Builder(sim, TX, rx)
    assert b.stage == "empty" and len(b) == 3
    a, c = sim.run(TX, rx), b.channels()[0][0]
    np.testing.assert_allclose(c.coeff, a.coeff, atol=1e-9 * np.abs(a.coeff).max())
    np.testing.assert_allclose(c.delays, a.delays)
    assert b.stage == "scatterers"


def test_stages_are_kept_and_edits_reach_the_channel():
    sim = pg.Simulation("UMi", fc=3.5e9, seed=1)
    b = pg.Builder(sim, TX, [_rx(), _rx(80.0)]).generate("large_scale")
    assert b.stage == "large_scale" and b[0].clusters is None
    b.generate("clusters")
    before = b[0].clusters.delays.copy()
    b.generate("scatterers")
    np.testing.assert_array_equal(b[0].clusters.delays, before)      # not drawn again
    b[0].clusters.powers[:] = 0.0
    b[0].clusters.powers[2] = 1.0
    p = b.channels()[0][0].path_powers()
    keep = np.unique(b[0].clusters.ray_group[2]) + (1 if b[0].clusters.k_factor > 0 else 0)
    other = np.setdiff1d(np.arange(p.size), np.append(keep, 0) if b[0].clusters.k_factor > 0 else keep)
    assert p[keep].sum() > 0 and np.all(p[other] == 0)


def test_set_values_changes_the_spreads():
    sim = pg.Simulation("UMi", fc=3.5e9, seed=1, spread_matching=True)
    rxs = [pg.Receiver(_track(1.0, 1.0, "NLOS", (60 + 5 * k, 40, 1.5)), name=str(k)) for k in range(30)]
    b = pg.Builder(sim, TX, rxs).generate("large_scale")
    loss = b[0].large_scale["loss_db"].copy()
    b.set_values("SF", b.values("SF") + 3.0)
    np.testing.assert_allclose(b[0].large_scale["loss_db"], loss - 3.0)
    b.set_values("DS", 200e-9)
    ds = [c[0].rms_delay_spread() for c in b.channels()]
    assert np.median(ds) == pytest.approx(200e-9, rel=0.1)
    c = b.copy()
    c.set_values("DS", 20e-9)
    assert b.values("DS")[0] == 200e-9          # the copy is independent
    assert np.median([x[0].rms_delay_spread() for x in c.channels()]) < 40e-9


def test_moved_scatterers_set_delays_and_angles():
    b = pg.Builder(pg.Simulation("UMi", fc=3.5e9, seed=1), TX, _rx()).generate()
    x = b[0]
    spot = np.array([30.0, 50.0, 5.0])
    x.scatterers.last_bounce[:] = spot
    x.scatterers.first_bounce[:] = spot
    x.clusters_from_scatterers()
    d = np.linalg.norm(spot - x.rx_position) + np.linalg.norm(spot - x.tx_position)
    first = 1 if x.clusters.k_factor > 0 else 0
    np.testing.assert_allclose(x.channel().delays[0, first:], d / SPEED_OF_LIGHT, rtol=1e-9)
    np.testing.assert_allclose(x.clusters.aoa, np.rad2deg(angles_of(spot - x.rx_position)[1]))


def test_split_and_arrays():
    b = pg.Builder(pg.Simulation("UMa", seed=1), [TX, pg.Transmitter([300, 0, 25])], [_rx(), _rx(90)])
    parts = b.split("tx")
    assert [len(p) for p in parts] == [2, 2] and parts[0][0] is b[0]
    c = b.with_arrays(rx=pg.AntennaArray(rows=1, cols=4)).channels()[0][0]
    assert c.coeff.shape[1] == 4
    np.testing.assert_allclose(c.delays, b.channels()[0][0].delays)


@pytest.mark.parametrize("first,second,k", [("NLOS", "NLOS", "none"), ("LOS", "NLOS", "old"),
                                            ("NLOS", "LOS", "new"), ("LOS", "LOS", "new")])
def test_add_paths_rules(first, second, k):
    sim = pg.Simulation("UMi", fc=3.5e9, seed=4)
    b = pg.Builder(sim, TX, pg.Receiver(_track(1.0, 1.0, first))).generate()
    x = b[0]
    n0, k0 = x.clusters.n_clusters, x.clusters.k_factor
    g0 = 10 ** (-x.large_scale["loss_db"][0] / 10)
    direct0, scat0 = g0 * k0 / (1 + k0), g0 / (1 + k0) * x.clusters.powers
    b.add_paths("UMa_" + second)
    cl = x.clusters
    g = 10 ** (-x.large_scale["loss_db"][0] / 10)
    np.testing.assert_allclose(g / (1 + cl.k_factor) * cl.powers[:n0], scat0)   # old paths unchanged
    assert cl.n_clusters > n0
    direct = g * cl.k_factor / (1 + cl.k_factor)
    if k == "none":
        assert cl.k_factor == 0
    elif k == "old":
        assert direct == pytest.approx(direct0)
    else:
        assert direct > 0 and direct != pytest.approx(direct0, rel=1e-6)
        assert x.large_scale["state"] == "LOS"
    ch = x.channel()
    assert ch.n_paths == cl.n_paths + (k != "none")


def test_add_paths_ground_reflection():
    plain = pg.Simulation("UMi", fc=3.5e9, seed=4)
    ground = pg.Simulation("UMi", fc=3.5e9, seed=4, ground_reflection="wet-ground")
    rx = pg.Receiver(_track(1.0, 1.0, "LOS"))
    b = pg.Builder(plain, TX, rx).generate().add_paths(ground)
    assert "ground_reflection" in b[0].channel().path_info
    b = pg.Builder(ground, TX, rx).generate()
    assert "ground_reflection" in b[0].channel().path_info
    b.add_paths(plain)
    assert "ground_reflection" not in b[0].channel().path_info


def test_added_cluster_power_delay_and_place():
    sim = pg.Simulation("UMi", fc=3.5e9, seed=2, atmosphere=None)
    b = pg.Builder(sim, TX, _rx()).generate()
    x = b[0]
    old = x.channel()
    p0, n = old.path_powers(), old.n_paths
    spot = np.array([20.0, 70.0, 8.0])
    b.add_clusters(spot, power_db=-10.0, n_rays=1, xpr_db=200.0)
    ch = x.channel()
    np.testing.assert_allclose(ch.path_powers()[:n], p0, rtol=1e-6)       # the others keep theirs
    d = np.linalg.norm(TX.position - x.rx_position)
    fs = (SPEED_OF_LIGHT / (4 * np.pi * d * 3.5e9)) ** 2
    assert 10 * np.log10(ch.path_powers()[-1] / fs) == pytest.approx(-10, abs=0.01)
    way = np.linalg.norm(spot - TX.position) + np.linalg.norm(spot - x.rx_position)
    assert ch.delays[0, -1] == pytest.approx(way / SPEED_OF_LIGHT)


def test_cluster_references():
    rx = pg.Receiver(pg.Track([[50.0, 0.0, 1.5]], orientations=[[90.0, 0.0, 0.0]]))
    b = pg.Builder(pg.Simulation("UMi", seed=2), TX, rx).generate()

    def place(ref):
        c = b.copy().add_clusters([10.0, 0.0, 1.0], position_reference=ref, n_rays=1)
        return c[0].scatterers.last_bounce[-1]
    np.testing.assert_allclose(place("absolute"), [10, 0, 1])
    np.testing.assert_allclose(place("rx"), [60, 0, 2.5])
    np.testing.assert_allclose(place("rx-heading"), [50, 10, 2.5], atol=1e-9)
    np.testing.assert_allclose(place("tx"), [10, 0, 11])
    e = (TX.position - [50, 0, 1.5]) / np.linalg.norm(TX.position - [50, 0, 1.5])
    p = place("los-from-rx") - [50, 0, 1.5]
    assert p @ e == pytest.approx(10) and p[1] == pytest.approx(0, abs=1e-9) and p[2] > 0
    with pytest.raises(ValueError):
        place("moon")


def test_layout_builders():
    lay = pg.Layout(tx=[TX, pg.Transmitter([200, 0, 10])], rx=[_rx(), _rx(90)],
                    scenario=["UMi", "UMa"], fc=3.5e9)
    bs = lay.builders(seed=1)
    assert sorted(b.sim.scenario.name for b in bs) == ["UMa", "UMi"] and [len(b) for b in bs] == [2, 2]
    assert len(lay.builders(split_tx=True, seed=1)) == 4


# ------------------------------------------------------------------ consistency
def test_consistency_across_transmitters():
    rx = _rx(150.0)

    def values(mode, step):
        sim = pg.Simulation("UMi", fc=3.5e9, seed=11, link_consistency=mode)
        out = []
        for k in range(300):
            t = pg.Transmitter([0.0, 40.0 * k, 10.0])
            u = pg.Transmitter([step, 40.0 * k, 10.0])
            r = _rx(150.0, 40.0 * k)
            out.append([sim.large_scale(q, r, force_state="NLOS")["lsp"]["SF"] for q in (t, u)])
        return np.corrcoef(np.array(out).T)[0, 1]
    assert abs(values("rx", 1.0)) < 0.25          # separate fields per transmitter
    assert values("both", 1.0) > 0.85             # 13 m decorrelation distance
    assert abs(values("both", 60.0)) < 0.3
    sim = pg.Simulation("UMi", seed=1, link_consistency="both")
    a = sim.large_scale(TX, rx, force_state="NLOS")["lsp"]["DS"]
    back = pg.Transmitter(rx.track.positions[0]), pg.Receiver(position=TX.position)
    x = sim._draw(("lsp", "NLOS", "DS"), TX, 10.0, rx.track.positions[0], TX.position)
    y = sim._draw(("lsp", "NLOS", "DS"), back[0], 10.0, TX.position, rx.track.positions[0])
    assert np.isfinite(a) and float(x) == pytest.approx(float(y))        # reciprocal


def test_shadowing_follows_a_moving_transmitter():
    tr = pg.Track.linear(start=[0, 0, 1.6], heading=0.0, distance=200, speed=10, spacing=1.0)
    still = pg.Track(np.repeat([[100.0, 20.0, 1.5]], tr.n_snapshots, axis=0), times=tr.times)
    prof = pg.Simulation("V2X-Urban", fc=6e9, seed=2).sf_profile(
        pg.Transmitter(track=tr), pg.Receiver(still), state="NLOS")
    assert np.std(prof["SF"]) > 1.0 and np.std(np.diff(prof["SF"])) < 0.7 * np.std(prof["SF"])
    with pytest.raises(ValueError):
        pg.Simulation("NTN-Urban", fc=2e9, link_consistency="both")


def test_k_factor_along_the_track():
    tx = pg.Transmitter([0.0, 0.0, 35.0])
    rx = pg.Receiver(_track(300.0, 2.0, "LOS", (100.0, 10.0, 1.5)))
    sim = pg.Simulation("RMa", fc=2e9, seed=1, k_profile=True)
    prof = sim.sf_profile(tx, rx)
    p = np.sum(np.abs(sim.run(tx, rx, segment_length=None).coeff) ** 2, axis=(1, 2))
    k = 10 * np.log10(p[:, 0] / p[:, 1:].sum(axis=1))
    assert np.std(prof["K"]) > 2
    assert np.corrcoef(k, prof["K"])[0, 1] > 0.7      # the rest is fast fading of the scattered paths
    assert np.mean(k - prof["K"]) == pytest.approx(0, abs=1.5)


# ------------------------------------------------------------------ long tracks
@pytest.mark.parametrize("transition", ["crossfade", "paired"])
def test_stream_equals_run(transition):
    sim = pg.Simulation("UMi", fc=3.5e9, seed=5, element_delays=True)
    rx = pg.Receiver(_track(110.0, 1.0))
    whole = sim.run(TX, rx, transition=transition)
    parts = list(sim.stream(TX, rx, transition=transition))
    assert len(parts) >= 4 and sum(p.n_snapshots for p in parts) == whole.n_snapshots

    def h(c):
        return c.frequency_response(50e6, 8, excess_delay=False)
    np.testing.assert_allclose(np.concatenate([h(p) for p in parts]), h(whole),
                               atol=1e-9 * np.abs(h(whole)).max())
    np.testing.assert_allclose(np.concatenate([p.loss_db for p in parts]), whole.loss_db)


def test_paired_transition_replaces_paths_one_by_one():
    sim = pg.Simulation("UMi", fc=3.5e9, seed=5)
    a = sim.run(TX, pg.Receiver(_track(20.0, 0.1, "NLOS")), segment_length=None)
    b = sim.run(TX, pg.Receiver(_track(20.0, 0.1, "NLOS", (79.1, 45.9, 1.5))), segment_length=None)
    out = {t: pg.merge_segments([a, b], 100, transition=t) for t in ("paired", "crossfade")}
    assert out["paired"].n_snapshots == a.n_snapshots + b.n_snapshots - 100

    def fading(c):       # share of paths that are neither absent nor at full strength mid-overlap
        t = a.n_snapshots - 50
        full = np.abs(np.concatenate([a.coeff[a.n_snapshots - 50], b.coeff[50]], axis=-1)).ravel()
        r = np.abs(c.coeff[t]).ravel() / full
        return np.mean((r > 0.02) & (r < 0.98))
    assert fading(out["crossfade"]) == 1.0
    assert fading(out["paired"]) < 0.25
    np.testing.assert_allclose(out["paired"].coeff[:100, ..., :a.n_paths], a.coeff[:100])
    # the total power stays between smooth limits
    p = 10 * np.log10(np.convolve(np.sum(np.abs(out["paired"].coeff) ** 2, axis=(1, 2, 3)),
                                  np.ones(20) / 20, "valid"))
    q = 10 * np.log10(np.convolve(np.sum(np.abs(out["crossfade"].coeff) ** 2, axis=(1, 2, 3)),
                                  np.ones(20) / 20, "valid"))
    assert np.max(np.abs(p - q)) < 8


def test_street_lengths_of_berlin():
    t = pg.Track.street(length=60000.0, street_length="berlin", turn_probability=1.0, spacing=1.0, rng=1)
    ang = np.unwrap(np.deg2rad(t.orientations[:, 0]))
    straight = np.abs(np.gradient(ang)) < 1e-6
    runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], straight, [0]]))))[::2]
    assert np.median(runs) == pytest.approx(126, rel=0.12)
    with pytest.raises(ValueError):
        pg.Track.street(street_length="paris")


# ------------------------------------------------------------------ delays per antenna pair
def test_element_delays():
    arr = pg.AntennaArray(rows=1, cols=16, h_spacing=4.0)
    sim = pg.Simulation("LOSonly", fc=3.5e9, seed=1, element_delays=True, spherical_waves=True,
                        atmosphere=None)
    tx = pg.Transmitter([0.0, 0.0, 10.0], array=arr)
    ch = sim.run(tx, _rx(5.0, 60.0))
    E = arr.with_fc(3.5e9).positions_gcs(np.eye(3)[None])[0]
    d = np.linalg.norm(tx.position + E - ch.rx_positions[0], axis=1)
    np.testing.assert_allclose(ch.element_delays[0, 0, :, 0], d / SPEED_OF_LIGHT, atol=1e-13)
    # phase slope over frequency of each element is its own delay
    H = ch.frequency_response(100e6, 64, excess_delay=False)[0, :, 0]
    slope = np.angle(H[1:] * H[:-1].conj()).mean(axis=0) / (-2 * np.pi * 100e6 / 64)
    np.testing.assert_allclose(np.mod(slope - d / SPEED_OF_LIGHT + 1e-9, 64 / 100e6), 1e-9, atol=1e-11)
    sub = ch.split_tx([[0, 1], [2]])
    assert sub[0].element_delays.shape[2] == 2
    assert ch.impulse_response(100e6, 8).shape == (1, 16, 8)


def test_element_delays_survive_saving(tmp_path):
    sim = pg.Simulation("UMi", seed=1, element_delays=True)
    ch = sim.run(TX, _rx())
    np.testing.assert_allclose(ch.element_delays[:, 0, 0], ch.delays, atol=1e-10)
    ch.save(tmp_path / "c.npz")
    np.testing.assert_array_equal(pg.Channel.load(tmp_path / "c.npz").element_delays, ch.element_delays)


# ------------------------------------------------------------------ XPR and spreads
def test_xpr_correlation():
    from propagon.params import LSPS, corr_key
    from propagon.scenarios.generic import GenericScenario
    tab = pg.get_scenario("3GPP_38.901_UMi_NLOS").tables["NLOS"]
    tab = copy.deepcopy(tab)
    ds = tab.correlation()[0]              # correlations with DS; XPR follows -0.8 DS
    tab.values.update({corr_key(n, "XPR"): -0.8 * float(c) for n, c in zip(LSPS[:7], ds)})
    tab.values.update({"XPR_sigma": 3.0, "XPR_lambda": 20.0})
    sim = pg.Simulation(GenericScenario({"NLOS": tab}), fc=3.5e9, seed=2)
    v = np.array([[ls["XPR"], np.log10(ls["DS"])] for ls in
                  (sim.large_scale(TX, _rx(60, 60 * k))["lsp"] for k in range(400))])
    assert np.corrcoef(v.T)[0, 1] == pytest.approx(-0.8, abs=0.12)
    cl = pg.Builder(sim, TX, _rx()).generate()[0]
    assert "XPR" in cl.lsp


def test_spread_matching():
    sims = {m: pg.Simulation("UMi", fc=28e9, seed=3, spread_matching=m) for m in (None, True)}
    err = {}
    for m, sim in sims.items():
        e = []
        for k in range(60):
            ch = sim.run(TX, pg.Receiver(_track(1.0, 1.0, "NLOS", (50 + 7 * k, 30, 1.5))))
            t, w = ch.delays[0], ch.path_info["power"]
            w = w / w.sum()
            e.append(np.sqrt(w @ t ** 2 - (w @ t) ** 2) / ch.lsp["DS"])
        err[m] = np.std(np.log10(e))
    assert err[True] < 0.04 and err[None] > 2 * err[True]   # sub-clusters add a little
