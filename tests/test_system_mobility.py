"""Propagon System 2.0 module 1: mobility (TR 36.839, TS 38.331, TS 38.321, TS 38.213, TS 38.133)."""
import math

import numpy as np
import pytest

from propagon.system import Cell, Network
from propagon.system import mobility as M


# --------------------------------------------------------------------------- #
# helpers: tiny networks with hand-made couplings (deterministic, no fading)
# --------------------------------------------------------------------------- #

class _Coupling:
    """propagation stand-in: ``fn(xy) -> (N, C)`` coupling in dB."""

    def __init__(self, fn):
        self.fn = fn

    def coupling_db(self, xy, h_ue=1.5):
        return self.fn(np.asarray(xy, float).reshape(-1, 2))


def _net(positions, layers=None, azimuths=None):
    cells = []
    for i, p in enumerate(positions):
        cells.append(Cell(position=(p[0], p[1], 25.0), site=i, azimuth=0.0 if azimuths is None else azimuths[i],
                          power_dbm=46.0, fc=2e9, bandwidth=10e6, scenario="36.814",
                          layer="macro" if layers is None else layers[i]))
    return Network(cells=cells, area=("rect", (-2000.0, 2000.0), (-2000.0, 2000.0)))


def _sim(net, fn, ho, path, speed_kmh, duration, **kw):
    return M.MobilitySimulation(net, ho, mobility=M.Path(path), propagation=_Coupling(fn), speed_kmh=speed_kmh,
                                duration=duration, n_ues=1, fading=None, seed=0, **kw)


def _pl(d):
    return -(128.1 + 37.6 * np.log10(np.maximum(d, 35.0) / 1e3))


# --------------------------------------------------------------------------- #
# reference data and formulas
# --------------------------------------------------------------------------- #

def test_reference_36839_parameter_sets_and_checks():
    ref = M.reference_36839()
    sets = ref["sets"]
    assert [sets[str(k)]["ttt_ms"] for k in range(1, 6)] == [480, 160, 160, 80, 40]
    assert [sets[str(k)]["a3_offset_db"] for k in range(1, 6)] == [3, 3, 2, 1, -1]
    assert [sets[str(k)]["filter_k"] for k in range(1, 6)] == [4, 4, 1, 1, 0]
    assert all(sets[str(k)]["l1_to_l3_ms"] == 200 for k in range(1, 6))
    # the company averages of the workbooks reproduce the TR 36.839 tables
    assert ref["checks"] and all(abs(v) < 1e-3 for v in ref["checks"].values())
    hot = ref["hotspot"]
    assert len(hot["hof_rate_pct"]["companies"]) == 11 and len(hot["rlf_per_ue_s"]["companies"]) == 13
    assert len(ref["large_area"]["companies"]) == 16
    ho = M.Handover.set_36839(3)
    assert (ho.ttt, ho.a3_offset_db, ho.filter_k, ho.l1_window) == (0.16, 2.0, 1, 0.2)


def test_pattern_and_pathloss_36814():
    assert M.pattern_36814(0.0, 15.0) == pytest.approx(0.0)
    assert M.pattern_36814(70.0, 15.0) == pytest.approx(-12.0)          # 3 dB beamwidth: 12 (phi/phi3dB)^2
    assert M.pattern_36814(0.0, 25.0) == pytest.approx(-12.0)           # 10 deg below the 15 deg tilt
    assert M.pattern_36814(70.0, 25.0) == pytest.approx(-24.0)
    assert M.pattern_36814(180.0, 15.0) == pytest.approx(-25.0)         # front-to-back A_m
    assert M.pattern_36814(100.0, 40.0) == pytest.approx(-25.0)         # A = -min(-(A_H + A_V), A_m)
    assert M.pathloss_36814(1000.0, "macro") == pytest.approx(128.1)
    assert M.pathloss_36814(1000.0, "pico") == pytest.approx(140.7)
    assert M.pathloss_36814(10.0, "macro") == pytest.approx(M.pathloss_36814(35.0, "macro"))


def test_l3_filter_keeps_its_time_characteristics():
    ho = M.Handover(filter_k=4, l3_period=0.2)
    assert ho.filter_a == pytest.approx(0.5)                             # a = 1 / 2^(k/4)
    fast = M.Handover(filter_k=4, l3_period=0.04)
    assert (1 - fast.filter_a) ** 5 == pytest.approx(0.5)                # five 40 ms steps = one 200 ms step
    assert M.Handover(filter_k=0).filter_a == pytest.approx(1.0)
    with pytest.raises(ValueError):
        M.Handover(ttt=0.015)


def test_sliding_l1_and_beam_consolidation():
    rs = np.array([[-80.0], [-90.0], [-np.inf], [-70.0]])
    err = np.array([[1.0], [-1.0], [0.0], [0.5]])
    l1 = M._sliding_l1(rs, err, 2)
    lin = lambda *v: 10 * np.log10(np.mean([10 ** (x / 10) for x in v]))
    assert l1[0, 0] == pytest.approx(-79.0)
    assert l1[1, 0] == pytest.approx(lin(-80, -90) + 0.0)
    assert l1[2, 0] == pytest.approx(-90.0 - 1.0)                        # one sample in the window
    assert l1[3, 0] == pytest.approx(-70.0 + 0.5)
    beams = np.array([-80.0, -83.0, -90.0, -100.0])
    assert M.consolidate_beams(beams) == -80.0                            # best beam (TS 38.331 5.5.3.3)
    assert M.consolidate_beams(beams, 3, -85.0) == pytest.approx(lin(-80, -83))   # beams above the threshold
    assert M.consolidate_beams(beams, 2, -95.0) == pytest.approx(lin(-80, -83))   # at most n_average beams
    assert M.consolidate_beams(beams, 3, -79.0) == -80.0                  # best beam not above it: best beam


def _j0(x):
    t = (np.arange(4000) + 0.5) * np.pi / 4000                           # midpoint rule over [0, pi]
    return np.cos(np.multiply.outer(x, np.sin(t))).mean(-1)


@pytest.mark.parametrize("fd", [20.0, 300.0])
def test_jakes_processes_autocorrelation(fd):
    dt = 1e-3 if fd < 100 else 2e-3                                       # 300 Hz sampled below 2 fd: aliased
    z = M.jakes_processes(400, 2048, fd, dt, np.random.default_rng(1)).astype(complex)
    assert np.mean(np.abs(z) ** 2) == pytest.approx(1.0, abs=0.03)
    for lag in (1, 3, 8):
        acf = np.mean(z[:, lag:] * np.conj(z[:, :-lag])).real
        assert acf == pytest.approx(_j0(2 * np.pi * fd * lag * dt), abs=0.05)


def test_tap_fading_band_gain_statistics():
    tf = M.TapFading("ETU", n_rx=1, bands=(72, 600))
    g6, g50 = tf.band_gains(40000, 100.0, 0.01, np.random.default_rng(2))
    for g, a in zip((g6, g50), tf.factors):
        lam = (np.abs(a) ** 2).sum(1)                                     # eigenvalues of M = D R D
        assert lam.sum() == pytest.approx(1.0, abs=1e-5)
        assert g.mean() == pytest.approx(1.0, abs=0.03)
        assert g.var() == pytest.approx((lam ** 2).sum(), rel=0.1)
    assert g6.var() > 2 * g50.var()                                       # wider band, less fading


def test_shadowing_map_statistics():
    net = M.network_36839("large-area")
    sh = M.HetNet36814(net, seed=3)
    flat = M.HetNet36814(net, seed=3, shadowing=False)
    rng = np.random.default_rng(0)
    xy = rng.uniform(-600, 600, (3000, 2))
    d = sh.coupling_db(xy) - flat.coupling_db(xy)
    macro = net.cells_in("macro")
    pico = net.cells_in("pico")
    assert d[:, macro].std() == pytest.approx(8.0, rel=0.1)
    assert d[:, pico].std() == pytest.approx(10.0, rel=0.1)
    assert np.allclose(d[:, 0], d[:, 1])                                  # sectors of a site: correlation 1
    assert np.corrcoef(d[:, 0], d[:, 3])[0, 1] == pytest.approx(0.5, abs=0.1)   # sites: 0.5
    step = np.c_[np.full(len(xy), 25.0), np.zeros(len(xy))]
    d2 = sh.coupling_db(xy + step) - flat.coupling_db(xy + step)
    assert np.corrcoef(d[:, 0], d2[:, 0])[0, 1] == pytest.approx(0.5, abs=0.08)  # 0.5 at 25 m


def test_trajectories():
    rng = np.random.default_rng(4)
    hs = M.Hotspot((100.0, 50.0), 100.0)
    xy = hs.trajectory(30 / 3.6, 20000, M.DT, rng)
    r = np.linalg.norm(xy - [100.0, 50.0], axis=1)
    assert r.max() <= 100.0 + 1e-6 and r.min() < 20.0
    assert np.allclose(np.linalg.norm(np.diff(xy, axis=0), axis=1).max(), 30 / 3.6 * M.DT, rtol=1e-6)
    net = M.network_36839("macro-only")
    wa = M.WrapAround(net)
    xy = wa.trajectory(120 / 3.6, 30000, M.DT, rng)
    assert np.abs(xy).max() < 5 * 500.0                                    # stays in the 19-site cluster
    p = M.Path([(0, 0), (10, 0), (10, 10)]).trajectory(10.0, 400, M.DT)
    assert np.allclose(p[100], (10, 0)) and np.allclose(p[-1], (10, 10))


# --------------------------------------------------------------------------- #
# state machine: deterministic scenarios
# --------------------------------------------------------------------------- #

def test_a3_time_to_trigger_and_handover_timing():
    net = _net([(0, 0), (1000, 0)])
    fn = lambda xy: np.c_[_pl(np.hypot(xy[:, 0], xy[:, 1])), _pl(np.hypot(xy[:, 0] - 1000, xy[:, 1]))]
    ho = M.Handover(a3_offset_db=3.0, ttt=0.16, filter_k=0, meas_error_db=0.0)
    r = _sim(net, fn, ho, [(300, 0), (700, 0)], 30.0, 40.0).run()
    hos = [e for e in r.events if e["kind"] == "ho"]
    assert len(hos) == 1 and (hos[0]["src"], hos[0]["dst"]) == (0, 1)
    x_a3 = 1000 * 10 ** (3 / 37.6) / (1 + 10 ** (3 / 37.6))               # B 3 dB above A
    t_a3 = (x_a3 - 300) / (30 / 3.6)
    delay = hos[0]["t"] - t_a3                                            # L1 lag + TTT + preparation + execution
    assert 0.16 + 0.05 + 0.04 < delay < 0.16 + 0.05 + 0.04 + 0.2
    assert r.n_hof() == 0 and r.rlf_per_ue_s() == 0


def test_radio_link_failure_after_t310():
    net = _net([(0, 0), (500, 0)])
    fn = lambda xy: np.c_[-130.0 - 0.5 * xy[:, 0], np.full(len(xy), -150.0)]
    ho = M.Handover(a3_offset_db=60.0, meas_error_db=0.0)                 # no handover
    r = _sim(net, fn, ho, [(0, 0), (400, 0)], 36.0, 10.0, trace=1).run()
    rlf = [e for e in r.events if e["kind"] == "rlf"]
    assert rlf and rlf[0]["state"] == "1"
    # T310 starts at the first out-of-sync indication (200 ms mean SINR below Qout = -8 dB)
    # and the radio link fails when it expires 1 s later
    sinr = r.traces[0]["sinr"][0]
    w = np.convolve(sinr, np.ones(20), "valid") / 20                     # w[i]: mean of steps i..i+19
    first = int(np.flatnonzero(10 * np.log10(w) < -8.0)[0]) + 19
    assert rlf[0]["t"] == pytest.approx((first + 100) * M.DT)


def test_state3_handover_failure():
    # cell B is strong only between x = 5 m and 5.8 m: the layer-3 result triggers A3 there, but
    # during the execution B is weak again, so the target SINR fails Qout (TR 36.839 HOF state 3)
    net = _net([(0, 0), (300, 0), (-300, 0)])

    def fn(xy):
        x = xy[:, 0]
        b = np.where((x >= 5.0) & (x < 5.8), -110.0, -150.0)
        return np.c_[np.full(len(x), -120.0), b, np.full(len(x), -130.0)]

    ho = M.Handover(a3_offset_db=1.0, ttt=0.0, filter_k=0, meas_error_db=0.0)
    r = _sim(net, fn, ho, [(0, 0), (100, 0)], 36.0, 3.0, ls_spacing=0.1).run()   # resolve the 0.8 m spot
    hof = [e for e in r.events if e["kind"] == "hof"]
    assert len(hof) == 1 and hof[0]["state"] == "3" and hof[0]["dst"] == 1
    assert r.hof_rate(state="3") == 100.0


def test_pingpong_and_time_of_stay():
    net = _net([(0, 0), (1000, 0)])
    fn = lambda xy: np.c_[_pl(np.hypot(xy[:, 0], xy[:, 1])), _pl(np.hypot(xy[:, 0] - 1000, xy[:, 1]))]
    ho = M.Handover(a3_offset_db=0.0, ttt=0.04, filter_k=0, meas_error_db=0.0)
    rlm = M.RadioLinkMonitoring(mts=2.0)
    r = _sim(net, fn, ho, [(480, 0), (515, 0), (470, 0)], 120.0, 4.0, rlm=rlm).run()
    hos = [e for e in r.events if e["kind"] == "ho"]
    assert [(e["src"], e["dst"]) for e in hos] == [(0, 1), (1, 0)]
    assert hos[1]["pingpong"] and 0.5 < hos[1]["tos"] < 2.0
    assert r.pingpong_rate() == 50.0 and r.short_tos(2.0) == 1
    r2 = _sim(net, fn, ho, [(480, 0), (515, 0), (470, 0)], 120.0, 4.0).run()       # MTS = 1 s
    assert r2.pingpong_rate() == (50.0 if r2.events[-1]["tos"] < 1.0 else 0.0)


def test_common_random_numbers_across_configurations():
    net = M.network_36839("hotspot")
    pico = net.cells_in("pico")[0]
    h = M.Handover.set_36839(4)
    h2 = M.Handover.set_36839(4, name="copy")
    sim = M.MobilitySimulation(net, [h, h2], M.Hotspot(net.cells[pico].position[:2]), speed_kmh=60,
                               duration=10, n_ues=4, mode="hotspot", seed=5)
    res = sim.run()
    a, b = res["Set 4"].events, res["copy"].events
    assert len(a) > 4 and [(e["t"], e["kind"], e["src"], e["dst"]) for e in a] == \
        [(e["t"], e["kind"], e["src"], e["dst"]) for e in b]


class _LastBits:
    """Propagation whose coupling differs from ``base`` in the last bits, like
    the same model under another BLAS build (macOS Accelerate vs OpenBLAS)."""

    def __init__(self, base, eps):
        self.base, self.eps, self.rng = base, eps, np.random.default_rng(1)

    def coupling_db(self, xy, h_ue=1.5):
        c = self.base.coupling_db(xy, h_ue)
        return c * (1.0 + self.eps * self.rng.standard_normal(c.shape))


def test_results_identical_across_platforms():
    # co-sited sectors often tie exactly (both back lobes at the maximum attenuation): the order
    # of those ties and last-bit differences of the coupling must not change the tracked cells and
    # so every fading draw after them (macOS CI once saw no handover where Linux saw two)
    net = M.network_36839("hotspot")
    pico = net.cells_in("pico")[0]

    def events(eps):
        kw = dict(speed_kmh=60, duration=10, n_ues=2, mode="hotspot", seed=5)
        sim = M.MobilitySimulation(net, M.Handover.set_36839(4), M.Hotspot(net.cells[pico].position[:2]), **kw)
        if eps:
            sim.propagation = _LastBits(sim.propagation, eps)
        return [(e["t"], e["kind"], e["src"], e["dst"]) for e in sim.run().events]

    ref = events(0.0)
    assert len(ref) > 0
    for eps in (1e-15, 1e-12):
        assert events(eps) == ref


def test_calibration_smoke():
    cal = M.calibrate_36839("hotspot", sets=(1, 5), speeds=(30,), n_ues=3, duration=20.0, seed=2)
    assert len(cal.rows) == 2 * 6
    assert all(np.isfinite(r["propagon"]) for r in cal.rows)
    pp = {r["set"]: r["propagon"] for r in cal.rows if r["metric"] == "ping-pong rate %"}
    assert pp[5] >= pp[1]
    assert 0.0 <= cal.within_range() <= 1.0
    assert "HOF rate overall %" in cal.table()


# --------------------------------------------------------------------------- #
# NR beams
# --------------------------------------------------------------------------- #

def test_beam_gains():
    bm = M.Beams(n_beams=8, angular_spread_deg=0.0)
    d = bm.directions()
    assert np.allclose(d, -52.5 + 15.0 * np.arange(8))
    g = bm.gains(d)
    assert np.allclose(np.diag(g), 8.0)                                   # peak = M columns
    assert np.allclose(bm.gains(-20.0), bm.gains(20.0)[::-1])
    smooth = M.Beams(angular_spread_deg=5.0).gains(d)
    assert np.all(np.diag(smooth) < 8.0) and np.all(np.argmax(smooth, axis=1) == np.arange(8))


def _arc(r, a0, a1, n=200):
    a = np.deg2rad(np.linspace(a0, a1, n))
    return np.c_[r * np.cos(a), r * np.sin(a)]


def test_beam_switching_follows_the_user():
    net = _net([(0, 0)])
    fn = lambda xy: np.full((len(xy), 1), -140.0)                         # noise-limited, SNR ~ 1 dB per beam gain 1
    ho = M.Handover(rsrp_period=0.02, meas_error_db=0.0)
    r = _sim(net, fn, ho, _arc(100.0, -50.0, 50.0), 60.0, 11.0, beams=M.Beams()).run()
    sw = [e for e in r.events if e["kind"] == "beam"]
    # 8 beams 15 deg apart: from -50 to +50 deg the UE passes 6 or 7 beam borders
    assert 5 <= len(sw) <= 8
    assert all(e["beam"] == e["previous"] + 1 for e in sw)
    assert r.n_events("bf") == 0 and r.rlf_per_ue_s() == 0


def test_beam_failure_detection_and_recovery():
    net = _net([(0, 0)])
    fn = lambda xy: np.full((len(xy), 1), -146.0)                         # SINR ~ 6 dB on the best beam
    ho = M.Handover(rsrp_period=0.02, meas_error_db=0.0)
    beams = M.Beams(switch_hysteresis_db=100.0)                           # the gNB never switches: only BFR
    sim = _sim(net, fn, ho, _arc(100.0, -50.0, 50.0), 60.0, 11.0, beams=beams, trace=1)
    r = sim.run()
    bf = [e for e in r.events if e["kind"] == "bf"]
    bfr = [e for e in r.events if e["kind"] == "bfr"]
    assert bf and len(bfr) == len(bf) and r.bfr_success_rate() == 100.0
    assert r.n_events("beam") == 0 and r.rlf_reasons()["ra"] == 0
    tr = r.traces[0]
    for e in bfr:
        n = int(round(e["t"] / M.DT))
        assert tr["beam"][n + 1] == e["beam"]
        # beam failure: BFI_COUNTER reached 3 at 20 ms indications; recovery one 40 ms attempt later
    assert all(abs(b["t"] - f["t"] - 0.04) < 1e-9 for f, b in zip(bf, bfr))
    # the served SINR before a failure was below Qout,LR (-8 dB) over the 100 ms BFD window
    n = int(round(bf[0]["t"] / M.DT))
    assert 10 * np.log10(tr["served_sinr"][n - 9:n + 1].mean()) < -8.0


def test_failed_recovery_is_a_radio_link_failure():
    net = _net([(0, 0)])
    fn = lambda xy: np.c_[-140.0 - 0.2 * np.maximum(xy[:, 0] - 100.0, 0)]  # the whole cell fades away
    ho = M.Handover(rsrp_period=0.02, meas_error_db=0.0)
    r = _sim(net, fn, ho, [(100, 0), (400, 0)], 60.0, 10.0, beams=M.Beams()).run()
    rlf = [e for e in r.events if e["kind"] == "rlf"]
    assert rlf and rlf[0].get("reason") == "ra"                           # random access problem
    assert r.rlf_reasons()["ra"] >= 1


def test_network_propagation_is_spatially_consistent():
    net = Network.preset("38.901-UMa", fc=3.5e9)
    prop = M.NetworkPropagation(net, seed=1, chunk=64)
    xy = np.c_[np.linspace(-200, 200, 150), np.full(150, 30.0)]
    a = prop.coupling_db(xy)
    b = prop.coupling_db(xy[::3])
    assert np.allclose(a[::3], b)
    other = M.NetworkPropagation(net, seed=2).coupling_db(xy)
    assert np.abs(other - a).max() > 3.0                                  # another seed, other maps


def test_nr_mobility_with_beams_runs():
    net = Network.preset("38.901-UMa", fc=3.5e9)
    ho = M.Handover(a3_offset_db=3.0, ttt=0.16, rsrp_period=0.02)
    sim = M.MobilitySimulation(net, ho, speed_kmh=60, duration=10, n_ues=2, fading="ETU", beams=M.Beams(),
                               seed=1)
    assert isinstance(sim.propagation, M.NetworkPropagation)
    r = sim.run()
    s = r.summary()
    assert s["ue_time_s"] == 20.0 and "beam_switch_per_ue_s" in s or r.n_events("beam") == 0
