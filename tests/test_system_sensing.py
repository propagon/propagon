"""Propagon System 2.0 module 4, part 1: UAV sensing networks (TR 38.765)."""
import math
from dataclasses import replace

import numpy as np
import pytest

from propagon.geometry import rotation_matrix, unit_vector
from propagon.system import sensing as SN

C = 299_792_458.0


# --------------------------------------------------------------------------- #
# configuration, deployment, targets
# --------------------------------------------------------------------------- #

def test_config_derived():
    c = SN.BASELINE_1
    assert c.n_sub == 1638 and c.n_symbols == 80                  # comb 2 of 273 PRBs; 40 ms of 0.5 ms slots
    assert c.resource_ratio == pytest.approx(1 / 14)              # sensing resource ratio option 1: 7.1 %
    assert c.range_bin_m == pytest.approx(C / (2 * 1638 * 2 * 30e3))
    assert c.max_radial_speed == pytest.approx(C / 4e9 / (4 * 0.5e-3))      # +-37.5 m/s
    n0 = 10 ** ((-174 + 10 * math.log10(30e3) + 5) / 10)
    assert c.noise_re_mw == pytest.approx(n0)
    si = replace(c, si_x_db=5.0).noise_re_mw - n0                 # -94 + 5 dBm in 100 MHz, per RE
    assert 10 * math.log10(si) == pytest.approx(-89.0 - 10 * math.log10(100e6 / 30e3))
    assert SN.BASELINE_2.power_dbm == 37.0 and c.votes() == 1
    assert replace(c, trp_selection="multiple").votes() == 2
    with pytest.raises(ValueError):
        replace(c, trp_selection="two")
    with pytest.raises(ValueError):
        replace(c, tx_beam="pencil")


def test_network_and_trp_sets():
    net = SN.uav_network()
    assert net.n_cells == 21 and net.wrap is None
    centre = SN.centre_cells(net)
    assert len(centre) == 3 and np.allclose(net.positions[centre][:, :2], 0.0)
    assert SN.selected_trps(net, SN.BASELINE_1) == centre
    multi = SN.selected_trps(net, replace(SN.BASELINE_1, trp_selection="multiple"))
    assert len(multi) == 9 and len({net.cells[i].site for i in multi}) == 7
    for i in multi[3:]:                                           # neighbour sectors look at the centre site
        c = net.cells[i]
        to = math.degrees(math.atan2(-c.position[1], -c.position[0]))
        assert abs((c.azimuth - to + 180) % 360 - 180) < 60.0 + 1e-6
    assert len(SN.selected_trps(net, replace(SN.BASELINE_1, trp_selection="all"))) == 21


def test_drop_targets():
    net = SN.uav_network()
    cfg = SN.BASELINE_1
    tg, sec = SN.drop_targets(net, cfg, np.random.default_rng(4))
    assert len(tg) == 15 and sorted(np.bincount(sec)[sec.min():].tolist()) == [5, 5, 5]
    P = np.array([t.position for t in tg])
    assert np.all((P[:, 2] >= 25.0) & (P[:, 2] <= 300.0))
    for t, ci in zip(tg, sec):
        assert SN._in_polygon(t.position[None, :2], net.cell_polygon(ci))[0]
        assert t.kind == "uav-small" and t.velocity[2] == 0.0 and np.linalg.norm(t.velocity) <= 50.0 + 1e-9
    D = np.linalg.norm(P[:, None] - P[None], axis=2) + np.eye(len(P)) * 1e9
    assert D.min() >= 10.0
    assert np.min(np.linalg.norm(P[:, None] - net.positions[None], axis=2)) >= 10.0


# --------------------------------------------------------------------------- #
# range-Doppler processing
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("window", ["hann", "blackman-harris"])
def test_windowed_kernel(window):
    n = 24
    k = np.arange(n)
    a = SN.WINDOWS[window]
    w = sum(((-1) ** l) * c * np.cos(2 * np.pi * l * k / n) for l, c in enumerate(a))
    w = w * math.sqrt(n / np.sum(w ** 2))
    y = np.array([-0.3, 0.0, 0.013, 0.25, 1.7])
    ref = np.array([np.sum(w * np.exp(-2j * np.pi * k * yy)) for yy in y])
    assert np.allclose(SN._windowed(y, n, window), ref, atol=1e-9)


@pytest.mark.parametrize("window", ["hann", "blackman-harris"])
def test_rd_map_closed_form_matches_fft(window):
    """The per-path patches equal the windowed 2D DFT of the channel after MTI."""
    cfg = replace(SN.BASELINE_1, n_prb=8, cpi_ms=16.0, max_range_m=1e5, window=window)   # K = 48, M = 32
    K, M = cfg.n_sub, cfg.n_symbols
    rd = SN._RDMap(cfg, 2, np.random.default_rng(0))
    tau = np.array([2 * 512.3 / C, 2 * 700.0 / C])
    nu = np.array([180.0, -2.3])                                   # the second path is almost static
    amp = np.array([[1.0, 0.5j], [0.3, -0.2]])
    Z = rd.add_paths(np.zeros((rd.R, M, 2), np.complex64), amp, tau, nu, min_peak=0.0)
    kk, mm = np.arange(K), np.arange(M)
    df, ts = cfg.comb * cfg.scs, cfg.t_sense
    co = SN.WINDOWS[window]

    def win(n):
        x = np.arange(n)
        w = sum(((-1) ** l) * c * np.cos(2 * np.pi * l * x / n) for l, c in enumerate(co))
        return w * math.sqrt(n / np.sum(w ** 2))
    H = np.einsum("pn,pk,pm->kmn", amp, np.exp(-2j * np.pi * np.outer(tau, kk) * df),
                  np.exp(2j * np.pi * np.outer(nu, mm) * ts))
    H = H - H.mean(axis=1, keepdims=True)                          # MTI
    H = H * win(K)[:, None, None] * win(M)[None, :, None]
    ref = np.fft.fft(np.fft.ifft(H, axis=0) * K, axis=1) / math.sqrt(K * M)   # range IDFT, Doppler DFT
    ref = ref[:rd.R]
    peak = np.abs(ref).max()
    tol = 2e-3 if window == "hann" else 2e-5                       # truncated sidelobes beyond +-8 bins
    assert np.max(np.abs(Z - ref)) < tol * peak


def test_rd_noise_unit_power():
    cfg = replace(SN.BASELINE_1, max_range_m=300.0)
    rd = SN._RDMap(cfg, 8, np.random.default_rng(1))
    z = rd.noise()
    p = np.mean(np.abs(z[:, 4:-3]) ** 2)                           # away from the MTI notch
    assert p == pytest.approx(1.0, abs=0.02)
    assert np.mean(np.abs(z[:, 0]) ** 2) < 0.6                     # zero Doppler removed


def test_threshold():
    t = SN._threshold(1e-4, 128)
    assert 1 - (1 - (1 + t) * math.exp(-t)) ** 128 == pytest.approx(1e-4, rel=1e-3)
    rng = np.random.default_rng(2)
    x = rng.gamma(2.0, 1.0, (200000, 32)).max(axis=1)
    t3 = SN._threshold(1e-2, 32)
    assert np.mean(x > t3) == pytest.approx(1e-2, rel=0.15)


# --------------------------------------------------------------------------- #
# receiver: one synthetic echo
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def trp0():
    sim = SN.SensingSimulation(SN.BASELINE_1, seed=1)
    rx, R = sim._receiver(0)
    return sim, rx, R


def _echo(sim, R, az, el, r, v_r, scale=1.0, rng=0, second=None):
    cfg = sim.cfg
    lam = C / cfg.fc
    dirs = [R @ unit_vector(math.radians(90 - el), math.radians(az))]
    if second is not None:
        dirs.append(R @ unit_vector(math.radians(90 - second[1]), math.radians(second[0])))
    dirs = np.array(dirs)
    Rn = np.broadcast_to(R, (len(dirs), 3, 3))
    et = sim.panel.tx_field(dirs, Rn)
    fr = sim.panel.rx_field(dirs, Rn)
    pl = 28 + 22 * math.log10(r) + 20 * math.log10(cfg.fc / 1e9)
    g = 10 ** ((-2 * pl + 10 * math.log10(4 * math.pi / lam ** 2) - 12.81) / 10) * scale
    H = np.zeros((2, 2, len(dirs)), complex)
    H[0, 0], H[1, 1] = 1.0, -1.0
    H *= math.sqrt(g)
    if second is not None:
        H[:, :, 1] *= np.exp(1j * 0.7)
    e = np.einsum("abp,pb->pa", H, et)
    amp = np.einsum("pna,pa->pn", fr, e) * math.sqrt(cfg.p_re_mw / cfg.noise_re_mw)
    rd = SN._RDMap(cfg, sim.panel.n_rx, np.random.default_rng(rng))
    n = len(dirs)
    return rd.add_paths(rd.noise(), amp, np.full(n, 2 * r / C), np.full(n, -2 * v_r / lam))


@pytest.mark.parametrize("az,el", [(0.0, 5.0), (25.0, 20.0), (-40.0, 60.0)])
def test_single_echo(trp0, az, el):
    sim, rx, R = trp0
    r, vr = 220.0, 7.3
    Z = _echo(sim, R, az, el, r, vr)
    peaks, T, thr = rx.detect(Z)
    dets = rx.estimate(Z, T, peaks[:4])
    d = dets[0]
    truth = sim.net.cells[0].position + r * (R @ unit_vector(math.radians(90 - el), math.radians(az)))
    assert d.range_m == pytest.approx(r, abs=0.3)
    assert d.radial_velocity == pytest.approx(vr, abs=0.1)
    assert np.linalg.norm(d.position - truth) < 3.0               # the implied RCS picks the right alias
    assert d.rcs_dbsm[0] == pytest.approx(-12.81, abs=3.0)
    assert d.coherence > 0.95


def test_zenith_alias_rules(trp0):
    sim, rx, R = trp0
    Z = _echo(sim, R, 0.0, 62.0, 180.0, -5.0)
    peaks, T, thr = rx.detect(Z)
    d = rx.estimate(Z, T, peaks[:1])[0]
    el = [math.degrees(math.asin((R.T @ u)[2])) for u in d.directions]
    assert len(el) >= 2 and el[0] == pytest.approx(62.0, abs=1.5)   # implied RCS: the true alias first
    main = SN._Receiver(replace(sim.cfg, alias="mainlobe"), sim.panel, R, sim.net.cells[0].position, 3)
    d2 = main.estimate(Z, T, peaks[:1])[0]
    assert math.degrees(math.asin((R.T @ d2.direction)[2])) < 30.0     # main lobe: the low alias


def test_coherence_rejects_spread_returns(trp0):
    sim, rx, R = trp0
    Z = _echo(sim, R, 0.0, 10.0, 250.0, 4.0, second=(22.0, 10.0))     # equal echoes from two directions
    peaks, T, thr = rx.detect(Z)
    assert peaks
    open_rx = SN._Receiver(replace(sim.cfg, coherence_min=None), sim.panel, R, sim.net.cells[0].position, 3)
    d = open_rx.estimate(Z, T, peaks[:1])[0]
    assert d.coherence < 0.8
    assert rx.estimate(Z, T, peaks[:1]) == []


def test_noise_only_false_alarm_rate(trp0):
    sim, rx, R = trp0
    cfg = sim.cfg
    hits = 0
    for k in range(8):
        rd = SN._RDMap(cfg, sim.panel.n_rx, np.random.default_rng(100 + k))
        peaks, T, thr = rx.detect(rd.noise())
        hits += bool(peaks)
    assert hits <= 1                                               # design: 1 % per drop and TRP set


# --------------------------------------------------------------------------- #
# clustering, gate, fusion, association, metrics
# --------------------------------------------------------------------------- #

def _det(trp, pos, snr=30.0, vr=0.0, origin=(0.0, 0.0, 25.0), extra=()):
    origin = np.asarray(origin, float)
    pts = [np.asarray(pos, float)] + [np.asarray(p, float) for p in extra]
    dirs = [(p - origin) / np.linalg.norm(p - origin) for p in pts]
    return SN.Detection(trp, float(np.linalg.norm(pts[0] - origin)), vr, snr, np.array(dirs), np.array(pts),
                        np.zeros(len(pts)), np.full(len(pts), -12.8))


def test_cluster_points_alias_aware():
    a = _det(0, [100, 0, 60], 40)
    b = _det(0, [112, 0, 60], 25)                                  # 12 m: same object
    c = _det(0, [200, 50, 60], 30, extra=[[100, 15, 60]])          # an alias of c is 15 m from a
    d = _det(0, [300, -80, 100], 20)
    objs = SN.cluster_points([b, d, c, a], 20.0)
    assert len(objs) == 2 and objs[0] is a and d in objs


def test_multipath_gate():
    t = _det(0, [200, 0, 80], 50)
    ghost = _det(0, [235, 0, 94], 30)                              # same direction, 37 m behind, 20 dB weaker
    other = _det(0, [235, 60, 94], 30)                             # another direction
    near = _det(0, [235, 0, 94], 45)                               # only 5 dB weaker: kept
    assert SN.multipath_gate([t, ghost, other], 10.0, 100.0, 5.0) == [t, other]
    assert len(SN.multipath_gate([t, near], 10.0, 100.0, 5.0)) == 2


def test_fusion_votes_and_velocity():
    cfg = replace(SN.BASELINE_1, trp_selection="multiple")
    pos = np.array([[0.0, 0.0, 25.0], [500.0, 0.0, 25.0], [0.0, 500.0, 25.0], [-400.0, -300.0, 25.0]])
    target = np.array([100.0, 120.0, 150.0])
    vel = np.array([12.0, -30.0, 0.0])
    dets = []
    for i in range(4):
        u = (target - pos[i]) / np.linalg.norm(target - pos[i])
        vr = float(u @ vel)
        if abs(vr) > cfg.max_radial_speed:                          # Doppler aliasing
            vr -= math.copysign(2 * cfg.max_radial_speed, vr)
        dets.append(_det(i, target + 0.5 * (i - 1.5), 30 + i, vr, origin=pos[i]))
    lone = _det(0, [-200.0, 50.0, 100.0], 35, origin=pos[0])
    objs = SN.fuse(dets + [lone], pos, cfg)
    assert len(objs) == 1 and objs[0].trps == (0, 1, 2, 3)
    assert np.linalg.norm(objs[0].position - target) < 1.0
    assert np.allclose(objs[0].velocity, vel, atol=0.05)
    single = SN.fuse([lone], pos, SN.BASELINE_1)                   # one TRP: every object reported
    assert len(single) == 1 and single[0].velocity is None


def test_aliased_velocity_resolution():
    cfg = SN.BASELINE_1
    U = np.array([[1.0, 0, 0], [0, 1.0, 0], [0.6, 0.8, 0], [0.0, 0.6, 0.8]])
    v = np.array([45.0, 10.0, 0.0])
    vr = U @ v
    vr[0] -= 2 * cfg.max_radial_speed                              # 45 m/s seen as -30 m/s
    assert np.allclose(SN._velocity(U, list(vr), cfg), v, atol=1e-6)


def test_associate():
    class O:
        def __init__(self, p):
            self.position = np.asarray(p, float)

    class T:
        def __init__(self, p):
            self.position = np.asarray(p, float)
    objs = [O([0, 0, 50]), O([3, 0, 50]), O([100, 0, 50])]
    tg = [T([2, 0, 50]), T([60, 0, 50])]
    assert SN.associate(objs, tg, 10.0) == [(1, 0)]                # one to one, nearest first, 10 m gate


def test_metrics_definitions():
    D = SN.DropResult
    z = np.zeros(0)
    drops = [D(10, 9, 2, 1, np.ones(8), np.ones(8), np.ones(8), ["3D"] * 8),
             D(10, 0, 10, 0, z, z, z, []),
             D(10, 12, 0, 2, np.arange(10.0), np.ones(10), np.ones(10), ["3D"] * 10)]
    empty = [D(0, 0, 0, 0, z, z, z, []), D(0, 1, 0, 1, z, z, z, [])]
    r = SN.SensingResult(SN.BASELINE_1, drops, empty)
    assert r.missed_detection == pytest.approx((0.2 + 1.0 + 0.0) / 3)
    assert r.false_alarm_2 == pytest.approx((1 / 9 + 2 / 12) / 2)  # over the drops with detected objects
    assert r.false_alarm_1 == 0.5
    assert r.horizontal_90 == pytest.approx(np.percentile(np.r_[np.ones(8), np.arange(10.0)], 90))
    ok = r.meets_objectives()
    assert ok["missed_detection"] is False and ok["all"] is False


# --------------------------------------------------------------------------- #
# company results and an end-to-end drop
# --------------------------------------------------------------------------- #

def test_reference_data():
    rows = SN.reference_38765()
    assert len(rows) == 127
    assert len(SN.reference_38765("baseline 1")) == 43 and len(SN.reference_38765("baseline 2")) == 29
    counts = {}
    for r in rows:
        if r["case"]:
            counts[r["case"]] = counts.get(r["case"], 0) + 1
    # TR 38.765 Clause 6.3: number of results per case of Tables 6.3-1 and 6.3-2
    assert counts == {"1-1": 8, "1-2": 7, "1-3": 2, "1-4": 20, "1-5": 1, "1-6": 5,
                      "2-1": 6, "2-2": 6, "2-3": 3, "2-4": 5, "2-5": 5, "2-6": 4}
    for r in rows:
        assert SN.case_of(r) == r["case"]
        for k in ("p_md", "p_fa1", "p_fa2"):
            assert r[k] is None or 0.0 <= r[k] <= 1.0
    rng = SN.reference_ranges("1-1")
    assert rng["p_md"]["min"] == pytest.approx(0.0101) and rng["p_md"]["max"] == pytest.approx(0.0432)
    assert rng["h_acc"]["min"] == pytest.approx(0.365) and rng["h_acc"]["max"] == pytest.approx(2.01)
    assert SN.case_of_config(SN.BASELINE_1) == "1-4"
    assert SN.case_of_config(replace(SN.BASELINE_2, trp_selection="all")) == "2-1"


def test_end_to_end_drop():
    cfg = replace(SN.BASELINE_1, targets_per_sector=2, max_range_m=450.0)
    sim = SN.SensingSimulation(cfg, seed=5)
    d = sim.run_drop(0, keep=True)
    assert d.n_targets == 6 and d.n_objects >= 3
    assert d.n_missed <= 2 and np.all(d.h_err <= 10.0) and len(d.vel_kind) == d.n_targets - d.n_missed
    e = sim.run_drop(100000, n_per_sector=0)
    assert e.n_targets == 0
    r = SN.SensingResult(cfg, [d], [e])
    cmp = SN.compare_38765(r)
    assert cmp["case"] == "1-4" and set(cmp["metrics"]) == set(SN.METRICS)
