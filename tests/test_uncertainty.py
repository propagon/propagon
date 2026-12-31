"""Error bars: intervals over random runs, and bands from a stated model error."""
import json
import math

import numpy as np
import pytest

import propagon as pg
from propagon import uncertainty as un


# ---- random runs ---------------------------------------------------------- #

def test_student_t_against_scipy():
    st = pytest.importorskip("scipy.stats")
    for dof in (1, 2, 3, 4.5, 9, 30, 400):
        for level in (0.5, 0.9, 0.95, 0.999):
            assert un.student_t(level, dof) == pytest.approx(st.t.ppf(0.5 + level / 2, dof), rel=1e-8)
    assert un.student_t(0.95, math.inf) == pytest.approx(1.959964, abs=1e-6)


def test_proportion_interval():
    st = pytest.importorskip("scipy.stats")
    for k, n in ((0, 100), (1, 100), (30, 200), (200, 200)):
        ref = st.binomtest(k, n).proportion_ci(method="wilson")
        assert un.proportion_interval(k, n) == pytest.approx((ref.low, ref.high), abs=1e-12)
    lo, hi = un.proportion_interval(np.array([0, 5]), np.array([0, 10]))
    assert (lo[0], hi[0]) == (0.0, 1.0) and lo[1] < 0.5 < hi[1]
    with pytest.raises(ValueError):
        un.proportion_interval(3, 2)


def test_proportion_interval_holds_the_truth_as_often_as_it_says():
    rng = np.random.default_rng(1)
    for p, n in ((0.01, 200), (0.1, 100), (0.5, 50)):
        lo, hi = un.proportion_interval(rng.binomial(n, p, 20000), n)
        assert 0.93 < np.mean((lo <= p) & (p <= hi)) < 0.985


def test_mean_and_paired_difference():
    rng = np.random.default_rng(2)
    shared = rng.normal(0, 5, (4000, 5))
    a, b = shared + rng.normal(1, 0.5, (4000, 5)), shared + rng.normal(0, 0.5, (4000, 5))
    e = [un.mean_interval(v) for v in a]
    assert np.mean([x.low <= 1 <= x.high for x in e]) == pytest.approx(0.95, abs=0.012)
    d = [un.paired_difference(u, v) for u, v in zip(a, b)]
    assert np.mean([x.low <= 1 <= x.high for x in d]) == pytest.approx(0.95, abs=0.012)
    assert np.mean([x.high - x.low for x in d]) < 0.2 * np.mean([x.high - x.low for x in e])
    one = un.mean_interval([3.0])
    assert one.value == 3.0 and not one.known and "one repeat" in one.note
    assert one.as_dict()["low"] is None and "no interval" in str(one)
    same = un.mean_interval([0.0, 0.0, 0.0])                                      # no error seen is not "certainly none"
    assert not same.known and "no spread" in same.note
    json.dumps(e[0].as_dict(), allow_nan=False)


def test_pooled_interval_of_a_mean_is_the_t_interval_and_bounds_cut_it():
    v = [0.1, 0.4, 0.2, 0.9]
    j, m = un.pooled_interval(np.mean, v), un.mean_interval(v)
    assert (j.value, j.low, j.high) == pytest.approx((m.value, m.low, m.high))
    assert un.pooled_interval(np.mean, v, bounds=(0, 1)).low == 0.0


def test_rates_that_a_few_deep_fades_make():
    rng = np.random.default_rng(7)
    for n in (5, 60):
        for g in (1.0, 100.0):                                                    # mean SNR; QPSK in Rayleigh fading
            h = rng.exponential(g / 2, (n, 1500))
            p = 0.5 * np.vectorize(math.erfc)(np.sqrt(h))
            lo, hi = un.rare_rate_interval(p, 0.5)
            truth = 0.5 * (1 - math.sqrt(g / (2 + g)))
            assert np.mean((lo <= truth) & (truth <= hi)) > 0.94
    lo, hi = un.rare_rate_interval(np.zeros((100, 1)))
    assert lo[0] == 0 and hi[0] == pytest.approx(0.0377, abs=0.001)               # close to 3.7 %, that of 0 out of 100


# ---- model error ---------------------------------------------------------- #

def test_error_from_a_comparison():
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, 1500, (3000, 2))
    f = un._Fields(xy, 60.0, rng)
    los = rng.random(3000) < 0.4
    real = rng.uniform(-110, -60, 3000)
    fields = np.array([f.draw() for _ in range(2)])
    pred = real + np.where(los, 2 + 3 * fields[0], -4 + 8 * fields[1])
    e = pg.ModelError.from_comparison(pred, real, los=los, positions=xy, source="test")
    assert e.mean_db == pytest.approx((2, -4), abs=1.2) and e.sd_db == pytest.approx((3, 8), rel=0.15)
    assert all(30 < d < 120 for d in e.corr_distance_m)
    assert e.by_los and "one place" in e.note and e.n == 3000
    pred[:7] = -np.inf
    assert "7 of 3000" in pg.ModelError.from_comparison(pred, real).note
    with pytest.raises(ValueError, match="too few"):
        pg.ModelError.from_comparison(pred[:10], real[:10])


def test_error_of_a_new_place_is_wider():
    """Bands made from a few places hold the levels of a place that was not among them."""
    rng = np.random.default_rng(4)
    inside = {"places": [], "pooled": []}
    for _ in range(400):
        offset = rng.normal(0, 5, 5)                                              # four places to learn from, one new
        e = offset[:, None] + rng.normal(0, 4, (5, 100))
        place = np.repeat(np.arange(4), 100)
        for name, kw in (("places", dict(place=place)), ("pooled", {})):
            lo, hi = pg.ModelError.from_comparison(e[:4].ravel(), np.zeros(400), **kw).band()
            inside[name].append(np.mean((-e[4] >= lo) & (-e[4] <= hi)))
    assert 0.94 < np.mean(inside["places"]) < 0.99
    assert np.mean(inside["pooled"]) < 0.93


def test_the_field_is_correlated_as_asked():
    rng = np.random.default_rng(5)
    x = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [0.0, 60.0, 0.0], [0.0, 0.0, 30.0], [120.0, 90.0, 0.0]])
    f = un._Fields(x, 30.0, rng)
    v = np.array([f.draw() for _ in range(3000)])
    c = np.corrcoef(v.T)[0]
    assert v.std(0) == pytest.approx(np.ones(5), abs=0.05)
    assert c[1:] == pytest.approx([math.exp(-1), math.exp(-2), math.exp(-1), math.exp(-5)], abs=0.07)


# ---- maps ------------------------------------------------------------------ #

X = np.linspace(-300, 300, 21)


def _map(**kw):
    return pg.coverage_map([pg.Site([0, 0, 25]), pg.Site([400, 100, 25])], X, X, method="3gpp", scenario="UMa", **kw)


def test_no_error_gives_the_map_itself():
    cm = _map(scene=pg.Scene())
    b = cm.error_bars(pg.ModelError(0.0, 3.0), draws=5)
    np.testing.assert_allclose(b.low_dbm, cm.best_rx_dbm - 3, atol=1e-4)
    np.testing.assert_allclose(b.high_dbm, cm.best_rx_dbm - 3, atol=1e-4)
    c = b.coverage(rx_dbm=-60)
    assert c.low == c.high == pytest.approx(cm.coverage(rx_dbm=-57)) and c.kind == "model"


def test_band_and_share_of_one_site():
    cm = pg.coverage_map(pg.Site([0, 0, 25]), X, X, method="3gpp", scene=pg.Scene())
    b = cm.error_bars(draws=400)
    assert b.error.sd_db[0] == 4.0 and "UMa" in b.error.source                    # TR 38.901 Table 7.4.1-1, LOS
    assert np.mean(b.high_dbm - b.low_dbm) == pytest.approx(2 * 1.96 * 4, rel=0.08)
    alike = cm.error_bars(pg.ModelError(4.0, corr_distance_m=1e6), draws=400).coverage(rx_dbm=-56)
    apart = cm.error_bars(pg.ModelError(4.0, corr_distance_m=20), draws=400).coverage(rx_dbm=-56)
    assert alike.high - alike.low > 4 * (apart.high - apart.low)
    assert 0 <= b.probability(rx_dbm=-56).min() and b.probability(rx_dbm=-56).max() <= 1


def test_random_line_of_sight_is_drawn_again():
    cm = _map(seed=3)
    assert cm.info["los_from"] == "random"
    p, pl, alt = __import__("propagon.coverage", fromlist=["_loss_3gpp"])._loss_3gpp(
        cm.scenario, cm.sites[0].position, np.c_[X, 0 * X + X[4], 0 * X + 1.5], 1.5, cm.fc, 25.0, cm.los[0][4])
    np.testing.assert_allclose(-pl, cm.gain_db[0][4])
    fixed = cm.error_bars(pg.ModelError(1.0), draws=100)
    assert np.mean(fixed.high_dbm - fixed.low_dbm) > 10                           # far more than 4 dB: the state flips
    sub = cm.subset([1]).error_bars(draws=100)
    assert sub.low_dbm.shape == cm.indoor.shape


def test_ray_traced_maps_ask_for_an_error():
    sc = pg.Scene()
    cm = pg.coverage_map(pg.Site([0, 0, 30]), X[:5], X[:4], scene=sc)
    with pytest.raises(ValueError, match="no error of its own"):
        cm.error_bars()
    b = cm.error_bars(pg.ModelError((3.0, 8.0)), draws=50)
    assert b.low_dbm.shape == (4, 5) and (b.low_dbm < b.high_dbm).all()
    rm = pg.radio_map(pg.Site([0, 0, 30]), pg.radiomap.ground(X[:5], X[:4], scene=sc), scene=sc)
    r = rm.error_bars(pg.ModelError(6.0), draws=50)
    assert r.low_dbm.shape == (rm.surface.n,) and r.coverage(rx_dbm=-300).value == pytest.approx(1.0)
    with pytest.raises(ValueError, match="line of sight"):
        rm.error_bars(pg.ModelError((3.0, 8.0)))
    paths = pg.RayTracer(sc).trace([0, 0, 30], [[50, 0, 1.5], [90, 0, 1.5]], 3.5e9)
    lo, hi = paths.gain_interval(pg.ModelError((3.0, 8.0), 1.0))
    np.testing.assert_allclose([lo - paths.gain_db(), hi - paths.gain_db()], [[-1 - 5.88] * 2, [-1 + 5.88] * 2], atol=0.01)


def test_points_without_signal_stay_dark():
    rx = np.array([[-70.0, -np.inf, -80.0, -np.inf]])
    b = un.map_error_bars(rx, np.c_[np.arange(4.0) * 100, np.zeros(4)], -100.0, pg.ModelError(8.0), [[0, 0, 10]], draws=50)
    assert b.no_signal == 0.5 and np.isneginf(b.high_dbm[[1, 3]]).all()
    assert b.coverage(rx_dbm=-200).value == 0.5 and b.summary()["median_rx_dbm"].known


def test_measured_errors_name_their_source():
    e = un.measured_errors()
    assert e and all(v.source and v.n and v.note for v in e.values())
    d = json.loads((un.Path(pg.__file__).parents[1] / "docs/fullwave-landcover-benchmark.json").read_text())
    ref = d["denmark"]["with trees and houses"]                                   # stored as a loss: opposite sign
    assert e["farm-land-denmark-970MHz"].mean_db == -ref["mean_db"] and e["farm-land-denmark-970MHz"].sd_db == ref["spread_db"]
    d = json.loads((un.Path(pg.__file__).parents[1] / "docs/city-measurements.json").read_text())["station deck"]
    for name, scene in (("library-map", "city library"), ("laser-survey", "London of 2015")):
        for more, r in (("", d[scene]), ("-town-tracer", d[scene]["with trees, several bounces and waves over the roofs"])):
            m, ref = e[f"city-london-449-5850MHz-{name}{more}"], r["error_bars_in_view_and_not"]
            assert m.by_los and m.n == ref["n"]
            assert all(list(getattr(m, k)) == ref[k] for k in ("mean_db", "sd_db", "corr_distance_m"))


# ---- link and system results ------------------------------------------------ #

def test_link_results():
    from propagon.link import Carrier, run_coded, run_uncoded
    c = Carrier(n_rb=6, scs_khz=15)
    r = run_coded(c, 4, snr_db=(-8, 20), n_blocks=20, rng=1)
    lo, hi = r.bler_interval()
    assert r.bler.tolist() == [1.0, 0.0] and hi[1] == pytest.approx(0.161, abs=0.001) and lo[0] == pytest.approx(0.839, abs=0.001)
    t = r.throughput_interval()
    assert (t[0] <= r.throughput_mbps + 1e-9).all() and (r.throughput_mbps <= t[1] + 1e-9).all()
    assert r.as_dict()["bler_high"][1] == hi[1]
    u = run_uncoded(c, "qpsk", (0, 40), rng=1)
    assert u.ber_interval()[0][0] < u.ber[0] < u.ber_interval()[1][0]
    tdl = lambda rng: pg.Channel(coeff=(rng.standard_normal((1, 1, 1, 1)) + 1j * rng.standard_normal((1, 1, 1, 1))),  # noqa: E731
                                 delays=np.zeros((1, 1)), fc=3.5e9, times=np.zeros(1), rx_positions=np.zeros((1, 3)),
                                 tx_position=np.zeros(3), state="NLOS", los=False, loss_db=np.zeros(1), lsp={})
    f = run_uncoded(c, "qpsk", (0,), channel_factory=tdl, n_drops=6, normalize=False, rng=1)
    lo, hi = f.ber_interval()
    assert f.drop_ber.mean(0) == pytest.approx(f.ber)
    pooled = un.proportion_interval(f.ber * f.bits, f.bits)
    assert hi[0] - lo[0] > 5 * (pooled[1][0] - pooled[0][0])                      # bits of one fade are not independent


def test_kpi_intervals():
    from propagon.system import Network, kpis, run_drops
    net = Network.hexagonal(n_rings=0)
    res = run_drops(net, n_drops=3, per_cell=3, n_slots=40)
    k = kpis(res)
    ci = k.intervals()
    s = k.summary()
    assert ci["se_avg"].value == pytest.approx(s["se_avg"], abs=1e-4) and ci["se_avg"].n == 3
    assert ci["user_throughput_mbps.p5"].value == pytest.approx(s["user_throughput_mbps"]["p5"], abs=1e-3)
    m = un.mean_interval([kpis(r).se_avg for r in res])                           # a mean over drops: the t interval
    assert (ci["se_avg"].low, ci["se_avg"].high) == pytest.approx((max(m.low, 0), m.high))
    assert "(95 %: " in k.table() and "(95 %: " not in kpis(res[0]).table()
    one = kpis(res[0]).intervals()["se_avg"]
    assert not one.known and "one repeat" in one.note


def test_setup_files(tmp_path):
    cfg = {"simulation": {"model": "coverage", "scenario": "UMa", "fc": 3.5e9}, "transmitters": [{"position": [0, 0, 25]}],
           "receivers": {"grid": {"x": [-100, 100, 5], "y": [-100, 100, 4], "z": 1.5}},
           "coverage": {"error_bars": True}, "output": {"dir": "o", "formats": ["json", "csv"]}}
    out = pg.run_config(json.loads(json.dumps(cfg)), base_dir=tmp_path)
    s = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert s["error_bars"]["coverage_rx"]["kind"] == "model" and "UMa" in s["error_bars"]["error_source"]
    assert (tmp_path / "o" / "coverage.csv").read_text().splitlines()[0].endswith("high_sinr_db")
    assert out["error_bars"].draws == 400
    cfg["scene"] = {"city_grid": {"n_x": 1, "n_y": 1}}
    with pytest.raises(ValueError, match="error_sd_db"):
        pg.run_config(json.loads(json.dumps(cfg)), base_dir=tmp_path, write=False)
