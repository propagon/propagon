"""Learned calibration: samplers against exact answers, gradients against finite
differences, and recovery of known materials, path loss and tables."""
import math
import warnings

import numpy as np
import pytest

import propagon as pg
from propagon import ai
from propagon.ai import bayes, calibration as cal
from propagon.measurement import _scaled
from propagon.scenarios.generic import bundled_table

FC = 3.5e9
QUICK = dict(chains=4, draws=300, warmup=300)


# ---------------------------------------------------------------- inference
def test_log_ndtr():
    z = np.array([-30.0, -5.0, -1.0, 0.0, 2.0])
    exact = [-454.32124395634327, -15.064998393988727, -1.8410216450092634, -0.6931471805599453, -0.023012909328963476]
    f, d = bayes.log_ndtr(z)
    assert np.allclose(f, exact, rtol=2e-7)
    h = 1e-2
    assert np.allclose(d, (bayes.log_ndtr(z + h)[0] - bayes.log_ndtr(z - h)[0]) / (2 * h), rtol=1e-3)


def test_priors_round_trip_and_quantiles():
    p = bayes.Problem({"a": bayes.Normal(3, 2), "b": bayes.LogNormal(5, 1.5, shift=1), "c": bayes.Uniform(-1, 4)}, None)
    u = np.random.default_rng(0).normal(size=(50, 3))
    assert np.allclose(p.unbounded(p.values(u)), u)
    assert np.allclose(p.values(np.zeros(3)), [3, 5, 1.5])
    assert np.allclose(p.values(np.ones(3))[:2], [5, 1 + 4 * 1.5])
    with pytest.raises(ValueError):
        bayes.LogNormal(0.5, 2, shift=1)


@pytest.mark.parametrize("method", ["hmc", "gradient"])
def test_gaussian_posterior_is_exact(method):
    # y ~ N(X b, 1), b ~ N(0, 1): the posterior is Gaussian with a known mean and covariance
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 3)) @ np.array([[1, 0.9, 0], [0, 0.4, 0], [0, 0, 1.0]])
    y = X @ [1.0, -0.5, 0.3] + rng.normal(size=20)
    C = np.linalg.inv(X.T @ X + np.eye(3))
    m = C @ X.T @ y
    pr = bayes.Problem({k: bayes.Normal(0, 1) for k in "abc"},
                       lambda t: (-0.5 * np.sum((y - X @ t) ** 2), X.T @ (y - X @ t)))
    p = bayes.fit(pr, method, seed=2)
    assert p.converged
    assert np.allclose(list(p.map.values()), m, atol=1e-5)
    assert np.allclose(p.draws.mean(0), m, atol=0.1 * np.sqrt(np.diag(C)).max())
    assert np.allclose(p.draws.std(0), np.sqrt(np.diag(C)), rtol=0.08)
    assert abs(p.correlation("a", "b") - C[0, 1] / math.sqrt(C[0, 0] * C[1, 1])) < 0.05


def test_skewed_posterior_against_a_grid():
    # standard deviation of 6 values with a log-normal prior: the interval from HMC against direct integration
    r = np.array([1.2, -0.4, 2.0, -1.5, 0.3, 0.8])
    pr = bayes.Problem({"s": bayes.LogNormal(2, 2)},
                       lambda t: (-0.5 * r @ r / t[0] ** 2 - 6 * math.log(t[0]),
                                  np.array([r @ r / t[0] ** 3 - 6 / t[0]])))
    p = bayes.fit(pr, draws=2000)
    u = np.linspace(-6, 6, 20001)
    w = np.exp([pr.logpost(np.array([v]))[0] for v in u])
    s = pr.values(u[:, None])[:, 0]
    q = np.interp([0.05, 0.5, 0.95], np.cumsum(w) / w.sum(), s)
    assert np.allclose([p.interval("s")[0], p.median("s"), p.interval("s")[1]], q, rtol=0.04)


def test_unconverged_chains_warn():
    two = lambda t: (np.logaddexp(-0.5 * ((t[0] - 4) / 0.05) ** 2, -0.5 * ((t[0] + 4) / 0.05) ** 2),       # noqa: E731
                     np.array([-(t[0] - 4 * np.sign(t[0])) / 0.05 ** 2]))
    p = bayes.Problem({"x": bayes.Normal(0, 5)}, two)
    a = bayes.fit(p, start=[4.0], **QUICK)
    b = bayes.fit(p, start=[-4.0], **QUICK)
    mixed = np.concatenate([a.samples[:2], b.samples[:2]])
    assert bayes._split_rhat(mixed[..., 0]) > 2 > 1.05 > a.rhat["x"]
    with pytest.warns(UserWarning, match="not converged"):
        bayes.fit(p, start=[4.0], chains=2, draws=20, warmup=20)


def test_posterior_table_and_save(tmp_path):
    p = bayes.fit(bayes.Problem({"x": bayes.Normal(1, 2)}, lambda t: (0.0, np.zeros(1))), draws=1000)
    assert p.learned("x") < 0.1                                  # no data: the prior comes back
    assert abs(p["x"].std() - 2) < 0.15
    lo, hi = p.interval("x", 0.5)
    assert abs((hi - lo) - 2 * 2 * 0.6745) < 0.25
    assert "R-hat" in p.summary() and p.table()[0]["name"] == "x"
    p.save(tmp_path / "p.json", 50)
    assert (tmp_path / "p.json").stat().st_size > 100


# ---------------------------------------------------------------- materials
@pytest.fixture(scope="module")
def street():
    scene = pg.city_grid(3, 3, seed=2)
    rt = pg.RayTracer(scene, max_depth=2)
    rng = np.random.default_rng(3)
    rx = np.c_[rng.uniform(-100, 100, 15), rng.choice([-40.0, 40.0], 15) + rng.uniform(-6, 6, 15), np.full(15, 1.5)]
    return scene, rt, np.array([0.0, 40.0, 25.0]), rx


def _all(p, i):
    s = np.flatnonzero(p.valid[i])
    return [s] if len(s) else []


@pytest.mark.parametrize("pol", ["V", "H"])
def test_material_model_equals_the_ray_tracer(street, pol):
    scene, _, tx, rx = street
    rt = pg.RayTracer(scene, max_depth=3, diffraction=False, roughness=0.002)
    names = ["concrete", scene.ground_material.name]
    mod = cal._MaterialModel(rt, names, ["eps_r", "sigma"], "half-space", pol)
    P = mod.add(tx, rx, FC, _all)
    x = np.array([[7.0, 9.0], [0.3, 0.05]])
    old = scene.materials[0], scene.ground_material
    try:
        new = [_scaled(m, x[0, k] / m.relative_permittivity(FC), x[1, k] / m.conductivity(FC))
               for k, m in enumerate(old)]
        scene.materials[0], scene.ground_material = new
        want = rt.trace(tx, rx, FC)
    finally:
        scene.materials[0], scene.ground_material = old
    ok = P.valid.any(1)
    assert ok.sum() > 3 and np.allclose(mod(x)[0], want.gain_db(pol)[ok], atol=1e-9)
    mu, pull = mod(x)
    w = np.random.default_rng(0).normal(size=len(mu))
    g = pull(w)
    for i in np.ndindex(2, 2):
        e = np.zeros((2, 2))
        e[i] = 1e-5 * x[i]
        assert np.isclose(g[i], w @ (mod(x + e)[0] - mod(x - e)[0]) / (2 * e[i]), rtol=1e-5)


def _measured(scene, rt, tx, rx, scale, noise, rng):
    m0 = scene.materials[0]
    scene.materials[0] = _scaled(m0, scale, 1.0)
    try:
        P = rt.trace(tx, rx, FC)
    finally:
        scene.materials[0] = m0
    return [pg.measurement_from_paths(P, i, noise_db=noise, rng=rng) for i in np.flatnonzero(P.valid.any(1))]


def test_infer_materials_recovers_and_predicts(street):
    scene, rt, tx, rx = street
    meas = _measured(scene, rt, tx, rx, 1.4, 1.0, np.random.default_rng(5))
    names = ["concrete", scene.ground_material.name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                         # short chains
        p = ai.infer_materials(rt, meas, names, observable="paths", **QUICK)
    assert bayes.check_gradient(p.problem) < 1e-6
    true = 1.4 * scene.materials[0].relative_permittivity(FC)
    lo, hi = p.interval("concrete.eps_r", 0.98)
    assert lo < true < hi and hi - lo < 4
    assert 0.8 < p.median("noise_db") < 1.3
    assert p.learned("concrete.eps_r") > 0.6 > 0.3 > p.learned("concrete.sigma")
    b = p.predict(rt, tx, np.vstack([rx[:4], [0.0, 0.0, 1.5]]), noise=False)
    seen = np.isfinite(b["mean"])
    assert np.all(b["low"][seen] <= b["high"][seen])
    wide = p.predict(rt, tx, rx[:4])
    assert np.nansum(wide["sd"]) > np.nansum(b["sd"][:4])
    old = scene.materials[0], scene.ground_material
    try:
        p.apply(rt)
        assert np.isclose(scene.materials[0].relative_permittivity(FC), p.median("concrete.eps_r"))
        assert not np.isclose(p.material("concrete", draw=3).relative_permittivity(FC), p.median("concrete.eps_r"))
    finally:
        scene.materials[0], scene.ground_material = old


def test_infer_materials_options(street):
    scene, rt, tx, rx = street
    rng = np.random.default_rng(6)
    meas = _measured(scene, rt, tx, rx, 1.0, 0.0, rng)
    for m in meas:
        m.path_gain_db += 5.0
    p = ai.infer_materials(rt, meas, offset=bayes.Normal(0, 10), robust=True, method="gradient")
    assert set(p.materials) == {"concrete", scene.ground_material.name}
    assert abs(p.median("offset_db") - 5) < 3
    assert bayes.check_gradient(p.problem) < 1e-6
    # a second carrier follows the library's frequency law
    P2 = rt.trace(tx, rx, 7e9)
    two = meas + [pg.measurement_from_paths(P2, i) for i in np.flatnonzero(P2.valid.any(1))]
    q = ai.infer_materials(rt, two[len(meas):] + meas, ["concrete"], observable="paths", method="gradient")
    assert q.fc == 7e9 and bayes.check_gradient(q.problem) < 1e-6
    lib = scene.materials[0]
    assert abs(q.map["concrete.eps_r"] / lib.relative_permittivity(7e9) - 1) < 0.02
    for bad in (dict(materials=["marble"]), dict(observable="phase"),
                dict(engine="half-space", quantities=("eps_r", "thickness"))):
        with pytest.raises(ValueError):
            ai.infer_materials(rt, meas, method="gradient", **bad)


def test_full_engine_matches_and_fits_scattering(street):
    pytest.importorskip("torch")
    scene, rt, tx, rx = street
    names = ["concrete", scene.ground_material.name]
    x = np.array([[7.0, 9.0], [0.3, 0.05]])
    rt1 = pg.RayTracer(scene, max_depth=2, diffraction=False)
    a, b = (cal._MaterialModel(rt1, names, ["eps_r", "sigma"], e, "V") for e in ("half-space", "full"))
    a.add(tx, rx, FC, _all), b.add(tx, rx, FC, _all)
    (ma, pa), (mb, pb) = a(x), b(x)
    w = np.ones(len(ma))
    assert np.allclose(ma, mb, atol=1e-8) and np.allclose(pa(w), pb(w), rtol=1e-6)
    # diffuse scattering: the coefficient the measurements were made with comes back
    rts = pg.RayTracer(scene, max_depth=1, scattering=True, scattering_coefficient=0.6, max_tiles=80)
    P = rts.trace(tx, rx, FC)
    meas = [pg.measurement_from_paths(P, i, floor_db=80) for i in np.flatnonzero(P.valid.any(1))]
    rts.scattering_coefficient = 0.3
    q = ai.infer_materials(rts, meas, ["concrete"], quantities=("eps_r", "scattering_coefficient"), method="gradient",
                           priors={"noise_db": bayes.LogNormal(0.3, 2)})
    assert q.engine == "full" and abs(q.map["concrete.scattering_coefficient"] - 0.6) < 0.1
    q.apply(rts)
    assert abs(rts.scattering_coefficient["concrete"] - 0.6) < 0.1


def test_real_glass_wall():
    y, i, f, rx = ai.glass_wall_measurements()
    assert len(y) == 22 and set(f) == {234e9, 318e9} and i.max() < 45
    p = ai.infer_reflections(i, y, f, "itu-glass", group=rx, draws=500)
    assert bayes.check_gradient(p.problem) < 1e-6
    lo, hi = p.interval("itu-glass.eps_r")
    assert lo < pg.get_material("itu-glass").relative_permittivity(234e9) < hi      # ITU-R P.2040 agrees
    assert hi - lo < 4
    b = p.loss("itu-glass", [0.0, 40.0])
    assert np.all(b["low"] < b["mean"]) and np.all(b["mean"] < b["high"]) and b["mean"][1] < b["mean"][0]
    r = ai.infer_reflections(i, y, f, "itu-glass", pol="TM", roughness=True, method="gradient")
    assert bayes.check_gradient(r.problem) < 1e-6
    # normal incidence: |r| = (sqrt(eps) - 1) / (sqrt(eps) + 1)
    assert np.isclose(ai.reflection_loss_db(0.0, 9.0, 0.0, 1e9), -20 * math.log10(0.5))


# ---------------------------------------------------------------- path loss
def _campaign(rng, n=60, sites=5):
    s = np.repeat(np.arange(sites), n)
    ex = 3.2 + 0.3 * rng.normal(size=sites)
    d = 10 ** rng.uniform(1.4, 3.0, len(s))
    return s, d, 112 + 10 * ex[s] * np.log10(d / 160) + 6 * rng.normal(size=len(s)), ex


def test_pathloss_sites_and_censoring():
    rng = np.random.default_rng(7)
    s, d, y, ex = _campaign(rng)
    s = np.r_[s, [9, 9, 9]]                                       # a site with three values
    d, y = np.r_[d, [50.0, 60.0, 70.0]], np.r_[y, [97.0, 99.0, 103.0]]
    lim = np.quantile(y, 0.6)
    c = y > lim
    p = ai.infer_pathloss(d, np.minimum(y, lim), site=s, censored=c, **QUICK)
    cut = ai.infer_pathloss(d[~c], y[~c], site=s[~c], method="gradient")
    assert p.n_censored == c.sum() and bayes.check_gradient(p.problem) < 1e-5
    assert abs(p.median("exponent") - ex.mean()) < 0.45 < ex.mean() - cut.median("exponent")
    inside = [p.site(str(k), 0.95)["exponent"][1] < ex[k] < p.site(str(k), 0.95)["exponent"][2] for k in range(5)]
    assert sum(inside) >= 4
    width = lambda k: np.diff(p.site(k)["exponent"][1:])[0]       # noqa: E731
    assert width("0") < width("9")
    a, b = p.predict([100.0, 300.0], site="0"), p.predict([100.0, 300.0])
    assert np.all(b["sd"] > a["sd"]) and np.all(np.diff(a["mean"]) > 0)
    with pytest.raises(ValueError):
        p.predict(100.0, site="nowhere")
    with pytest.raises(ValueError):
        p.learned("exponent[0]")


def test_pathloss_likelihood_is_the_multivariate_normal():
    rng = np.random.default_rng(8)
    n = 40
    x = np.sort(rng.uniform(30, 400, n))
    y = 100 + 30 * np.log10(x / 100) + 5 * rng.normal(size=n)
    w = rng.uniform(0, 10, n)
    p = ai.infer_pathloss(x, y, terms={"w": w}, xy=np.c_[x, 0 * x], d0=100, method="gradient")
    t = dict(intercept=101.0, exponent=2.8, sigma=6.0, w=0.3, decorrelation=25.0, nugget=0.2)
    C = 36 * (0.8 * np.exp(-np.abs(x[:, None] - x) / 25) + 0.2 * np.eye(n))
    r = y - (101 + 28 * np.log10(x / 100) + 0.3 * w)
    want = -0.5 * r @ np.linalg.solve(C, r) - 0.5 * np.linalg.slogdet(2 * np.pi * C)[1]
    assert np.isclose(p.problem.loglike(np.array([t[k] for k in p.names]))[0], want, rtol=1e-6)
    assert bayes.check_gradient(p.problem) < 1e-5
    b = p.predict([200.0], terms={"w": [3.0]})
    assert 100 < b["mean"][0] < 118


def test_correlated_shadowing_widens_the_interval():
    rng = np.random.default_rng(9)
    n = 200
    x = np.linspace(40, 440, n)
    C = np.exp(-np.abs(x[:, None] - x) / 40) + 1e-9 * np.eye(n)
    y = 100 + 30 * np.log10(x / 130) + 6 * np.linalg.cholesky(C) @ rng.normal(size=n)
    iid = ai.infer_pathloss(x, y, method="gradient")
    cor = ai.infer_pathloss(x, y, xy=np.c_[x, 0 * x], method="gradient")
    assert cor["exponent"].std() > 2 * iid["exponent"].std()
    assert 10 < cor.median("decorrelation") < 160


def test_pathloss_table_runs_in_a_simulation():
    rng = np.random.default_rng(10)
    d = 10 ** rng.uniform(1.5, 2.9, 150)
    y = 120 + 33 * np.log10(d / 150) + 5 * rng.normal(size=150)
    p = ai.infer_pathloss(d, y, method="gradient")
    t = p.parameters(bundled_table("3GPP_38.901_UMa_NLOS"), FC)
    from propagon.pathloss import evaluate
    law = evaluate(t.pathloss, 200.0, 200.0, 25.0, 1.5, FC / 1e9)[0]
    assert np.isclose(law, p.predict(200.0, shadowing=False)["mean"][0], atol=0.3)
    sc = pg.GenericScenario({"LOS": bundled_table("3GPP_38.901_UMa_LOS"), "NLOS": t}, los_probability="UMa", name="x")
    assert np.isfinite(pg.Simulation(sc, fc=FC, seed=1).run(
        pg.Transmitter([0, 0, 25]), pg.Receiver(position=[300, 0, 1.5])).coeff).all()


# ---------------------------------------------------------------- tables
def test_infer_table_moves_with_the_data():
    base = bundled_table("3GPP_38.901_UMa_NLOS")
    rng = np.random.default_rng(11)
    d = rng.uniform(50, 800, 300)
    mu, sd = base.lsp_moments("DS", 3.5, d2d=d, h_bs=25.0)
    ds = mu - 0.4 + 0.7 * sd * rng.normal(size=300)
    ds[3] = np.nan
    many = ai.infer_table(base, {"DS": ds}, FC, distance=d, **QUICK)
    few = ai.infer_table(base, {"DS": ds[:2]}, FC, distance=d[:2], **QUICK)
    assert bayes.check_gradient(many.problem) < 1e-6
    assert abs(many.median("DS.shift") + 0.4) < 0.05 and abs(many.median("DS.spread") - 0.7) < 0.08
    assert few["DS.shift"].std() > 3 * many["DS.shift"].std()
    t = many.parameters()
    m, s = t.lsp_moments("DS", 3.5, d2d=100.0)
    m0, s0 = base.lsp_moments("DS", 3.5, d2d=100.0)
    assert np.isclose(m - m0, many.median("DS.shift")) and np.isclose(s / s0, many.median("DS.spread"))
    assert t["AS_A_mu"] == base["AS_A_mu"] and base["DS_mu"] == bundled_table("3GPP_38.901_UMa_NLOS")["DS_mu"]
    with pytest.raises(ValueError):
        ai.infer_table(base, {"KF": [3.0, 4.0]}, FC)             # NLOS has no K-factor




def test_paths_the_engine_cannot_recompute_are_left_out():
    """Diffracted power depends on the wall too; keeping its library value would inflate the noise."""
    from propagon.measurement import _scaled
    scene = pg.city_grid(3, 3, seed=2)
    rt = pg.RayTracer(scene, max_depth=2)
    rng = np.random.default_rng(0)
    rx = np.c_[rng.uniform(-100, 100, 15), rng.choice([-40.0, 40.0], 15) + rng.uniform(-6, 6, 15), np.full(15, 1.5)]
    lib = scene.materials[0]
    scene.materials[0] = _scaled(lib, 2.0, 1.0)
    P = rt.trace([0.0, 40.0, 25.0], rx, 3.5e9)
    meas = [pg.measurement_from_paths(P, i, noise_db=0.5, rng=rng) for i in np.flatnonzero(P.valid.any(1))]
    scene.materials[0] = lib
    p = ai.infer_materials(rt, meas, ["concrete"], observable="paths", method="gradient")
    assert p.n_left_out > 0 and p.n_used + p.n_left_out + p.n_unmatched == sum(len(m.delays) for m in meas)
    lo, hi = p.interval("noise_db", 0.99)
    assert lo < 0.5 < hi
