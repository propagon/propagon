"""Checks of the learned calibration against known answers.

1. ``coverage``: simulation-based calibration (Talts et al., arXiv:1804.06788).
   Parameters are drawn from the prior, measurements are simulated with them,
   and the posterior is computed. If the inference is right, the true value lies
   in the 50 % interval in 50 % of the runs and in the 90 % interval in 90 %.
2. ``emcee``: the Hamiltonian sampler against an independent sampler (emcee,
   ``pip install emcee``) on one material posterior.
3. ``glass``: a real glass wall at 234 and 318 GHz (Zenodo 10.5281/zenodo.22924163)
   against the ITU-R P.2040 glass.
4. ``campus``: received power of 25 fixed receivers on a real campus (POWDER,
   Zenodo 10.5281/zenodo.10962857) predicted from a few measurements per
   receiver, on the dataset's own test split, against least squares; and
   receivers predicted without any measurement of their own.

    python tools/check_calibration.py coverage [runs]     # about 15 minutes for 100 runs on 4 cores
    python tools/check_calibration.py emcee
    python tools/check_calibration.py glass
    python tools/check_calibration.py campus DIR          # DIR as for propagon.system.twin.fetch_powder; 2 minutes
"""
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                                       # noqa: E402

import propagon as pg                                                    # noqa: E402
from propagon.ai import bayes, calibration as cal                        # noqa: E402
from propagon.measurement import _scaled                                 # noqa: E402
from propagon.scenarios.generic import bundled_table                     # noqa: E402

FC = 3.5e9
SAMPLER = dict(chains=4, draws=250, warmup=300)


def prior_draw(problem, rng):
    u = rng.standard_normal(len(problem.names))
    un = problem._kind == 2
    q = rng.uniform(size=len(u))
    u[un] = np.log(q / (1 - q))[un]
    return dict(zip(problem.names, problem.values(u)))


def city(rng):
    scene = pg.city_grid(3, 3, seed=2)
    rt = pg.RayTracer(scene, max_depth=2)
    n = 40
    rx = np.c_[rng.uniform(-100, 100, n), rng.choice([-40.0, 40.0], n) + rng.uniform(-6, 6, n), np.full(n, 1.5)]
    return scene, rt, np.array([0.0, 40.0, 25.0]), rx


def materials(rng, observable, method="hmc"):
    scene, rt, tx, rx = city(rng)
    names = ["concrete", scene.ground_material.name]
    lib = {names[0]: scene.materials[0], names[1]: scene.ground_material}
    pri = cal._material_priors(lib, names, ("eps_r", "sigma"), FC, None)
    pri["noise_db"] = bayes.LogNormal(3.0, 2.0)
    t = prior_draw(bayes.Problem(pri, None), rng)

    def put(true):
        mats = [_scaled(lib[n], t[f"{n}.eps_r"] / lib[n].relative_permittivity(FC),
                        t[f"{n}.sigma"] / lib[n].conductivity(FC)) if true else lib[n] for n in names]
        scene.materials[0], scene.ground_material = mats
    put(True)
    P = rt.trace(tx, rx, FC)
    put(False)
    meas = []
    for i in np.flatnonzero(P.valid.any(1)):
        # components within 30 dB of the strongest, the dynamic range of a sounder
        m = pg.measurement_from_paths(P, i, noise_db=t["noise_db"], rng=rng)
        m.path_gain_db = float(P.gain_db()[i] + t["noise_db"] * rng.standard_normal())
        meas.append(m)
    return t, cal.infer_materials(rt, meas, names, observable=observable, method=method,
                                  seed=int(rng.integers(1 << 30)),
                                  **dict(SAMPLER, **(dict(draws=600, warmup=500) if observable == "paths" else {})))


def pathloss(rng, correlated):
    S, n = (6, 25) if not correlated else (1, 150)
    pri = dict(intercept=bayes.Normal(110, 8), exponent=bayes.Normal(3, 0.6), sigma=bayes.LogNormal(6, 1.4),
               w=bayes.Normal(0, 0.5))
    if correlated:
        pri.update(decorrelation=bayes.LogNormal(30, 1.7), nugget=bayes.Uniform(0, 1))
    else:
        pri.update(intercept_spread=bayes.LogNormal(5, 1.5), exponent_spread=bayes.LogNormal(0.4, 1.5))
    t = prior_draw(bayes.Problem(pri, None), rng)
    site = np.repeat(np.arange(S), n)
    kw = {}
    if correlated:
        xy = np.c_[np.linspace(20, 600, n), np.zeros(n)]
        d = np.hypot(xy[:, 0], 25.0)
        D = np.abs(xy[:, None, 0] - xy[None, :, 0])
        C = (1 - t["nugget"]) * np.exp(-D / t["decorrelation"]) + t["nugget"] * np.eye(n)
        z = np.linalg.cholesky(C + 1e-9 * np.eye(n)) @ rng.standard_normal(n)
        kw = dict(xy=xy)
        zb = zn = np.zeros(1)
    else:
        d = 10 ** rng.uniform(1.3, 2.9, S * n)
        z = rng.standard_normal(S * n)
        zb, zn = rng.standard_normal((2, S))
        kw = dict(site=site)
    w = rng.uniform(0, 20, len(d))
    y = (t["intercept"] + t.get("intercept_spread", 0) * zb[site]
         + 10 * (t["exponent"] + t.get("exponent_spread", 0) * zn[site]) * np.log10(d / 100) + t["w"] * w
         + t["sigma"] * z)
    if not correlated:
        limit = np.quantile(y, 0.8)
        kw["censored"] = y > limit
        y = np.minimum(y, limit)
    return t, cal.infer_pathloss(d, y, terms={"w": w}, d0=100.0, priors=pri, seed=int(rng.integers(1 << 30)), **kw,
                                 **SAMPLER)


def table(rng, _):
    base = bundled_table("3GPP_38.901_UMa_NLOS")
    t, obs = {}, {}
    n = int(rng.integers(5, 80))
    d = rng.uniform(50, 800, n)
    for q in ("DS", "AS_A", "XPR"):
        m, s = base.lsp_moments(q, FC / 1e9, d2d=d, h_bs=25.0)
        t[f"{q}.shift"] = rng.standard_normal() * s.mean()
        t[f"{q}.spread"] = 1.5 ** rng.standard_normal()
        obs[q] = m + t[f"{q}.shift"] + s * t[f"{q}.spread"] * rng.standard_normal(n)
    return t, cal.infer_table(base, obs, FC, distance=d, seed=int(rng.integers(1 << 30)), **SAMPLER)


CASES = {"materials, link gains": (materials, "gain"), "materials, path powers": (materials, "paths"),
         "path loss, 6 sites, 20 % below the noise floor": (pathloss, False),
         "path loss, correlated shadowing": (pathloss, True), "scenario table": (table, None)}


def one(job):
    name, seed = job
    f, arg = CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, p = f(np.random.default_rng([seed, len(name)]), arg)
    ok = p.converged or max(p.rhat.values()) < 1.05
    return name, ok, {k: float(np.mean(p[k] < v)) for k, v in t.items()}


def coverage(runs):
    jobs = [(n, s) for s in range(runs) for n in CASES]
    out = {n: [] for n in CASES}
    bad = dict.fromkeys(CASES, 0)
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for n, ok, r in ex.map(one, jobs, chunksize=2):
            out[n].append(r)
            bad[n] += not ok
    res = {}
    for n, rows in out.items():
        q = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        every = np.concatenate(list(q.values()))
        inside = lambda v, lv: float(np.mean(np.abs(v - 0.5) < lv / 2))                          # noqa: E731
        res[n] = dict(runs=len(rows), not_converged=bad[n], cover50=inside(every, 0.5), cover90=inside(every, 0.9),
                      per_parameter={k: [inside(v, 0.5), inside(v, 0.9)] for k, v in q.items()})
        print(f"{n}: {len(rows)} runs, {bad[n]} not converged; true value in the 50 % interval "
              f"{100 * res[n]['cover50']:.0f} %, in the 90 % interval {100 * res[n]['cover90']:.0f} %")
        for k, v in res[n]["per_parameter"].items():
            print(f"    {k:28s} {100 * v[0]:4.0f} {100 * v[1]:4.0f}")
    return res


def against_emcee():
    import emcee
    rng = np.random.default_rng(5)
    t, p = materials(rng, "paths")
    p = bayes.fit(p.problem, chains=4, draws=3000, warmup=1000)
    n = len(p.names)
    s = emcee.EnsembleSampler(40, n, lambda u: p.problem.logpost(u)[0])
    u0 = p.problem.unbounded(p.draws[rng.integers(0, len(p.draws), 40)])
    s.run_mcmc(u0, 4000)
    e = p.problem.values(s.get_chain(discard=1000, flat=True))
    rows = []
    for k, name in enumerate(p.names):
        a, b = np.quantile(p.draws[:, k], [0.05, 0.5, 0.95]), np.quantile(e[:, k], [0.05, 0.5, 0.95])
        rows.append(dict(name=name, propagon=a.tolist(), emcee=b.tolist()))
        print(f"{name:26s} propagon {a.round(4)}  emcee {b.round(4)}  true {t[name]:.4f}")
    return rows


def glass():
    y, i, f, rx = cal.glass_wall_measurements()
    p = cal.infer_reflections(i, y, f, "itu-glass", group=rx)
    print(p.summary(names=["itu-glass.eps_r", "itu-glass.sigma", "noise_db", "group_db"]))
    from propagon.materials import MATERIALS
    m = MATERIALS["itu-glass"]
    out = dict(n=len(y), eps_r=[p.median("itu-glass.eps_r"), *p.interval("itu-glass.eps_r")],
               learned_eps_r=p.learned("itu-glass.eps_r"), learned_sigma=p.learned("itu-glass.sigma"), loss={})
    for fq in (234e9, 318e9):
        q = p.loss("itu-glass", [0.0], fc=fq)
        itu = float(cal.reflection_loss_db(0.0, m.relative_permittivity(fq), m.conductivity(fq), fq))
        out["loss"][f"{fq / 1e9:.0f}"] = dict(mean=float(q["mean"][0]), low=float(q["low"][0]),
                                              high=float(q["high"][0]), itu=itu, itu_eps_r=m.relative_permittivity(fq))
    print(out)
    return out


def campus_data(root):
    from propagon.system import twin
    S = Path(root) / "separated_data"
    data = twin.load_powder(S / "all_data" / "single_tx.json")
    noise = twin.powder_noise_floors(S / "all_data" / "no_tx.json")
    out = []
    for part in ("train", "test"):
        split = S / "train_test_splits" / "random_split" / f"random_{part}.json"
        d = data.subset(sorted(json.loads(split.read_text())))
        dist = np.hypot(*(d.tx[d.sample] - d.rx).T)
        keep = np.array([not str(s).startswith("bus-") and str(s) in noise for s in d.site]) & (dist > 10)
        floor = np.array([noise.get(str(s), 0.0) + 3 for s in d.site])
        out.append(dict(site=d.site[keep].astype(str), d=dist[keep], limit=-floor[keep],
                        cen=(d.rss < floor)[keep], y=-np.maximum(d.rss, floor)[keep]))
    return out


def campus_run(job):
    """One training subset: ``n`` links per receiver, or all receivers but one (``hold``)."""
    root, n, seed, hold = job
    tr, te = campus_data(root)
    rng = np.random.default_rng([n, seed])
    names = [s for s in np.unique(tr["site"]) if s != hold]
    sel = np.concatenate([rng.permutation(np.flatnonzero(tr["site"] == s))[:n] for s in names])
    p = cal.infer_pathloss(tr["d"][sel], tr["y"][sel], site=tr["site"][sel], censored=tr["cen"][sel], seed=seed)
    N = len(te["y"])
    mu, lo, hi, ls = (np.full(N, np.nan) for _ in range(4))
    for s in ([hold] if hold else names):
        m = te["site"] == s
        r = p.predict(te["d"][m], site=None if hold else s)
        mu[m], lo[m], hi[m] = r["mean"], r["low"], r["high"]
        k = sel[(tr["site"][sel] == s) & ~tr["cen"][sel]]
        if len(k) >= 3:                                  # least squares per receiver needs three links above the floor
            X = lambda d: np.c_[np.ones(len(d)), np.log10(d)]                                    # noqa: E731
            ls[m] = X(te["d"][m]) @ np.linalg.lstsq(X(tr["d"][k]), tr["y"][k], rcond=None)[0]
    m = np.isfinite(mu)
    # what the receiver reports: never below its floor
    clip = lambda v: np.minimum(v[m], te["limit"][m])                                            # noqa: E731
    Y, up = te["y"][m], ~te["cen"][m]
    ls = np.where(np.isfinite(ls), ls, np.nanmedian(ls)) if np.isfinite(ls).any() else ls
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))                                              # noqa: E731
    return dict(n=n, hold=hold, converged=p.converged, rmse=rms(clip(mu) - Y), rmse_ls=rms(clip(ls) - Y),
                rmse_above=rms((clip(mu) - Y)[up]), rmse_ls_above=rms((clip(ls) - Y)[up]),
                cover90=float(np.mean((Y >= clip(lo)) & (Y <= clip(hi)))),
                cover90_above=float(np.mean(((Y >= lo[m]) & (Y <= hi[m]))[up])))


def campus(root):
    sites = np.unique(campus_data(root)[0]["site"])
    jobs = [(root, n, s, None) for n in (3, 5, 10, 20, 50) for s in range(5)] + [(root, 20, 0, s) for s in sites]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        R = list(ex.map(campus_run, jobs))
    keys = [k for k in R[0] if k not in ("n", "hold", "converged")]
    out = dict(receivers=len(sites), links={}, new_receiver=None)
    for n in (3, 5, 10, 20, 50):
        r = [q for q in R if q["n"] == n and q["hold"] is None]
        out["links"][n] = {k: float(np.mean([q[k] for q in r])) for k in keys}
        out["links"][n]["not_converged"] = sum(not q["converged"] for q in r)
        print(n, {k: round(v, 3) for k, v in out["links"][n].items()})
    r = [q for q in R if q["hold"]]
    out["new_receiver"] = {k: float(np.mean([q[k] for q in r])) for k in ("rmse", "cover90", "cover90_above")}
    out["new_receiver"]["not_converged"] = sum(not q["converged"] for q in r)
    print("receiver without measurements:", out["new_receiver"])
    return out


if __name__ == "__main__":
    runs = {"coverage": lambda a: coverage(int(a[0]) if a else 100), "emcee": lambda a: against_emcee(),
            "glass": lambda a: glass(), "campus": lambda a: campus(a[0])}
    result = runs[sys.argv[1]](sys.argv[2:])
    f = Path(__file__).resolve().parents[1] / "docs" / "learned-calibration.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    d[sys.argv[1]] = result
    f.write_text(json.dumps(d, indent=1) + "\n")
