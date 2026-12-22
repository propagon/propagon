"""Propagon System 2.3 (System 3.0, module 3): a radio digital twin of a
real network, checked against real measurements.

The network is the POWDER testbed of the University of Utah: 25 or so
receivers on rooftops, walls, poles and campus shuttles, and handheld 1 W
transmitters at 462.7 MHz carried around campus (the POWDER outdoor RSS
dataset, Mitchell, Baset, Kasera, Bhaskara, Zenodo 10.5281/zenodo.10962857,
CC BY 4.0). The map is the 0.5 m State of Utah LiDAR surface model shipped
with the dataset.

1. Prediction error on the dataset's own train/test splits (random,
   spatial grid, seasonal, mode of transport) for a fitted log-distance
   model per receiver (baseline), the twin (map: diffraction and clutter)
   and the live twin (kriged residuals of the training measurements).
2. A live network: the twin is fitted on April and then takes the July and
   November measurements in time order, in batches; every batch is
   predicted before it is added.
3. Transmitter localization from the RSS at the fixed receivers, with
   each model's radio maps (20 m grid), against two simple baselines.

    python examples/system/14_twin.py [--data DIR] [--quick]

DIR holds the dataset (downloaded there on first use, 292 MB); default
~/.cache/propagon/powder. About 4 minutes (--quick: about 1 minute).
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np                                             # noqa: E402

from propagon.system import twin                               # noqa: E402

quick = "--quick" in sys.argv
data_dir = Path(sys.argv[sys.argv.index("--data") + 1]) if "--data" in sys.argv else \
    Path.home() / ".cache" / "propagon" / "powder"
out = Path(__file__).resolve().parents[2] / "docs" / "system-twin.json"
FC = 462.7e6
MODELS = ("log-distance", "twin", "live twin")

twin.fetch_powder(data_dir)
S = data_dir / "separated_data"
T = S / "train_test_splits"
data = twin.load_powder(S / "all_data" / "single_tx.json")
noise = twin.powder_noise_floors(S / "all_data" / "no_tx.json")
xy = np.concatenate([data.tx, data.rx])
lo, hi = xy.min(0) - 150, xy.max(0) + 150
t0 = time.time()
surface = twin.SurfaceModel.from_geotiff(data_dir / "corrected_dsm.tif", west=lo[0], south=lo[1], east=hi[0],
                                         north=hi[1], step=4)
print(f"surface {surface.z.shape} at {surface.cell:.0f} m in {time.time() - t0:.1f} s; "
      f"{data.n_samples} samples, {len(data.rss)} links, {len(set(data.site.tolist()))} receivers")


def keys(*names):
    k = []
    for n in names:
        k += list(json.loads((T / n).read_text()))
    return sorted(set(k))


def stats(e):
    e = np.asarray(e)
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), bias=float(np.mean(e)),
                n=int(len(e)))


def models(train, feats=None):
    """The three models fitted on ``train``: {name: (RadioTwin, live)}."""
    ld = twin.RadioTwin(surface, FC, noise, model="log-distance")
    ld.fit(train)
    tw = twin.RadioTwin(surface, FC, noise)
    ftr = tw.features(train.tx[train.sample], train.rx, train.site)
    tw.fit(train, features=ftr)
    lv = twin.RadioTwin(surface, FC, noise)
    lv.fit(train, features=ftr)
    lv.update(train, features=ftr)
    return {"log-distance": (ld, False), "twin": (tw, False), "live twin": (lv, True)}


def errors(ms, test):
    f = ms["twin"][0].features(test.tx[test.sample], test.rx, test.site)
    floor = ms["twin"][0]._floor(test.site)
    known = np.isin(test.site, list(ms["twin"][0].fit_.offset))       # receivers seen in training
    above = (test.rss >= floor + 3) & known
    r = dict(unseen_links=int((~known).sum()))
    for name, (m, live) in ms.items():
        p = m.predict(test.tx[test.sample], test.rx, test.site, live=live,
                      features=f if m.model == "twin" else None)
        e = p - test.rss
        r[name] = dict(all=stats(e[known]), above=stats(e[above]))
    return r


# 1. Prediction error on the dataset's own train/test splits ---------------------
SPLITS = {
    "random": (("random_split/random_train.json",), ("random_split/random_test.json",)),
    "grid": (("grid_split/grid_train.json",), ("grid_split/grid_test.json",)),
    "seasonal": (("seasonal_split/april.json", "seasonal_split/july.json"), ("seasonal_split/november.json",)),
    "transport": (("transportation_split/non_driving.json",), ("transportation_split/driving.json",)),
}
if quick:
    SPLITS = {k: SPLITS[k] for k in ("random", "grid")}
res = dict(dataset=dict(samples=int(data.n_samples), links=int(len(data.rss)),
                        receivers=int(len(set(data.site.tolist()))), fc_hz=FC, cell_m=surface.cell),
           splits={}, fits={})
fitted = {}
for sp, (tr_f, te_f) in SPLITS.items():
    t = time.time()
    train, test = data.subset(keys(*tr_f)), data.subset(keys(*te_f))
    ms = models(train)
    fitted[sp] = (ms, train, test)
    res["splits"][sp] = dict(train=int(train.n_samples), test=int(test.n_samples), errors=errors(ms, test))
    ft = ms["twin"][0].fit_
    res["fits"][sp] = dict(slope=ft.slope, w_diff=ft.w_diff, w_clutter=ft.w_clutter,
                           log_distance_slope=float(np.median(list(ms["log-distance"][0]._site_slope.values()))),
                           gp={n: {k: float(g[k]) for k in ("sill", "range", "nugget")}
                               for n, g in ms["live twin"][0].gp.items()})
    e = res["splits"][sp]["errors"]
    print(f"{sp:9s} train {train.n_samples:5d} test {test.n_samples:4d}  RMSE above floor (all links): " +
          "  ".join(f"{n} {e[n]['above']['rmse']:.2f} ({e[n]['all']['rmse']:.2f})" for n in MODELS) +
          f"  [{time.time() - t:.0f} s]", flush=True)

# 2. A live network: fit on April, then take July and November in batches -------
april = data.subset(keys("seasonal_split/april.json"))
stream = data.subset(keys("seasonal_split/july.json", "seasonal_split/november.json"))
batch = 400 if quick else 200
static = twin.RadioTwin(surface, FC, noise)
static.fit(april)
live = twin.RadioTwin(surface, FC, noise)
live.fit(april)
live.update(april)
order = np.argsort(stream.key)
rows = []
for b0 in range(0, stream.n_samples, batch):
    ks = stream.key[order[b0:b0 + batch]]
    B = stream.subset(ks)
    f = static.features(B.tx[B.sample], B.rx, B.site)
    known = np.isin(B.site, list(static.fit_.offset))
    joined = np.isin(B.site, list(live.fit_.offset)) & ~known      # new receivers the live twin has added
    fl = live._floor(B.site)
    above = B.rss >= fl + 3
    es = static.predict(B.tx[B.sample], B.rx, B.site, live=False, features=f) - B.rss
    el = live.predict(B.tx[B.sample], B.rx, B.site, live=True, features=f) - B.rss
    row = dict(start=str(ks[0]), end=str(ks[-1]), samples=int(B.n_samples), static=stats(es[above & known]),
               live=stats(el[above & known]), new_links=int((~known).sum()))
    if (above & joined).any():
        row["live_new_receivers"] = stats(el[above & joined])
    rows.append(row)
    live.update(B, features=f, max_points=4000)
    print(f"  batch {ks[0][:10]}..{ks[-1][:10]} static {row['static']['rmse']:.2f} live {row['live']['rmse']:.2f}"
          + (f"  new receivers {row['live_new_receivers']['rmse']:.2f} ({row['live_new_receivers']['n']} links)"
             if "live_new_receivers" in row else f"  ({row['new_links']} links at new receivers)"), flush=True)
res["live"] = dict(batch=batch, fitted_on="april", rows=rows)

# 3. Locate transmitters from the RSS at the fixed receivers -------------------
step = 40.0 if quick else 20.0
gx = np.arange(data.tx[:, 0].min() - 100, data.tx[:, 0].max() + 100, step)
gy = np.arange(data.tx[:, 1].min() - 100, data.tx[:, 1].max() + 100, step)
loc = {}
for sp in ("random", "grid"):
    ms, train, test = fitted[sp]
    t = time.time()
    m0 = ms["twin"][0]
    fixed = sorted({str(n) for n in train.site if not m0.mobile(n)})
    pos = {n: data.rx[data.site == n].mean(0) for n in fixed}
    maps = {name: {n: m.radio_map(n, pos[n], gx, gy, live=lv) for n in fixed} for name, (m, lv) in ms.items()}
    err = {k: [] for k in MODELS + ("strongest receiver", "weighted centroid")}
    for i in range(test.n_samples):
        sel = (test.sample == i) & np.isin(test.site, fixed)
        if sel.sum() < 3:
            continue
        rss = {str(n): float(v) for n, v in zip(test.site[sel], test.rss[sel])}
        truth = test.tx[i]
        for name, (m, _) in ms.items():
            p, _ = m.localize(rss, maps[name], gx, gy)
            err[name].append(float(np.hypot(*(np.array(p) - truth))))
        snr = np.array([rss[n] - m0.noise[n] for n in rss])
        P = np.array([pos[n] for n in rss])
        err["strongest receiver"].append(float(np.hypot(*(P[np.argmax(snr)] - truth))))
        w = 10 ** (np.maximum(snr, 0) / 10)
        err["weighted centroid"].append(float(np.hypot(*((w[:, None] * P).sum(0) / w.sum() - truth))))
    loc[sp] = {k: dict(median=float(np.median(v)), mean=float(np.mean(v)), p90=float(np.percentile(v, 90)),
                       n=len(v)) for k, v in err.items()}
    print(f"localization {sp} ({len(err['twin'])} samples, {len(fixed)} fixed receivers, {time.time() - t:.0f} s): " +
          "  ".join(f"{k} {v['median']:.0f} m" for k, v in loc[sp].items()), flush=True)
res["localization"] = dict(grid_m=step, splits=loc)
if not quick:
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)
