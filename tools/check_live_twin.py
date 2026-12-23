"""Check the follower of the live twin (6.0) on a real network.

The POWDER outdoor RSS dataset (University of Utah, Mitchell, Baset, Kasera,
Bhaskara, Zenodo 10.5281/zenodo.10962857, CC BY 4.0): 25 receivers and shuttles
on a campus hear handheld transmitters. The model of the campus (terrain and
buildings, ``propagon.system.twin.RadioTwin``) is fitted on April and then
stays as it is. The measurements of July and November arrive in the order in
which they were taken, a minute at a time. Every minute is predicted before it is
learned from.

    python tools/check_live_twin.py [--data DIR] [--out docs/live-twin.json]

Settings of the follower are chosen on April alone, never on the months that
are used for the result.
"""
import argparse
import datetime as dt
import itertools
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from propagon.system import twin
from propagon.twin import FollowConfig, Follower

FC = 462.7e6


def seconds(keys):
    return np.array([dt.datetime.fromisoformat(str(k)).replace(tzinfo=dt.timezone.utc).timestamp() for k in keys])


def score(e, sd=None):
    e = np.asarray(e)
    r = dict(n=int(len(e)), rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))), bias=float(np.mean(e)))
    if sd is not None:
        a = np.abs(e) / np.asarray(sd)
        r.update(within_1sd=float(np.mean(a <= 1)), within_2sd=float(np.mean(a <= 2)))
    return r


class Links:
    """Links of a period, in time order, with the model's level (nan offset: a
    receiver the model has never seen starts at the median offset)."""

    def __init__(self, data, model, noise, order=None):
        f = model.features(data.tx[data.sample], data.rx, data.site)
        off = model.fit_.offset
        self.known = np.isin(data.site, list(off))
        middle = float(np.median(list(off.values())))
        sl = np.array([model._site_slope.get(n, model.fit_.slope) for n in data.site])
        o = np.array([off.get(n, middle) for n in data.site])
        self.level = o - sl * f["logd"] - model.fit_.w_diff * f["diff_db"] - model.fit_.w_clutter * f["clutter_m"]
        self.floor = np.array([noise.get(n, np.nan) for n in data.site])
        self.t = seconds(data.key)[data.sample]
        self.xy, self.site, self.rss = data.tx[data.sample], data.site, data.rss
        self.ok = np.isfinite(self.floor) & (self.rss >= self.floor + 3)
        self.mobile = np.array([str(n).startswith("bus-") for n in data.site])
        self.spread = float(np.std(list(off.values())))


def stream(links, config, followers=None, new_offset_db=None, block=60.0, learn=True):
    """Predict each block of time, then learn it. Returns error, sd and number
    of earlier measurements per link (nan where nothing was measured)."""
    followers = {} if followers is None else followers
    err, sd, seen = (np.full(len(links.t), np.nan) for _ in range(3))
    b = np.floor(links.t / block)
    for k in np.unique(b):
        m = np.flatnonzero((b == k) & links.ok)
        now = links.t[m].max() if len(m) else 0
        for s in np.unique(links.site[m]):
            j = m[links.site[m] == s]
            if s not in followers:
                c = FollowConfig(**vars(config))
                if not links.known[j[0]] and new_offset_db:
                    c.offset_db = new_offset_db
                followers[s] = Follower(c)
            f = followers[s]
            add, d = f.predict(links.xy[j], now)
            if links.mobile[j[0]]:                          # it moves: only the offset holds
                add, d = np.full(len(j), f.offset(now)[0]), np.full(len(j), np.hypot(f.offset(now)[1], config.local_db))
            y = 10 * np.log10(10 ** ((links.level[j] + add) / 10) + 10 ** (links.floor[j] / 10))
            err[j], sd[j], seen[j] = y - links.rss[j], np.hypot(d, config.noise_db), len(f)
            if learn:
                f.add(links.t[j], links.xy[j], links.rss[j] - links.level[j])
    return err, sd, seen


def _share(links):
    _judge.links = links


def _judge(config):
    """How badly ``config`` foresees the links (negative log-likelihood)."""
    e, s, _ = stream(_judge.links, config, block=600.0)
    ok = np.isfinite(e) & _judge.links.known
    v = s[ok] ** 2
    return float(np.mean(0.5 * np.log(v) + 0.5 * e[ok] ** 2 / v))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(Path.home() / ".cache" / "propagon" / "powder"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "live-twin.json"))
    a = ap.parse_args()
    root = twin.fetch_powder(a.data)
    S = root / "separated_data"
    data = twin.load_powder(S / "all_data" / "single_tx.json")
    noise = twin.powder_noise_floors(S / "all_data" / "no_tx.json")
    xy = np.concatenate([data.tx, data.rx])
    lo, hi = xy.min(0) - 150, xy.max(0) + 150
    surface = twin.SurfaceModel.from_geotiff(root / "corrected_dsm.tif", west=lo[0], south=lo[1], east=hi[0],
                                             north=hi[1], step=4)

    def part(*names):
        return data.subset(sorted({k for n in names
                                   for k in json.loads((S / "train_test_splits" / "seasonal_split" / n).read_text())}))
    april, later = part("april.json"), part("july.json", "november.json")

    # settings: fit on the first half of April, follow the second half
    half = np.sort(april.key)[april.n_samples // 2]
    first, second = april.subset(april.key[april.key < half]), april.subset(april.key[april.key >= half])
    m0 = twin.RadioTwin(surface, FC, noise)
    m0.fit(first)
    L0 = Links(second, m0, noise)
    choices = [FollowConfig(distance=dist, local_db=local, noise_db=nd, local_time=lt * 86400.0, offset_db=od,
                            offset_time=30 * 86400.0)
               for dist, local, nd, lt, od in itertools.product((40, 80, 160, 320), (6, 8), (3, 4.5), (1, 30, 365), (2, 4))]
    with mp.get_context("fork").Pool(initializer=_share, initargs=(L0,)) as pool:
        grid = sorted(zip(pool.map(_judge, choices, chunksize=1), choices), key=lambda g: g[0])
    best = grid[0][1]
    print("settings from April:", best)

    model = twin.RadioTwin(surface, FC, noise)
    model.fit(april)
    La, Ll = Links(april, model, noise), Links(later, model, noise)
    followers = {}
    stream(La, best, followers, block=600.0)
    before, _, _ = stream(Ll, best, {}, learn=False)
    e, s, seen = stream(Ll, best, followers, new_offset_db=max(La.spread, best.offset_db))
    ok = np.isfinite(e)
    known, new = ok & Ll.known, ok & ~Ll.known
    out = dict(dataset="POWDER outdoor RSS, 10.5281/zenodo.10962857, CC BY 4.0", fc_hz=FC, fitted_on="April 2022",
               followed="July and November 2022", settings={k: v for k, v in vars(best).items()},
               known=dict(frozen=score(before[known]), live=score(e[known], s[known])),
               new=dict(frozen=score(before[new]), live=score(e[new], s[new])))
    out["new_by_age"] = [dict(measured=[lo_, hi_ if np.isfinite(hi_) else None], frozen=score(before[m]), live=score(e[m], s[m]))
                         for lo_, hi_ in ((0, 1), (1, 10), (10, 100), (100, np.inf))
                         if (m := new & (seen >= lo_) & (seen < hi_)).sum() > 20]
    month = np.array([k[:7] for k in later.key])[later.sample]
    out["months"] = {str(k): dict(frozen=score(before[known & (month == k)]), live=score(e[known & (month == k)], s[known & (month == k)]))
                     for k in np.unique(month) if (known & (month == k)).any()}
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
