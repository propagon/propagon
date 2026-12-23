"""How soon does the live twin (6.0) notice what nobody told it?

Follows practice networks (:class:`propagon.twin.PracticeNetwork`: cells off
their data sheets, shadowing that no map shows, phones that differ, fading) and
changes one cell behind the twin's back: turned, tilted, weaker or silent.
Counts what was found, how soon and how exactly, and every event that was not
true. Quiet runs, in which nothing changes, count false alarms.

    python tools/check_twin_changes.py [--site FILE] [--phones 12 25] [--out docs/live-twin-changes.json]

docs/live-twin-changes.json was made with data/live-twin/site.json of the
website's repository, a piece of Chicago (8 minutes on 4 processors).
The practice network traces its rays like the twin does. So this checks the
statistics of the follower, not the ray tracer; tools/check_live_twin.py checks
the follower on a real network.
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

for _k in ("NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"                                    # one run per processor

import numpy as np  # noqa: E402

from propagon.twin import LiveTwin, PracticeNetwork, SiteModel, Studio  # noqa: E402

CHANGES = {"turned by 60 degrees": ("azimuth", "azimuth_deg", 60.0), "turned by 30 degrees": ("azimuth", "azimuth_deg", 30.0),
           "tilted by 8 degrees": ("tilt", "downtilt_deg", 8.0), "6 dB weaker": ("power", "power_dbm", -6.0),
           "silent": ("silent", "on", None)}
QUIET_BEFORE, WATCHED, STEP = 20.0, 40.0, 2.0               # seconds


def _start(site):
    _run.site = SiteModel.from_dict(site)
    _run.known = LiveTwin(_run.site)
    _run.known.map(spacing=40)                              # what the masts see is the same in every run


def _run(job):
    phones, seed, cell, change, seconds = job
    s = _run.site.copy()
    net = PracticeNetwork(s, phones, 5, seed=seed)
    tw = LiveTwin(s, net)
    for t in (net.tracer, tw.tracer):
        t.take_over(_run.known.tracer)
    out = dict(phones=phones, seed=seed, cell=cell, change=change)
    if change is not None:
        kind, key, by = CHANGES[change]
    for t in np.arange(0.0, seconds, STEP):
        if change is not None and t == QUIET_BEFORE:
            v = net.site.things["cell"][cell][key]
            net.change(cell, **{key: False if by is None else v + by})
        for e in tw.step(float(t)):
            if e.cell == cell and "after" not in out:
                out["after"], out["first"] = float(t) - QUIET_BEFORE, e.kind
    mine = [e for e in tw.events if e.cell == cell and e.kind == (kind if change else None)]
    out.update(found=bool(mine), estimate=mine[0].change if mine and change != "silent" else None,
               untrue=[e.text for e in tw.events if e not in mine[:1]], reports=tw.stats["reports"], accuracy=tw.accuracy())
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--site", help="a site of the studio (default: its sample city)")
    a.add_argument("--phones", type=int, nargs="+", default=[12, 25])
    a.add_argument("--seeds", type=int, default=2, help="practice networks per change")
    a.add_argument("--quiet", type=float, default=600.0, help="seconds of every quiet run")
    a.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "live-twin-changes.json"))
    a = a.parse_args()
    if a.site:
        site = SiteModel.load(a.site)
    else:
        site = Studio()
        site.new(city=True)
        site = site.twin.site
    cells = list(site.things["cell"])
    jobs = [(p, 100 + k, None, None, a.quiet) for p in a.phones for k in range(a.seeds)]
    jobs += [(p, k, c, w, QUIET_BEFORE + WATCHED) for p in a.phones for w in CHANGES for k in range(a.seeds) for c in cells]
    with mp.get_context("spawn").Pool(initializer=_start, initargs=(site.to_dict(),)) as pool:
        runs = pool.map(_run, jobs, chunksize=1)
    out = dict(site=site.settings["name"], buildings=len(site.things["building"]), cells=len(cells),
               reports_every_s=2.0, watched_s=WATCHED, by_phones={})
    for p in a.phones:
        quiet = [r for r in runs if r["phones"] == p and r["change"] is None]
        e = dict(quiet=dict(minutes=a.quiet / 60 * len(quiet), reports=sum(r["reports"] for r in quiet),
                            false_alarms=sum(len(r["untrue"]) for r in quiet),
                            rms_db=float(np.sqrt(np.mean([r["accuracy"]["rms_db"] ** 2 for r in quiet])))))
        for w, (_, _, by) in CHANGES.items():
            r = [x for x in runs if x["phones"] == p and x["change"] == w]
            f = [x for x in r if x["found"]]
            e[w] = dict(tried=len(r), found=len(f), median_s=float(np.median([x["after"] for x in f])) if f else None,
                        first_guess_other_kind=sum(x["first"] != CHANGES[w][0] for x in f), untrue_events=sum(len(x["untrue"]) for x in r))
            if by is not None and f:
                e[w]["mean_abs_error"] = float(np.mean([abs(x["estimate"] - by) for x in f]))
        out["by_phones"][p] = e
    print(json.dumps(out, indent=1))
    for r in runs:
        if r["untrue"]:
            print("not true:", {k: r[k] for k in ("phones", "seed", "cell", "change", "untrue")})
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
