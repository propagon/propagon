"""Do the error bars hold the truth as often as they say? A 95 % interval should miss it in 5 % of the cases.

    python tools/check_error_bars.py --json docs/error-bars.json            # everything, about four minutes on four cores
    python tools/check_error_bars.py rates --json out.json                  # one part: rates, drops, maps

``rates``: many short link simulations against one long one. ``drops``: groups of user drops of a network against all
drops together. ``maps``: the error bars of a coverage map made from path loss formulas, against maps in which
``propagon.system.link_budget`` drew line of sight and shadowing with its own random fields (sums of sinusoids; the
error bars use Fourier transforms). None of this says anything about the error against real networks: the truth here is
the simulator run for long, or the 3GPP model with its shadowing.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import propagon as pg
from propagon.uncertainty import proportion_interval


def _share(low, high, truth) -> float:
    return round(float(np.mean((np.asarray(low) <= truth) & (truth <= np.asarray(high)))), 3)


# ---- rates ------------------------------------------------------------------ #

RUNS, SLOTS = 400, 60


def _rayleigh(rng):
    h = (rng.standard_normal((1, 1, 1, 1)) + 1j * rng.standard_normal((1, 1, 1, 1))) / math.sqrt(2)
    return pg.Channel(coeff=h, delays=np.zeros((1, 1)), fc=3.5e9, times=np.zeros(1), rx_positions=np.zeros((1, 3)),
                      tx_position=np.zeros(3), state="NLOS", los=False, loss_db=np.zeros(1), lsp={})


def _link(seed):
    from propagon.link import Carrier, run_coded, run_uncoded
    c = Carrier(n_rb=6, scs_khz=15)
    kw = dict(mcs_index=4, snr_db=(6, 12, 18), channel_factory=_rayleigh, normalize=False)
    a = run_coded(c, n_blocks=SLOTS, rng=seed, **kw)
    b = run_coded(c, n_blocks=4 * SLOTS, target_errors=10, rng=[seed, 1], **kw)
    u = run_uncoded(c, "qpsk", (0, 10, 20), channel_factory=_rayleigh, normalize=False, n_drops=SLOTS, rng=[seed, 2])
    return (a.bler, a.bler_interval(), b.bler, b.blocks, b.bler_interval(), u.ber, u.ber_interval(),
            proportion_interval(u.ber * u.bits, u.bits))


def rates(pool):
    r = list(pool.map(_link, range(RUNS), chunksize=4))
    mean = np.mean([x[0] for x in r], axis=0)
    fade = 0.5 * (1 - np.sqrt(10 ** (np.array([0, 10, 20]) / 10) / (2 + 10 ** (np.array([0, 10, 20]) / 10))))
    rows = []
    for i, s in enumerate((6, 12, 18)):
        rows.append(dict(case=f"block errors in Rayleigh fading at {s} dB, {SLOTS} slots", truth=round(float(mean[i]), 4),
                         held=_share([x[1][0][i] for x in r], [x[1][1][i] for x in r], mean[i])))
        rows.append(dict(case=f"block errors in Rayleigh fading at {s} dB, stop at 10 errors", truth=round(float(mean[i]), 4),
                         held=_share([x[4][0][i] for x in r], [x[4][1][i] for x in r], mean[i])))
    for i, s in enumerate((0, 10, 20)):
        rows.append(dict(case=f"QPSK bit errors in Rayleigh fading at {s} dB, {SLOTS} drops", truth=round(float(fade[i]), 5),
                         held=_share([x[6][0][i] for x in r], [x[6][1][i] for x in r], fade[i]),
                         held_if_bits_were_independent=_share([x[7][0][i] for x in r], [x[7][1][i] for x in r], fade[i])))
    return rows


# ---- drops ------------------------------------------------------------------ #

DROPS = 1200


def _one_drop(seed):
    from propagon.system import Network, run_drops
    from propagon.system.kpi import _drop
    r = run_drops(Network.hexagonal(n_rings=0), n_drops=1, per_cell=8, seed=seed, n_slots=60)[0]
    return _drop(r), r.config, float(r.duration)


def drops(pool):
    from propagon.system.kpi import _pool
    got = list(pool.map(_one_drop, range(DROPS), chunksize=8))
    parts, cfg = [g[0] for g in got], got[0][1]
    head = dict(direction="DL", bandwidth_hz=float(cfg["bandwidth_hz"]), n_cells=int(cfg["n_cells"]), duration_s=got[0][2],
                full_buffer=True, xr_x=0.99)
    truth = _pool(parts, head)._values()
    rows = []
    for size in (3, 5, 10):
        reps = [_pool(parts[k:k + size], head).intervals() for k in range(0, DROPS - size + 1, size)]
        for key in ("se_avg", "se_user_p5", "user_throughput_mbps.p50", "sinr_db.p5", "initial_bler"):
            rows.append(dict(kpi=key, drops=size, truth=round(float(truth[key]), 4), groups=len(reps),
                             held=_share([r[key].low for r in reps], [r[key].high for r in reps], truth[key]),
                             width=round(float(np.median([r[key].high - r[key].low for r in reps])), 4)))
    return rows


# ---- maps ------------------------------------------------------------------- #

MAPS = 200


def _sites():
    return [pg.Site([-250.0, 0, 25]), pg.Site([250.0, 60, 25]), pg.Site([20.0, 420, 25])]


GRID = np.linspace(-400, 400, 33)
CASES = {"UMa": 3.5e9, "UMi": 28e9}


def _real(job):
    """Coverage of one 'real' area: line of sight and shadowing from propagon.system."""
    from propagon.coverage import _loss_3gpp
    from propagon.system import DropRule, Network, link_budget
    from propagon.system.network import UEs
    scen, seed = job
    sites, fc = _sites(), CASES[scen]
    net = Network.from_sites(sites, scenario=scen, fc=fc, ue_rule=DropRule(indoor=0.0))
    X, Y = np.meshgrid(GRID, GRID)
    q = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 1.5)]
    n = len(q)
    lb = link_budget(net, UEs(q, np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n), np.ones(n, int), 7.0, 0.0),
                     seed=seed, spatial_consistency=True)
    sc = pg.get_scenario(scen)
    shadow = lb.coupling_db - lb.antenna_gain_db + lb.pathloss_db
    rx = np.array([s.power_dbm - _loss_3gpp(sc, s.position, q, 1.5, fc, 25.0, lb.los[:, i])[1] + shadow[:, i]
                   for i, s in enumerate(sites)])
    p = 10 ** (rx / 10)
    best = p.max(0)
    noise = 10 ** (pg.coverage.noise_dbm(20e6) / 10)
    return 10 * np.log10(best), 10 * np.log10(best / (p.sum(0) - best + noise))


def maps(pool):
    out = []
    for scen, fc in CASES.items():
        cm = pg.coverage_map(_sites(), GRID, GRID, fc=fc, method="3gpp", scenario=scen, seed=0)
        bars = cm.error_bars()
        real = list(pool.map(_real, [(scen, s) for s in range(MAPS)], chunksize=5))
        rx, sinr = np.array([r[0] for r in real]), np.array([r[1] for r in real])
        edge = float(np.quantile(rx, 0.2))                                # a level that about 80 % of the area reach
        row = dict(map=f"{scen} at {fc / 1e9:g} GHz, three sites", areas=MAPS,
                   level_held=_share(bars.low_dbm.ravel(), bars.high_dbm.ravel(), rx),
                   sinr_held=_share(bars.low_sinr_db.ravel(), bars.high_sinr_db.ravel(), sinr),
                   level_band_db=round(float(np.median(bars.high_dbm - bars.low_dbm)), 1))
        for name, kw, got in (("share_of_level", dict(rx_dbm=edge), (rx >= edge).mean(1)),
                              ("share_of_sinr", dict(sinr_db=0.0), (sinr >= 0.0).mean(1))):
            e = bars.coverage(**kw)
            row[name] = dict(mean=round(float(got.mean()), 3), expected=round(e.value, 3), low=round(e.low, 3), high=round(e.high, 3),
                             held=_share(e.low, e.high, got), map_alone=round(cm.coverage(**kw), 3))
        out.append(row)
    return out


def main():
    parts = {f.__name__: f for f in (rates, drops, maps)}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("parts", nargs="*", metavar="part", help=f"of {', '.join(parts)}")
    p.add_argument("--json", type=Path)
    p.add_argument("--workers", type=int)
    a = p.parse_args()
    out = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for name in a.parts or parts:
            t = time.time()
            out[name] = parts[name](pool)
            print(f"{name} ({time.time() - t:.0f} s)")
            for row in out[name]:
                print("  ", row)
    if a.json:
        old = json.loads(a.json.read_text(encoding="utf-8")) if a.json.exists() else {}
        a.json.write_text(json.dumps({**old, **out}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
