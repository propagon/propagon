"""Large ray-traced coverage maps on every processor core.

The receivers of a coverage map do not depend on each other, so the map is cut into sets of
rows that are traced in processes of their own and put together again: the same numbers as
in one piece. Diffuse scattering and 3GPP clusters draw random numbers over the whole map and
stay in one piece."""
from __future__ import annotations

import contextlib

import numpy as np

from propagon import coverage
from propagon.raytrace import GROUND, RayTracer

WORTH_IT = 15_000                                  # receivers times transmitters; below, starting processes costs more
PART = 6_000                                       # receivers times transmitters in one part
_one = coverage.coverage_map
MAP_ONLY = ("z", "fc", "scene", "method", "scenario", "bandwidth", "seed")          # the rest is for the ray tracer


class _Tracer(RayTracer):
    """The ray tracer looks for paths by way of a wall and the ground only for walls that reflect to
    some receiver. ``walls`` names those of the whole map to each part, and ``once`` holds the paths with
    one reflection, which were traced to find them; both by transmitter."""

    walls, once = None, None

    def _launch(self, txs):
        out = super()._launch(txs)
        if self.walls is None or not self.use_ground:
            return out
        return [set(q) | {p for f in self.walls[tuple(t)] for p in ((f, GROUND), (GROUND, f))} for t, q in zip(txs, out)]

    def _trace_sequences(self, tx, rx, seqs, fc, **kw):
        if self.once is not None and seqs.shape[1] == 1:
            return self.once[tuple(tx)]
        return super()._trace_sequences(tx, rx, seqs, fc, **kw)


def _tracer(kw):
    own = {k: v for k, v in kw.items() if k not in MAP_ONLY}
    return _Tracer(kw["scene"], **own), {k: v for k, v in kw.items() if k in MAP_ONLY}


def _once(args):
    """The paths with one reflection, for each transmitter."""
    sites, x, y, kw = args
    t, _ = _tracer(kw)
    _, points, inside = coverage._grid_points(x, y, kw["z"], t.scene, "absolute")
    first = np.array([*range(len(t.faces.normal)), *([GROUND] if t.use_ground else [])], int).reshape(-1, 1)
    return {tuple(p): t._trace_sequences(p, points[~inside], first, kw["fc"]) for p in {tuple(s.position): np.asarray(s.position, float) for s in sites}.values()}


def _part(args):
    sites, x, y, kw, walls, once = args
    t, kw = _tracer(kw)
    t.walls, t.once = walls, once
    c = _one(sites, x, y, tracer=t, **kw)
    return c.gain_db, c.los, c.delay_spread, c.angular_spread, c.info


@contextlib.contextmanager
def all_cores(report, cores=None):
    """Inside, ``propagon run`` makes coverage maps on ``cores`` cores and reports the share that is done."""
    def coverage_map(sites, x, y, **kw):
        from .studies.pool import Context
        ctx = Context(report, cores, memory=1.0)
        work = len(sites) * len(x) * len(y)
        if kw.get("method") != "raytrace" or kw.get("scattering") or kw.get("mixed") or work < WORTH_IT or ctx.cores < 2:
            return _one(sites, x, y, **kw)
        # every n-th row in a part: each then has its share of the busy streets
        n = min(len(y), max(2 * ctx.cores, round(work / PART)))
        rows = [(sites, x, y[k::n], kw) for k in range(n)]
        walls, once, start = None, [None] * n, 0.0
        if kw.get("max_depth", 2) >= 2 and kw.get("reflection", True):
            start = 0.4
            once = ctx.map(_once, rows, end=start, text="Tracing")
            walls = {t: set().union(*({int(f) for f in np.unique(o[t]["faces"][:, 0])} - {GROUND} for o in once if o[t] is not None)) for t in once[0]}
        parts = ctx.map(_part, [(*r, walls, o) for r, o in zip(rows, once)], start=start, text="Tracing")
        whole = [np.empty((len(sites), len(y), len(x)), a.dtype) for a in parts[0][:4]]
        for k, p in enumerate(parts):
            for a, b in zip(whole, p):
                a[:, k::n] = b
        return coverage.CoverageMap(np.asarray(x, float), np.asarray(y, float), float(kw["z"]), float(kw["fc"]), list(sites), *whole,
                                    float(kw["bandwidth"]), 7.0, "raytrace", parts[0][4])
    coverage.coverage_map = coverage_map
    try:
        yield
    finally:
        coverage.coverage_map = _one
