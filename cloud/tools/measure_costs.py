"""Measures how long each study takes and how much memory it needs, for the estimates that people see before a run.

    PYTHONPATH=cloud/worker:desktop:bot python cloud/tools/measure_costs.py [--at-once 4] [study ...]

Each study runs with its default settings, and then with one setting changed at a time: twice as much of a number, or
another choice. The ratios go to ``propagon_worker/costs.json``. Runs that a changed setting makes impossible are left out.
Takes about an hour on four cores; run it again when a study changes a lot."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "worker" / "propagon_worker" / "costs.json"
CHILD = """
import json, resource, sys, time
from propagon import backend
from propagon_desktop.studies import catalog, pool
key, values = json.loads(sys.argv[1])
used, spent, inner = [0], [0.0], pool.Context.map
make = backend.Backend.asarray
def asarray(self, *a, **k):
    used[0] += 1
    return make(self, *a, **k)
backend.Backend.asarray = asarray
def timed(self, *a, **k):
    t = time.perf_counter()
    try:
        return inner(self, *a, **k)
    finally:
        spent[0] += time.perf_counter() - t
pool.Context.map = timed
catalog()
empty = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
t = time.perf_counter()
pool.run(key, values, cores=1)
s = time.perf_counter() - t
print(json.dumps(dict(s=s, mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, empty=empty, shared=spent[0] / s, gpu=used[0])))
"""
ONE = {n: "1" for n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")}


def measure(key, values, limit):
    try:
        p = subprocess.run([sys.executable, "-c", CHILD, json.dumps([key, values])], env={**os.environ, **ONE}, capture_output=True, text=True, timeout=limit)
        return json.loads(p.stdout.splitlines()[-1]) if p.returncode == 0 else None
    except subprocess.TimeoutExpired:
        return dict(s=float(limit), mb=0, empty=0, shared=0, gpu=0, late=True)


def median(runs):
    """The run with the time in the middle."""
    return sorted(runs, key=lambda r: r["s"])[len(runs) // 2] if runs else None


def again(base, key, values, limit):
    """Short runs are measured three times: a moment of other work on the computer is a large part of them."""
    return median([r for r in (measure(key, values, limit) for _ in range(3 if base["s"] < 8 else 1)) if r])


def variants(field, slow):
    """(name, value, factor) of the changed settings of a field."""
    from propagon_desktop.studies import parse_numbers
    k, v = field["key"], field["value"]
    if k == "seed":
        return []
    if field["type"] == "choice":
        return [(k, o[0], None) for o in field["options"] if o[0] != v]
    if field["type"] == "several":
        return [(k, v[:1], None)] if len(v) > 1 else []
    x = parse_numbers(v)
    if field["type"] == "numbers":
        return [(k, x[: max(1, len(x) // 2)], max(1, len(x) // 2) / len(x))] if len(x) > 1 else []
    f = 0.5 if slow else 2.0
    if x[0] * f > (field["max"] or 1e99) or x[0] * f < (field["min"] if field["min"] is not None else -1e99):
        f = 1 / f
    y = x[0] * f
    if field["integer"]:
        y = round(y)
    return [(k, y, y / x[0])] if x[0] and y != x[0] and (field["max"] is None or y <= field["max"]) and (field["min"] is None or y >= field["min"]) else []


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("study", nargs="*")
    ap.add_argument("--at-once", type=int, default=4)
    ap.add_argument("--limit", type=float, default=240, help="seconds for one run")
    a = ap.parse_args()
    from propagon_desktop.studies import catalog
    costs = json.loads(OUT.read_text()) if OUT.exists() else {}
    costs.setdefault("studies", {})

    def save():
        OUT.write_text(json.dumps(costs, indent=1) + "\n")
    studies = [s for k, s in catalog().items() if not a.study or k in a.study]
    t0 = time.time()
    with ThreadPoolExecutor(a.at_once) as pool:
        # as many at the same time as later, because runs that share a computer slow each other down
        times = -(-a.at_once // max(1, len(studies)))
        list(pool.map(lambda s: measure(s.key, {}, 900), studies))          # the first one also reads and compiles the programs
        several = list(pool.map(lambda s: measure(s.key, {}, 900), [s for s in studies for _ in range(times)]))
        base = {s.key: median([r for r in several[i * times:(i + 1) * times] if r]) for i, s in enumerate(studies)}
        jobs = []
        for s in studies:
            b = base[s.key]
            if not b:
                print("no result:", s.key, file=sys.stderr)
                continue
            costs["studies"][s.key] = dict(seconds=round(b["s"], 2), mb=round(b["mb"]), empty=round(b["empty"]), shared=round(b["shared"], 2), gpu=b["gpu"] > 50, fields={})
            jobs += [(s, *v) for f in s.fields for v in variants(f, b["s"] > 6)]
        print(f"{len(base)} studies, {sum(b['s'] for b in base.values() if b):.0f} s in total; {len(jobs)} changed settings", file=sys.stderr, flush=True)
        last = None
        for (s, k, v, factor), r in zip(jobs, pool.map(lambda j: again(base[j[0].key], j[0].key, {j[1]: j[2]}, a.limit), jobs)):
            if last not in (None, s.key):                       # a long run that is stopped keeps the finished studies
                save()
                print(f"{last}: done after {(time.time() - t0) / 60:.0f} min", file=sys.stderr, flush=True)
            last = s.key
            if not r:
                continue
            b, fields = base[s.key], costs["studies"][s.key]["fields"]
            t = r["s"] / b["s"]
            m = max(1.0, r["mb"] - r["empty"]) / max(1.0, b["mb"] - b["empty"]) if not r.get("late") else 1.0
            if factor is None:
                fields.setdefault(k, {})[json.dumps(v) if isinstance(v, list) else str(v)] = [round(t, 2), round(m, 2)]
            else:
                fields[k] = [factor, round(t, 3), round(m, 3)]
    costs["measured"] = dict(cpu=next((x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), "?"), minutes=round((time.time() - t0) / 60))
    save()
    print(f"written to {OUT} after {(time.time() - t0) / 60:.0f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
