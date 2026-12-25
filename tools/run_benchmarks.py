"""Run the reference methods and write propagon/benchmarks/data/leaderboard_v2.json.

    python tools/run_benchmarks.py [--task T ...] [--method M ...] [--part FILE]   # run, write entries to FILE
    python tools/run_benchmarks.py --merge FILE [FILE ...]                         # join part files

Entries of other methods and other people in the leaderboard are kept. Use --part to run
several tasks side by side.
"""
import argparse
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from propagon import benchmarks as bench                                      # noqa: E402

warnings.simplefilter("ignore")
BOARD = Path(__file__).parents[1] / "propagon/benchmarks/data/leaderboard_v2.json"
CODE = "https://github.com/propagon/propagon/blob/main/propagon/benchmarks/reference.py"
DATA = {"network-real": "the benchmark's train split", "network-generated": "1,240 generated cities",
        "network-any-speed": "the benchmark's train split and as many random sums of waves"}


def merge(entries):
    doc = json.loads(BOARD.read_text())
    new = {(e["task"], e["method"]): e for e in entries}
    keep = [e for e in doc["entries"] if (e["task"], e["method"]) not in new]
    order = {t.name: k for k, t in enumerate(bench.tasks())}
    doc["entries"] = sorted(keep + list(new.values()), key=lambda e: (order[e["task"]], e["method"]))
    BOARD.write_text(json.dumps(doc, indent=1) + "\n")
    print(BOARD, len(doc["entries"]), "entries")


ap = argparse.ArgumentParser()
ap.add_argument("--task", action="append")
ap.add_argument("--method", action="append")
ap.add_argument("--part")
ap.add_argument("--merge", nargs="+")
a = ap.parse_args()
if a.merge:
    merge([e for f in a.merge for e in json.loads(Path(f).read_text())])
else:
    out = []
    for t in bench.tasks():
        if a.task and t.name not in a.task:
            continue
        for m, info in bench.baselines(t.name).items():
            if a.method and m not in a.method:
                continue
            t0 = time.time()
            pred = {sp: bench.run_baseline(t.name, m, sp) for sp in ("test", "shift")}
            data = DATA.get(m, "the benchmark's train split" if info["trained"] or m == "network" else "none")
            e = bench.entry(t.name, m, pred, title=info["title"], by="Propagon", code=CODE, training_data=data)
            out.append(e)
            print(f"{t.name} {m}: test {e['results']['test'][t.primary]}, shift {e['results']['shift'][t.primary]} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    if a.part:
        Path(a.part).write_text(json.dumps(out))
    else:
        merge(out)
