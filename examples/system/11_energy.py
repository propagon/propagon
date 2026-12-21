"""Propagon System 2.1 (System 3.0, module 1): network energy savings.

Rebuilds the system-level evaluation of 3GPP TR 38.864 (Study on network
energy savings for NR) in reference configuration Set 1: urban macro at
4 GHz, 21 cells with wrap-around, 10 users per cell with downlink FTP
model 3 traffic (0.5 Mbyte files), 100 MHz at 30 kHz, DDDSU, 64 TxRUs at
55 dBm, and the BS power model of clause 5.1 (Categories 1 and 2). Every
company result of the static techniques that the report tabulates for Set 1
is put next to Propagon's value for the same configuration and load:

* A-1 common signals: longer SSB / SIB1 / RACH periodicity (Table
  6.1.1.2-3) and fewer SSBs (Samsung, Table 6.1.1.2-2), at zero load and
  at 2, 7.5, 24 and 42 % resource utilization;
* C-1 spatial elements: 48, 32, 16 or 8 of the 64 TxRUs (Table 6.3.1.2-1);
* D-1 transmit power: -1.25 to -18 dB (Table 6.4.1.2-1);

and a cell DTX pattern (A-4, not compared: the companies' baselines use
UE C-DRX, which Propagon does not model).

    python examples/system/11_energy.py             # 34 runs of 2 s (~25 minutes on 4 cores)
    python examples/system/11_energy.py --quick     # 0.4 s runs (~4 minutes)
    python examples/system/11_energy.py --jobs 2    # parallel processes (default 4)
"""
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")           # one BLAS thread per process

import numpy as np                                             # noqa: E402

from propagon.system import energy as E                        # noqa: E402

# Settings: --quick runs a shorter version
quick = "--quick" in sys.argv
jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
SLOTS = 800 if quick else 4000                                 # 0.4 s / 2 s of 0.5 ms slots
out = Path(__file__).resolve().parents[2] / "docs" / "system-energy.json"


def brief(run, cat=1):
    rep = E.energy(run["activity"], run["kinds"], E.PowerModel(category=cat))
    o = dict(load=run["load"], txru=run["txru"], offset_db=run["offset_db"], ru=round(run["ru"], 4))
    o.update(rep.summary())
    for k in ("upt_mean", "upt_p5", "upt_p50"):
        if k in run:
            o[k + "_mbps"] = round(run[k] / 1e6, 2)
    if "latency_mean" in run:
        o["latency_ms"] = round(run["latency_mean"] * 1e3, 2)
    return o


def main():
    t0 = time.time()
    cache = Path(f"/tmp/propagon_nes_{SLOTS}.pkl")
    if "--reuse" in sys.argv and cache.exists():
        ev = pickle.loads(cache.read_bytes())
    else:
        ev = E.evaluate_38864(n_slots=SLOTS, seed=1, processes=jobs)
        cache.write_bytes(pickle.dumps(ev))
    print(f"{len(ev.runs)} runs in {time.time() - t0:.0f} s")
    vals = E.case_values(ev)
    rows = E.compare_38864(vals)
    by = {}
    for r in rows:
        b = by.setdefault(r["technique"], dict(n=0, within=0, close=0, either=0, abs_diff=[]))
        b["n"] += 1
        b["within"] += r["within"]
        b["close"] += r["close"]
        b["either"] += r["within"] or r["close"]
        b["abs_diff"].append(abs(r["diff"]))
    summary = {k: dict(n=v["n"], within=v["within"], close=v["close"], either=v["either"], median_abs_diff=round(float(np.median(v["abs_diff"])), 4))
               for k, v in by.items()}
    for k, v in summary.items():
        print(f"{k:12s} {v['within']:3d} of {v['n']:3d} inside the companies' range, {v['close']:3d} close to the "
              f"company's value, {v['either']:3d} either, median |diff| "
              f"{100 * v['median_abs_diff']:.1f} points")
    runs = {f"{k[0]}|{k[1]}|{k[2]}": dict(cat1=brief(r, 1), cat2=brief(r, 2)) for k, r in ev.runs.items()}
    # power state shares of the baseline per load, both categories
    # cell DTX (A-4): every cell schedules 10 ms of every 20 ms, aligned; not compared
    dtx = {}
    for load in ("low", "light"):
        base = ev.run(load)
        pat = E.cell_dtx(21, cycle_ms=20.0, on_ms=10.0)
        r = E.nes_run(load, n_slots=SLOTS, seed=1, cell_active=pat)
        dtx[load] = dict(cycle_ms=20.0, on_ms=10.0, upt_loss=round(1 - r["upt_mean"] / base["upt_mean"], 4),
                         latency_ms=round(r["latency_mean"] * 1e3, 2),
                         latency_base_ms=round(base["latency_mean"] * 1e3, 2),
                         gain={c: round(E.saving(E.energy(r["activity"], r["kinds"], E.PowerModel(category=c)),
                                                 E.energy(base["activity"], base["kinds"],
                                                          E.PowerModel(category=c))), 4) for c in (1, 2)})
        print("cell DTX", load, dtx[load])
    res = dict(source="3GPP TR 38.864 V18.1.0 Tables 5.1-1 to 5.1-5, 6.1.1.2-2, 6.1.1.2-3, 6.3.1.2-1, "
                      "6.4.1.2-1, Annex A, Table B-1 (Set 1)",
               setup=dict(n_slots=SLOTS, seed=1, users_per_cell=10, cells=21, loads=E.NES_LOADS, target_ru=E.NES_RU,
                          traffic="downlink FTP model 3, 0.5 Mbyte", frame="DDDSU, S = 10D:2G:2U",
                          signals="8 SSBs (Case C) of 4 symbols on 20 RBs every 20 ms; PUCCH (2 symbols) in "
                                  "the U slot after downlink data", sleep="oracle (whole timeline known)"),
               summary=summary, rows=rows, runs=runs, cell_dtx=dtx, seconds=round(time.time() - t0, 1))
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
