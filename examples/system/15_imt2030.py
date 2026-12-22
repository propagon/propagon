"""Propagon System 3.0.0 (System 3.0, module 4): an IMT-2030 (6G)
scorecard.

The requirements are those of 3GPP TR 38.914 V20.1.0 (taken from the ITU-R
draft report on IMT-2030 technical performance requirements). Propagon
evaluates the ones its System modules can:

1. Average and 5th percentile user spectral efficiency (downlink, full
   buffer, multi-user MIMO from SRS), with the IMT-2020 method of System 1.2
   on the TR 38.914 layouts with 6G carriers and 128-port arrays
   (propagon.system.imt2030.IMT2030_CASES), next to the NR IMT-2020 cases
   of System 1.2 (docs/system-mimo.json); from them the 5th percentile user
   data rate and the area traffic capacity with the aggregated bandwidth.
2. Peak spectral efficiency and data rate by the TS 38.306 formula, with
   NR's largest configuration and what 6G must add.
3. Sensing: the TR 38.765 drone sensing results of System 2.0
   (docs/system-sensing.json) against the IMT-2030 urban macro sensing
   requirements.
4. Energy: relative energy consumption at zero and low loads against full
   load (TR 38.864 power model, System 2.1 runs in docs/system-energy.json).

    python examples/system/15_imt2030.py            # about 25 minutes on one core, 10 GB of memory
    python examples/system/15_imt2030.py --quick    # about 3 minutes
"""
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np                                             # noqa: E402

from propagon.system import imt2030                           # noqa: E402
from propagon.system.energy import PowerModel                 # noqa: E402

# Settings: --quick runs a shorter version
quick = "--quick" in sys.argv
root = Path(__file__).resolve().parents[2] / "docs"
out = root / "system-imt2030.json"
SLOTS, WARM = (60, 30) if quick else (300, 100)
CASES = list(imt2030.IMT2030_CASES)
WORKERS = int(os.environ.get("PROPAGON_WORKERS", "1"))       # the 128-port cases need about 8 GB each


def run(name):
    t = time.time()
    r = imt2030.evaluate_imt2030(name, drops=1, n_slots=SLOTS, warmup=WARM, seed=1)
    return name, dict(avg=r.avg, p5=r.p5, users=int(r.n_ues), mean_layers=r.info["mean_layers"],
                      mean_users=r.info["mean_users"], initial_bler=r.info["initial_bler"],
                      overhead=r.overhead, n_txru=r.info["n_txru"], seconds=round(time.time() - t, 1),
                      cdf=dict(zip(("x", "y"), (np.round(np.percentile(r.user_se, np.arange(0, 101, 2)), 4).tolist(),
                                               (np.arange(0, 101, 2) / 100).tolist()))))


# The 6G cases, each in a fresh process
t0 = time.time()
# finished cases are kept in a cache, so an interrupted run resumes; every case runs in a fresh
# process (the 128-port cases need about 8 GB each, and a reused process keeps its heap)
cache = Path(os.environ.get("PROPAGON_CACHE", "/tmp")) / f"propagon_imt2030_{SLOTS}_{WARM}.json"
se = json.loads(cache.read_text()) if cache.exists() else {}
todo = [c for c in CASES if c not in se]
fork = multiprocessing.get_context("fork")
for i in range(0, len(todo), WORKERS):
    with ProcessPoolExecutor(WORKERS, mp_context=fork) as ex:
        for name, v in ex.map(run, todo[i:i + WORKERS]):
            se[name] = v
            cache.write_text(json.dumps(se))
se = {c: se[c] for c in CASES}
for name, v in se.items():
    print(f"{name:22s} avg {v['avg']:6.2f} bit/s/Hz/TRxP  5 % {v['p5']:.3f} bit/s/Hz  layers {v['mean_layers']}"
          f"  [{v['seconds']:.0f} s]", flush=True)

# NR IMT-2020 cases of System 1.2 (noise-limited SRS, as there) for reference
nr = {}
mimo = json.loads((root / "system-mimo.json").read_text())["imt2020"]["rows"]
for r in mimo:
    if r.get("srs_interference") == "none":
        nr[r["case"]] = dict(avg=r["avg_se"], p5=r["p5_se"])

peak = {"DL": dict(imt2030.peak_rate(8, 10, 100e6, 30e3, "DL"), label="NR maximum: 8 layers, 1024QAM"),
        "UL": dict(imt2030.peak_rate(4, 8, 100e6, 30e3, "UL"), label="NR maximum: 4 layers, 256QAM")}
peak_6g = {"DL": dict(imt2030.peak_rate(12, 10, 100e6, 30e3, "DL"), label="12 layers, 1024QAM"),
           "UL": dict(imt2030.peak_rate(4, 10, 100e6, 30e3, "UL"), label="4 layers, 1024QAM")}

sens = json.loads((root / "system-sensing.json").read_text())["runs"]
sensing = {k: dict(imt2030.sensing_check(sens[k]["summary"]), case=sens[k]["label"])
           for k in ("b1-single", "b1-multiple", "b2-single", "b2-multiple")}

en = json.loads((root / "system-energy.json").read_text())["runs"]
pm = PowerModel(category=1)
dl, ul, gp = 3 * 14 + 10, 2 + 14, 2                             # DDDSU, S = 10D:2G:2U symbols per 5 slots
p_full = float((dl * pm.p_dl() + ul * pm.p_ul() + gp * pm.p["micro_sleep"]) / (dl + ul + gp))
loads = {f"{k} load (RU {100 * en[f'{k}|64|0.0']['cat1']['ru']:.1f} %)": en[f"{k}|64|0.0"]["cat1"]["mean_power"]
         for k in ("zero", "very_low", "low", "light")}
energy = imt2030.relative_energy(loads, p_full)

rows = imt2030.scorecard(se={k: v for k, v in se.items()}, peak=peak, sensing=sensing["b1-multiple"], energy=energy)
rows += [dict(r, case=r["case"] + " (6G candidate)") for r in imt2030.scorecard(peak=peak_6g)]
rows_nr = imt2030.scorecard(se={k: v for k, v in nr.items() if k.split("-")[0] in imt2030.SCENARIO_NAMES})
res = dict(source="3GPP TR 38.914 V20.1.0 clause 5.1 (IMT-2030 requirements), TS 38.306 V19.5.0 clause 4.1.2",
           quick=quick, settings=dict(n_slots=SLOTS, warmup=WARM, drops=1, seed=1, simulated_bandwidth_mhz=20),
           cases={k: {kk: (vv if not isinstance(vv, tuple) else list(vv)) for kk, vv in imt2030.IMT2030_CASES[k].items()
                      if kk in ("fc", "bs", "txru", "ue", "max_layers", "power_dbm", "agg_bandwidth", "scenario")}
                  for k in CASES},
           se=se, nr_imt2020=nr, peak=peak, peak_6g=peak_6g, sensing=sensing, energy=dict(p_full=p_full, loads=loads,
                                                                                         relative=energy),
           scorecard=rows, scorecard_nr=rows_nr, seconds=round(time.time() - t0, 1))
print("\nIMT-2030 scorecard (TR 38.914):")
for r in rows:
    m = "-" if r["met"] is None else ("met" if r["met"] else "NOT met")
    print(f"  {r['kpi'][:62]:62s} {r['scenario'][:14]:14s} req {str(r['requirement']):>8s}  "
          f"Propagon {r['value']:>9}  {m}   {r['case'][:40]}")
print("\nNR IMT-2020 cases (System 1.2) against the IMT-2030 spectral efficiencies:")
for r in rows_nr:
    print(f"  {r['case']:18s} {r['kpi'][:50]:50s} req {r['requirement']}  NR {r['value']}  "
          f"{'met' if r['met'] else 'NOT met'}")
if not quick:
    out.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", out)
