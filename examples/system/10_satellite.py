"""Propagon System 2.0, module 4, part 2: single-satellite multi-beam downlink.

Rebuilds the system-level throughput evaluation of TR 38.821 Sec. 6.1.1.3:
one satellite with 19 beams (plus the wrap tiers of the calibration), 10
users per beam, FTP model 3 (0.5 Mbyte files) at about 20 % and 50 %
resource utilization, proportional-fair scheduling, TR 38.811 rural LOS
probability, HARQ with RTT / T_slot processes, for the eight study cases of
Table 6.1.1.3-1 (GEO Ka, LEO-600 Ka, LEO-600 S and LEO-1200 S, each with
frequency reuse 1 and 3). Each run is done with load-dependent interference
(the Propagon default) and with every beam always on; served throughput
(5/50/95 %) is printed next to Huawei's values (Table 6.1.1.3-1). Nomor's
case 14 (Table 6.1.1.3-2: 16 HARQ processes, 16 ms one-way delay) and three
variants of case 9 (all users LOS, no fast fading, 16 HARQ processes)
follow.

    python examples/system/10_satellite.py              # all runs (~12 minutes on 4 cores)
    python examples/system/10_satellite.py --quick      # 20,000 slots per run (~3 minutes)
    python examples/system/10_satellite.py --jobs 2     # parallel processes (default 4)
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")           # one BLAS thread per process

from propagon.system import satellite as SAT                  # noqa: E402

quick = "--quick" in sys.argv
jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
out = Path(__file__).resolve().parents[2] / "docs" / "system-satellite.json"
N_SLOTS = 20_000 if quick else 80_000
NAMES = {1: "GEO Ka, FRF 1", 2: "GEO Ka, FRF 3", 6: "LEO-600 Ka, FRF 1", 7: "LEO-600 Ka, FRF 3",
         9: "LEO-600 S, FRF 1", 10: "LEO-600 S, FRF 3", 14: "LEO-1200 S, FRF 1", 15: "LEO-1200 S, FRF 3"}

# 1. The study cases at 20 % and 50 % resource use
RUNS = {}
for case in SAT.STUDY_CASES:
    for ru in (0.2, 0.5):
        for mode in ("load", "full"):
            RUNS[f"c{case}-ru{int(ru * 100)}-{mode}"] = (
                f"Case {case} ({NAMES[case]}), RU {int(ru * 100)} %, {mode} interference", "huawei",
                dict(case=case, resource_utilization=ru, interference=mode))
for mode in ("load", "full"):
    RUNS[f"nomor-c14-{mode}"] = (f"Case 14 as Nomor (16 HARQ processes, 32 ms round trip), {mode} interference",
                                 "nomor", dict(case=14, resource_utilization=0.2, interference=mode,
                                               harq_processes=16, rtt_ms=32.0))
VARIANTS = {
    "c9-los": ("Case 9, RU 20 %: every user LOS (clear sky)", dict(los="los")),
    "c9-nofading": ("Case 9, RU 20 %: no fast fading", dict(fading=False)),
    "c9-harq16": ("Case 9, RU 20 %: 16 HARQ processes", dict(harq_processes=16)),
}
for key, (label, kw) in VARIANTS.items():
    RUNS[key] = (label, None, dict(case=9, resource_utilization=0.2, interference="load", **kw))


def one(key):
    label, source, kw = RUNS[key]
    t0 = time.time()
    sim = SAT.SatelliteSimulation(SAT.SatelliteConfig(n_slots=N_SLOTS, **kw), seed=1)
    r = sim.run()
    cfg = asdict(r.config)
    return key, dict(label=label, source=source, config=cfg, summary=r.summary(),
                     compare=SAT.compare_38821_sls(r, source) if source else None,
                     seconds=round(time.time() - t0, 1))


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if hasattr(x, "item"):
        return _clean(x.item())
    return x


def main():
    t0 = time.time()
    keys = list(RUNS)
    with mp.Pool(jobs) as pool:
        res = dict(pool.imap_unordered(one, keys))
    within = {"load": [0, 0], "full": [0, 0]}
    for key in keys:
        d = res[key]
        s, c = d["summary"], d["compare"]
        print(f"{d['label']}  (RU {100 * s['ru']:.1f} %, {d['seconds']:.0f} s)")
        print(f"  served 5/50/95 %   {s['served_mbps']} Mbit/s   per-file UPT {s['ue_upt_mbps']} Mbit/s")
        print(f"  first BLER {100 * s['first_bler']:.1f} %, used-resource SE {s['se_used']:.3f} bit/s/Hz, "
              f"geometry SINR {s['geometry_sinr_db']} dB")
        if c:
            print(f"  {c['source']:7s}  {c['reference']}   ratio {c['ratio']}")
            if c["source"] == "huawei":
                m = d["config"]["interference"]
                within[m][1] += 3
                within[m][0] += sum(1 for x in c["ratio"] if x is not None and 2 / 3 <= x <= 1.5)
    for m, (k, n) in within.items():
        print(f"{m} interference: {k} of {n} Huawei values within a factor of 1.5")
    doc = dict(source="TR 38.821 V16.2.0 Sec. 6.1.1.3 (Tables 6.1.1.3-1/-2)", n_slots=N_SLOTS,
               runs={k: res[k] for k in keys}, within_factor_1_5=within,
               seconds=round(time.time() - t0, 1))
    out.write_text(json.dumps(_clean(doc), indent=1), encoding="utf-8")
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
