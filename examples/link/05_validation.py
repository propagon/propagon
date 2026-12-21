"""Propagon Link against the PUSCH performance requirements of TS 38.104 (Link 1.0, module 5).

Every FR1 PUSCH fixed reference channel of TS 38.104 Annex A is recomputed (TBS, CRCs, code
blocks, bits per slot), then requirements of Tables 8.2.1.2-x are simulated: HARQ throughput
over the Annex G fading channels with LMMSE channel estimation from the DM-RS and MMSE
detection, and the SNR where the throughput reaches the required fraction is compared with the
requirement.

    python examples/link/05_validation.py                 # a few 1Tx cases, about a minute
    python examples/link/05_validation.py --full --out docs/link-validation.json   # the report
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from propagon.link import __version__ as LINK_VERSION
from propagon.link import conformance as C

# 1. Which TS 38.104 tables to check
FULL = ("8.2.1.2-1", "8.2.1.2-4", "8.2.1.2-8", "8.2.1.2-15", "8.2.1.2-16", "8.2.1.2-17", "8.2.1.2-18")


def clean(o):
    """JSON-safe: NaN and infinities (crossing outside the SNR range) become null."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def run(job):
    table, i, n_tb, seed = job
    req = C.pusch_requirements(table)[i]
    v = C.validate(req, n_tb=n_tb, rng=seed)
    return {"index": i, **v.as_dict()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="all rows of " + ", ".join(FULL))
    ap.add_argument("--tables", nargs="*", default=None)
    ap.add_argument("--n-tb", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    bad = [f.name for f in C.frcs() if any(x != y for k, (x, y) in C.check_frc(f).items()
                                            if not (f.notes and k in ("bits_per_slot", "re_per_slot")))]
    print(f"{len(C.frcs())} FRCs of TS 38.104 Annex A recomputed: {len(bad)} differ {bad}")

    tables = a.tables or (FULL if a.full else ("8.2.1.2-1",))
    n_tb = a.n_tb or (150 if a.full else 40)
    jobs = []
    for t in tables:
        for i, r in enumerate(C.pusch_requirements(t)):
            if r.frc_mismatch or (not a.full and not a.tables and (r.n_tx != 1 or r.n_rx != 2)):
                continue
            jobs.append((t, i, n_tb, 1000 + len(jobs)))
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for d in ex.map(run, jobs):
            q = d["requirement"]
            out.append(d)
            print(f"{q['table']:>11} {q['n_tx']}Tx {q['n_rx']}Rx {q['channel']:<12} {q['frc']:<12} "
                  f"{q['modulation']:>6} {q['code_rate_1024']:>6g}  required {q['snr_db']:6.1f} dB  "
                  f"simulated {d['simulated_snr_db']:6.2f} dB  margin {d['margin_db']:5.2f} dB  "
                  f"{'pass' if d['passed'] else 'FAIL'}", flush=True)
    m = np.array([d["margin_db"] for d in out])
    print(f"{len(out)} requirements, {sum(d['passed'] for d in out)} met; margin {np.nanmin(m):.1f} to "
          f"{np.nanmax(m):.1f} dB (median {np.nanmedian(m):.1f}); {time.time() - t0:.0f} s")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"source": "examples/link/05_validation.py", "spec": C.tables()["source"],
                       "link_version": LINK_VERSION,
                       "frcs": {"total": len(C.frcs()), "differ": bad}, "n_tb": n_tb, "tables": list(tables),
                       "receiver": "LMMSE channel estimation from the DM-RS, MMSE detection, LDPC belief "
                                   "propagation (20 iterations)",
                       "harq": {"max_transmissions": C.MAX_TRANSMISSIONS, "rv": list(C.RV_SEQUENCE),
                                "rtt_slots": 8},
                       "results": clean(out)}, f, indent=None, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    sys.exit(main())
