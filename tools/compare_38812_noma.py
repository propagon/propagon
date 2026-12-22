"""Propagon Link's uplink NOMA against the 3GPP companies' results of TR 38.812 (cases 1 to 5, ideal estimation).

Runs :func:`propagon.link.noma.run_uplink_noma` with chirp WBE sequences of spreading factor 1, 2 and 4 around each
case's median and writes ``docs/link-noma-compare.json`` (about ten minutes on four cores).

    python tools/compare_38812_noma.py [slots]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from propagon.link import noma  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "link-noma-compare.json")


def job(a):
    case, users, sf, slots = a
    c = noma.noma_cases()[case]
    ref = noma.company_results(case, users)
    if c.tbs + 16 > 0.93 * 2 * 12 * 72 / sf:
        return None
    snr = np.round(ref["median"] + np.arange(-2, 4.1, 1.0), 2)
    r = noma.run_uplink_noma(users, c.tbs, snr, "none" if sf == 1 else "chirp", sf, model=c.model, delay_spread=c.delay_spread,
                             n_rx=c.n_rx, n_prb=c.n_prb, fc=c.fc, n_slots=slots, rng=[case, users])
    return {"case": case, "users": users, "sf": sf, "code_rate": round(r.code_rate, 3), "snr_db": snr.tolist(),
            "bler": np.round(r.bler, 5).tolist(), "blocks": int(r.n_blocks[0]),
            "required_snr_db": None if r.snr_at_10pct is None else round(r.snr_at_10pct, 2),
            "companies": {k: round(ref[k], 2) for k in ("low", "median", "high")}, "n_companies": len(ref["required_snr_db"])}


if __name__ == "__main__":
    slots = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    jobs = [(c.number, u, sf, slots) for c in noma.noma_cases().values() for u in c.n_users for sf in (1, 2, 4)]
    jobs.sort(key=lambda j: -j[1])
    with ProcessPoolExecutor(min(4, os.cpu_count())) as ex:
        res = [r for r in ex.map(job, jobs) if r]
    res.sort(key=lambda r: (r["case"], r["users"], r["sf"]))
    with open(OUT, "w") as f:
        json.dump({"source": "3GPP TR 38.812 V16.0.0, clause 8.2.1 spreadsheet, ideal channel estimation", "slots": slots,
                   "results": res}, f, indent=1)
    for r in res:
        print(r["case"], r["users"], "SF", r["sf"], "rate", r["code_rate"], "ours", r["required_snr_db"], "companies", r["companies"])
