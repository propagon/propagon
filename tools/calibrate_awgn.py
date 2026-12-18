"""AWGN reference curves of every MCS and CQI entry, for link adaptation (Link 1.3).

For each (modulation, code rate) of the PDSCH MCS Tables 5.1.3.1-1 to -4 and the CQI Tables
5.2.2.1-2 to -5 of TS 38.214 V19.5.0, simulate one transport block per slot on the CSI
reference resource (52 PRBs, 12 symbols of which 3 DM-RS, one layer; TS 38.214 5.2.2.5) over
AWGN with Propagon Link's DL-SCH chain (TS 38.212 7.2, rv 0), max-log demapping and belief
propagation (20 iterations), and record the BLER around 10 % and the SNR at 10 %.

    python tools/calibrate_awgn.py propagon/link/data/link_awgn.json [--workers 4]
"""
import argparse
import json
import os
import sys
import time
from fractions import Fraction
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from propagon.link import adaptation as A
from propagon.link.sch import mcs_table

N_PRB = 52


def entries():
    pairs = set()
    for t in ("qam64", "qam256", "qam64LowSE", "qam1024"):
        for _, qm, r, _ in mcs_table(t):
            pairs.add((qm, Fraction(r).limit_denominator(2048)))
    for t in A.CQI_TABLES:
        for _, qm, r, _ in A.cqi_table(t)[1:]:
            pairs.add((qm, r))
    return sorted(pairs)


def one(job):
    i, (qm, r) = job
    t0 = time.time()
    f = A.calibrate_awgn(qm, r, A.reference_resource(N_PRB), rng=[7, i])
    f["seconds"] = round(time.time() - t0, 1)
    print(f"{qm:2d} {float(r * 1024):7.1f}  {f['threshold_db']:7.3f} dB  {f['seconds']:6.1f} s", flush=True)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = list(enumerate(entries()))
    print(len(jobs), "entries", flush=True)
    with Pool(a.workers) as p:
        res = p.map(one, jobs, chunksize=1)
    ref = A.reference_resource(N_PRB)
    data = {"source": "Propagon Link 1.3.0 AWGN simulation (tools/calibrate_awgn.py)",
            "reference_resource": {"n_prb": ref.n_prb, "dmrs_symbols": ref.dmrs_symbols, "symbols": ref.symbols,
                                   "layers": ref.layers, "n_re": ref.n_re},
            "receiver": {"demapper": "maxlog", "decoder": "bp", "max_iter": 20, "rv": 0},
            "target": 0.1,
            "entries": [{k: f[k] for k in ("qm", "rate1024", "tbs", "G", "C", "threshold_db", "mi_db",
                                            "snr_db", "bler", "blocks", "seconds")} for f in res]}
    with open(a.out, "w") as fh:
        json.dump(data, fh, indent=None, separators=(",", ":"))
        fh.write("\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
