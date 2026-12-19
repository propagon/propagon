"""Propagon System 2.1 (System 3.0, module 1): AI beam management.

Rebuilds the beam prediction use cases of 3GPP TR 38.843 (Study on AI/ML
for NR air interface) on the report's own system-level setup (UMa, 32 Tx
beams in Set A, L1-RSRP of every beam from the TR 38.901 channel) and puts
every result next to the companies' results in the report's workbooks:

* BM-Case1, spatial: the best of the 32 beams from the L1-RSRP of 8 or 4
  measured beams (Set B), 80 % indoor static users;
* BM-Case2, temporal: the best beam 80 ms ahead from the last 4
  measurements of all 32 beams (Set B = Set A) or of 8 beams, outdoor users
  at 30 km/h.

The model is a small NumPy MLP (two hidden layers of 256) trained with
Adam on softmax cross-entropy; the non-AI baseline is the best measured
beam of Set B (TR 38.843 "option 2").

    python examples/system/12_ai_ran.py             # full sizes (~15 minutes on 4 cores)
    python examples/system/12_ai_ran.py --quick     # small sizes (~2 minutes)
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from propagon.system import ai_ran as A                        # noqa: E402

quick = "--quick" in sys.argv
jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
out = Path(__file__).resolve().parents[2] / "docs" / "system-ai-ran.json"


def entry(res, rows):
    s = res.summary()
    s["compare"] = rows
    for r in rows:
        print(f"  {r['kpi']:20s} {r['value']:7.2f}  companies {r['min']}..{r['max']} (median {r['median']}, "
              f"n={r['n']})  {'in' if r['within'] else 'OUT'}")
    return s


def main():
    t0 = time.time()
    n_tr, n_te = (3000, 1000) if quick else (20000, 5000)
    u_tr, u_te = (600, 200) if quick else (4000, 1000)
    results = []
    # one set of drops for both Set B sizes (only the measured beams change)
    seeds = [1000 + i for i in range(-(-(n_tr + n_te) // 2500))]
    R = A._datasets(min(2500, n_tr + n_te), seeds, "spatial", jobs)
    data = (R[:n_tr], R[n_tr:n_tr + n_te])
    print(f"BM-Case1 data {R.shape} ({time.time() - t0:.0f} s)")
    for sb in (8, 4):
        res, _ = A.bm_case1(set_b=sb, data=data)
        print(f"BM-Case1 Set B {sb}: ({time.time() - t0:.0f} s)")
        results.append(entry(res, A.compare_38843(res)))
    for sb in (32, 8):
        res, _ = A.bm_case2(n_train_ue=u_tr, n_test_ue=u_te, set_b=sb, processes=jobs)
        print(f"BM-Case2 Set B {sb}: ({time.time() - t0:.0f} s)")
        results.append(entry(res, A.compare_38843(res)))
    n_in = sum(r["within"] for e in results for r in e["compare"] if r["n"])
    n_all = sum(1 for e in results for r in e["compare"] if r["n"])
    print(f"{n_in} of {n_all} values inside the companies' range")
    doc = dict(source="3GPP TR 38.843 V19.0.0 clause 6.3 and the BM-Case1 / BM-Case2 evaluation workbooks "
                      "(Tx beam, basic)",
               setup=dict(set_a=32, scenario="UMa, TR 38.843 Table 6.3.1-1", quantize_db=1.0,
                          model="MLP 2 x 256, Adam, cross-entropy", quick=quick),
               results=results, within=n_in, n=n_all, seconds=round(time.time() - t0, 1))
    out.write_text(json.dumps(doc, indent=1))
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
