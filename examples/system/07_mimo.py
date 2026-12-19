"""Propagon System 2.0, module 2: multi-user MIMO, massive MIMO and cell-free.

Part 1 rebuilds the IMT-2020 spectral efficiency evaluation of 3GPP (TR 37.910
Annex B.4.1, eMBB, channel model B, TDD 20 MHz at 30 kHz, DDDSU): average
spectral efficiency per TRxP and 5th percentile user spectral efficiency in
Indoor Hotspot (32 TxRUs), Dense Urban (32 and 64 TxRUs) and Rural A/B/C, with
SRS-based multi-user MIMO of up to 12 layers, against the lowest and highest
company of the 3GPP workbooks. Three SRS assumptions: noise-limited sounding
(no other UE's SRS in the estimates), the SRS of the cells of other sites on
the same resources (co-sited cells on different combs or cyclic shifts), and
the SRS of every other cell on the same resources.

Part 2 reproduces the running example of E. Bjornson, O. T. Demir and
L. Sanguinetti, "Foundations of User-Centric Cell-Free Massive MIMO" (2021):
1 km x 1 km with wrap-around, 40 UEs, 10 pilots, L = 100 APs with 4 antennas or
L = 400 with 1 antenna on a square grid, Gaussian local scattering (15 deg):
uplink and downlink spectral efficiency of the centralized and distributed
operation, and the 90 % likely uplink SE of the distributed operation against
small cells (the book: around 24 % higher with L = 100, 86 % with L = 400).

    python examples/system/07_mimo.py                  # everything (~45 minutes)
    python examples/system/07_mimo.py --quick          # a smaller run (~3 minutes)
    python examples/system/07_mimo.py --part cellfree  # only part 2 (updates the report)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from propagon.system.cellfree import CellFreeEvaluation, cellfree_network
from propagon.system.imt2020_se import SE_CASES, evaluate_se

quick = "--quick" in sys.argv
part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "all"
out = Path(__file__).resolve().parents[2] / "docs" / "system-mimo.json"
report = {}
report["source"] = ("TR 37.910 V19.0.0 Annex B.4.1 workbooks; Bjornson, Demir, Sanguinetti, "
                    "Foundations of User-Centric Cell-Free Massive MIMO (2021), Section 5.3")

# Part 1: IMT-2020 spectral efficiency with multi-user MIMO
if part in ("all", "imt2020"):
    se_kw = dict(n_slots=60, warmup=40) if quick else dict(n_slots=300, warmup=100)
    cases = ("InH-A-12-32T", "Rural-A-8T") if quick else tuple(SE_CASES)
    rows = []
    print("== IMT-2020 spectral efficiency (TR 37.910 Annex B.4.1), DL, SRS-based MU-MIMO ==")
    print(f"{'case':18s} {'SRS':>12s} {'avg SE':>7s} {'companies':>14s} {'5 % SE':>7s} {'companies':>14s} "
          f"{'layers':>6s} {'OH %':>5s} {'s':>5s}")
    for case in cases:
        for srs in ("none", "other-sites", "all"):
            t0 = time.time()
            r = evaluate_se(case, seed=1, srs_interference=srs, **se_kw)
            s = r.summary()
            s.update(srs_interference=srs, seconds=round(time.time() - t0, 1))
            rows.append(s)
            ok = s["within_range"]
            print(f"{case:18s} {srs:>12s} {s['avg_se']:7.2f} {s['ref_avg_range'][0]:6.2f}..{s['ref_avg_range'][1]:<6.2f}"
                  f"{'*' if ok['avg'] else ' '} {s['p5_se']:7.3f} {s['ref_p5_range'][0]:6.3f}..{s['ref_p5_range'][1]:<6.3f}"
                  f"{'*' if ok['p5'] else ' '} {s.get('mean_layers', float('nan')):6.1f} {s['overhead_percent']:5.1f} "
                  f"{s['seconds']:5.0f}", flush=True)
    print("(* within the company range)\n")
    report["imt2020"] = dict(settings=dict(seed=1, drops=1, ues_per_trxp=10, **se_kw), rows=rows)

# Part 2: user-centric cell-free massive MIMO
if part in ("all", "cellfree"):
    setups, n_real = (3, 100) if quick else (30, 200)
    cf = {}
    print("== Cell-free massive MIMO, the book's running example (40 UEs, tau_p = 10, grid APs) ==")
    for L, N in ((100, 4), (400, 1)):
        acc = {k: [] for k in ("UL centralized P-MMSE", "UL centralized MR", "UL distributed LP-MMSE n-opt LSFD",
                               "UL distributed LP-MMSE opt LSFD", "UL distributed MR opt LSFD", "UL small cells",
                               "DL centralized P-MMSE", "DL distributed LP-MMSE", "DL distributed MR")}
        serving, mr_gap = [], []
        t0 = time.time()
        for s in range(setups):
            net = cellfree_network(n_ap=L, n_ant=N, n_ue=40, ap_layout="grid", seed=100 + s)
            ev = CellFreeEvaluation(net, n_real=n_real, seed=200 + s)
            serving.append(net.info["mean_serving_aps"])
            acc["UL centralized P-MMSE"].append(ev.uplink("P-MMSE"))
            acc["UL centralized MR"].append(ev.uplink("MR"))
            acc["UL distributed LP-MMSE n-opt LSFD"].append(ev.uplink("LP-MMSE", distributed=True, lsfd="n-opt"))
            acc["UL distributed LP-MMSE opt LSFD"].append(ev.uplink("LP-MMSE", distributed=True))
            mr = ev.uplink("MR", distributed=True)
            acc["UL distributed MR opt LSFD"].append(mr)
            mr_gap.append(np.abs(mr - ev.closed_form_mr("ul")))
            acc["UL small cells"].append(ev.cellular_uplink())
            acc["DL centralized P-MMSE"].append(ev.downlink("P-MMSE"))
            acc["DL distributed LP-MMSE"].append(ev.downlink("LP-MMSE", distributed=True))
            acc["DL distributed MR"].append(ev.downlink("MR", distributed=True))
        key = f"L={L}, N={N}"
        stats = {}
        print(f"-- {key}: {setups} setups x 40 UEs, {n_real} channel realizations, "
              f"{np.mean(serving):.1f} serving APs per UE ({time.time() - t0:.0f} s)")
        for name, v in acc.items():
            v = np.concatenate(v)
            stats[name] = dict(mean=float(v.mean()), median=float(np.median(v)), p10=float(np.percentile(v, 10)))
            print(f"   {name:36s} mean {v.mean():6.2f}  median {np.median(v):6.2f}  90 % likely "
                  f"{np.percentile(v, 10):5.2f} bit/s/Hz")
        gain = stats["UL distributed LP-MMSE n-opt LSFD"]["p10"] / stats["UL small cells"]["p10"] - 1
        book = {100: 24, 400: 86}[L]
        print(f"   90 % likely UL SE, distributed (LP-MMSE, n-opt LSFD) over small cells: {100 * gain:+.0f} % "
              f"(book: around +{book} %)")
        gap = np.concatenate(mr_gap)
        print(f"   distributed MR, Monte Carlo against the closed form (Corollary 5.6): mean difference "
              f"{gap.mean():.3f}, largest {gap.max():.3f} bit/s/Hz\n")
        cf[key] = dict(setups=setups, n_real=n_real, mean_serving_aps=float(np.mean(serving)), se=stats,
                       p10_gain_distributed_over_small_cells_percent=100 * gain, book_percent=book,
                       mr_closed_form_mean_abs_diff=float(gap.mean()), mr_closed_form_max_diff=float(gap.max()))
    report["cellfree"] = cf

if not quick:
    if part != "all" and out.exists():                 # keep the other part (read now: parts may run in parallel)
        report = dict(json.loads(out.read_text()), **report)
    out.write_text(json.dumps(report, indent=1, default=float))
    print(f"wrote {out}")
