"""Propagon System 2.0, module 3: subband full duplex (SBFD) against legacy TDD.

Rebuilds the system-level evaluation of 3GPP TR 38.858 (Study on evolution of
NR duplex operation), SBFD deployment case 1 in urban macro at 4 GHz: 21
cells with wrap-around, 20 clustered UEs per cell that each have downlink and
uplink FTP model 3 traffic (0.5 / 0.125 Mbyte packets), 100 MHz at 30 kHz,
SU-MIMO with rank adaptation, the cross-link interference of Annex A.2 (gNB
self-interference, co-site and inter-site gNB-gNB CLI, UE-UE CLI). Legacy
TDD {DDDSU} and the same packets on SBFD Alt 2 {XXXXU} and Alt 4 {XXXXX}, at
the three loads of Table A.6-1 (legacy TDD Type-2 RU below 10 %, 20-40 %,
at least 50 %), and every gain next to the range of the companies' results in
the Annex B.2 workbook (packet option 2). A second part runs dynamic TDD
{DFFFU} at the medium load with the flexible slots decided by every cell
alone, by the cells of each site together or by the whole network (TR 38.858
clause 8.3.2 coordination), against legacy TDD.

    python examples/system/08_duplex.py                  # both parts (~45 min on 4 cores)
    python examples/system/08_duplex.py --part sbfd      # 9 SBFD runs of 8 s simulated time
    python examples/system/08_duplex.py --part dynamic   # 4 dynamic TDD runs of 2 s (~3 minutes)
    python examples/system/08_duplex.py --quick          # fewer users and slots (~5 minutes)
    python examples/system/08_duplex.py --jobs 2         # number of parallel processes (default 4)
"""
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")           # one BLAS thread per process

import numpy as np                                             # noqa: E402

from propagon.system import duplex_sim as DS                   # noqa: E402

# Settings: --quick runs a shorter version
quick = "--quick" in sys.argv
jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "all"
if part not in ("all", "sbfd", "dynamic"):
    sys.exit("--part must be sbfd, dynamic or all")
CASE = "UMa-FR1"
PER_CELL = 10 if quick else None                               # None: TR 38.858 baseline, 20 per cell
SLOTS = 3000 if quick else 16000                               # 1.5 s / 8 s of 0.5 ms slots
FRAMES = {"TDD": lambda: DS.FrameConfig.tdd(), "Alt 2": lambda: DS.FrameConfig.sbfd(2),
          "Alt 4": lambda: DS.FrameConfig.sbfd(4)}
LOADS = DS.SBFD_LOADS[CASE]
out = Path(__file__).resolve().parents[2] / "docs" / "system-duplex.json"


def run(args):
    load, frame = args
    t0 = time.time()
    sc = DS.sbfd_scenario(CASE, per_cell=PER_CELL, seed=1)
    rate_dl, rate_ul = LOADS[load]
    if PER_CELL:                                               # the same offered traffic per cell
        rate_dl, rate_ul = rate_dl * 20 / PER_CELL, rate_ul * 20 / PER_CELL
    pk = DS.ftp3_traffic(len(sc["lb"].ues), SLOTS * 0.5e-3, rate_dl, rate_ul, seed=2)
    r = DS.DuplexSimulation(frame=FRAMES[frame](), traffic=pk, n_slots=SLOTS, seed=3, **sc).run()
    return load, frame, r, round(time.time() - t0, 1)


# Dynamic TDD cases
DYN_PER_CELL = 5 if quick else 10
DYN_SLOTS = 1000 if quick else 4000                            # 0.5 s / 2 s
DYN_CASES = {"TDD DDDSU": (lambda: DS.FrameConfig.tdd(), "cell"),
             "dynamic, every cell": (lambda: DS.FrameConfig.dynamic("DFFFU"), "cell"),
             "dynamic, per site": (lambda: DS.FrameConfig.dynamic("DFFFU"), "site"),
             "dynamic, whole network": (lambda: DS.FrameConfig.dynamic("DFFFU"), "network")}


def run_dynamic(name):
    t0 = time.time()
    sc = DS.sbfd_scenario(CASE, per_cell=DYN_PER_CELL, seed=1)
    rate_dl, rate_ul = (x * 20 / DYN_PER_CELL for x in LOADS["medium"])
    pk = DS.ftp3_traffic(len(sc["lb"].ues), DYN_SLOTS * 0.5e-3, rate_dl, rate_ul, seed=2)
    frame, group = DYN_CASES[name]
    r = DS.DuplexSimulation(frame=frame(), traffic=pk, n_slots=DYN_SLOTS, seed=3, flex_group=group, **sc).run()
    o = brief(r, round(time.time() - t0, 1))
    o["ul_slot_share"] = round(float(np.mean(r.kinds == "U")), 4)
    return name, o


def dynamic_part():
    with mp.Pool(min(jobs, len(DYN_CASES))) as pool:
        res = dict(pool.map(run_dynamic, list(DYN_CASES)))
    print(f"\n== Dynamic TDD at the medium load ({DYN_PER_CELL} users per cell, {DYN_SLOTS} slots) ==")
    for name, o in res.items():
        c = o["cli_dbm_per_prb"]
        print(f"  {name:24s} UL slots {100 * o['ul_slot_share']:4.1f} %  DL UPT {o['DL']['upt_mbps']['mean']:6.1f}  "
              f"UL UPT {o['UL']['upt_mbps']['mean']:6.1f} Mbit/s  latency DL {o['DL']['latency_ms']['mean']:6.1f} "
              f"UL {o['UL']['latency_ms']['mean']:6.1f} ms  CLI inter-site {c['inter_site']} co-site {c['co_site']} "
              f"UE-UE {c['ue_ue']} dBm/PRB")
    return dict(per_cell=DYN_PER_CELL, slots=DYN_SLOTS, load="medium", runs=res)


def brief(r, seconds):
    s = r.summary()
    o = dict(seconds=seconds)
    for d in ("DL", "UL"):
        x = s[d]
        o[d] = dict(packets=x["packets"], unfinished=x["unfinished_rate"], upt_mbps=x["average_upt_mbps"],
                    latency_ms=x["latency_ms"], ru_type1=x["ru_type1"], ru_type2=x["ru_type2"],
                    initial_bler=x["initial_bler"])
    o["cli_dbm_per_prb"] = {k[:-4]: (None if v is None else round(v, 2)) for k, v in r.cli.items()
                            if k.endswith("_dbm")}
    return o


def sbfd_part():
    tasks = [(load, f) for load in ("high", "medium", "low") for f in FRAMES]
    results = {}
    with mp.Pool(min(jobs, len(tasks))) as pool:
        for load, frame, r, sec in pool.imap_unordered(run, tasks):
            results[(load, frame)] = r
            s = r.summary()
            print(f"{load:6s} {frame:5s} {sec:6.0f} s  DL UPT {s['DL']['average_upt_mbps']['mean']:7.1f} Mbit/s "
                  f"RU {s['DL']['ru_type2']:.3f} | UL UPT {s['UL']['average_upt_mbps']['mean']:6.1f} Mbit/s "
                  f"RU {s['UL']['ru_type2']:.3f}", flush=True)
            results[(load, frame, "s")] = sec
    report = dict(source=("3GPP TR 38.858 V18.2.0 Annex A (methodology), Annex B.2 workbook "
                          "SBFD-Case1-v095_Samsung2_MTK2.xlsx (company results, urban macro FR1, packet option 2)"),
                  case=CASE, quick=quick, per_cell=PER_CELL or 20, slots=SLOTS,
                  rates={k: dict(dl=v[0], ul=v[1]) for k, v in LOADS.items()}, runs={}, comparison={})
    total = within = 0
    print("\n== SBFD gains over legacy TDD against the companies (TR 38.858 Annex B.2, UMa FR1) ==")
    for load in ("low", "medium", "high"):
        tdd = results[(load, "TDD")]
        report["runs"][load] = {f: brief(results[(load, f)], results[(load, f, "s")]) for f in FRAMES}
        for alt in (2, 4):
            rows = DS.compare_sbfd(tdd, results[(load, f"Alt {alt}")], CASE, alt, load, packet=2)
            report["comparison"][f"{load} Alt {alt}"] = rows
            print(f"-- {load} load, Alt {alt} --")
            for x in rows:
                if x["n"] == 0:
                    continue
                total += 1
                within += x["within"]
                pct = x["metric"].endswith(("gain", "change"))
                f = (lambda v: f"{100 * v:+7.1f} %") if pct else (lambda v: f"{v:7.1f}  ")
                print(f"  {x['metric']:20s} {x['stat']:4s} {f(x['value'])}   companies {f(x['min'])} .. "
                      f"{f(x['max'])} (median {f(x['median'])}, {x['n']:2d}) {'in range' if x['within'] else 'OUT'}")
    report["within"] = dict(n=total, inside=within)
    print(f"\n{within} of {total} values inside the companies' range")
    return report


if __name__ == "__main__":
    t_all = time.time()
    # one part alone keeps the other part's results of an earlier full run
    report = json.loads(out.read_text()) if part != "all" and not quick and out.exists() else {}
    if part in ("all", "sbfd"):
        report.update(sbfd_part())
    if part in ("all", "dynamic"):
        report["dynamic"] = dynamic_part()
    print(f"{time.time() - t_all:.0f} s in all")
    if not quick:
        out.write_text(json.dumps(report, indent=1, default=float))
        print("wrote", out)
