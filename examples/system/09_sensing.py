"""Propagon System 2.0, module 4, part 1: UAV detection by gNB monostatic sensing.

Rebuilds the 3GPP Rel-20 NR ISAC study, TR 38.765 V20.0.0: 7 sites x 3
sectors of UMa-AV at 500 m ISD, 5 small UAVs per sector of the centre site
at 25 to 300 m height and up to 180 km/h, 4 GHz with 100 MHz at 30 kHz,
BS antenna configuration A, one sensing symbol per slot on every second
subcarrier (sensing resource ratio 7.1 %), a 40 ms CPI and one wide Tx beam.
Each target is sensed by its own sector's TRP only (option 1, Table 6.3-1
case 1-4 / Table 6.3-2 case 2-4) or by the 9 TRPs around the centre site
(option 2, case 1-1 / 2-1), at 52 dBm (baseline 1) and 37 dBm (baseline 2).
Every metric is printed next to the range of the companies' results of the
same case (R1-2601668), plus a few variants (self-interference X = 5 dB,
160 ms CPI, all 21 TRPs, 102 degree electrical tilt) and the effect of
Propagon's receiver choices on baseline 1 with one TRP.

    python examples/system/09_sensing.py              # all runs (~10 minutes on 4 cores)
    python examples/system/09_sensing.py --quick      # fewer drops (~2 minutes)
    python examples/system/09_sensing.py --jobs 2     # number of parallel processes (default 4)
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")           # one BLAS thread per process

from propagon.system import sensing as SN                     # noqa: E402

quick = "--quick" in sys.argv
jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
out = Path(__file__).resolve().parents[2] / "docs" / "system-sensing.json"
F = 0.25 if quick else 1.0                                     # share of the drops

# 1. The study's configurations
B1, B2 = SN.BASELINE_1, SN.BASELINE_2
MULTI = dict(trp_selection="multiple")
# name: (label, config, drops with targets, drops without targets, seed)
RUNS = {
    "b1-single": ("Baseline 1, one TRP per target", B1, 100, 60, 1),
    "b1-multiple": ("Baseline 1, 9 TRPs", replace(B1, **MULTI), 50, 30, 2),
    "b2-single": ("Baseline 2, one TRP per target", B2, 100, 60, 3),
    "b2-multiple": ("Baseline 2, 9 TRPs", replace(B2, **MULTI), 50, 30, 4),
    "b1-single-x5": ("Baseline 1, one TRP, X = 5 dB", replace(B1, si_x_db=5.0), 60, 0, 5),
    "b1-multiple-x5": ("Baseline 1, 9 TRPs, X = 5 dB", replace(B1, si_x_db=5.0, **MULTI), 30, 0, 6),
    "b1-single-cpi160": ("Baseline 1, one TRP, 160 ms CPI", replace(B1, cpi_ms=160.0), 24, 0, 7),
    "b1-all": ("Baseline 1, all 21 TRPs", replace(B1, trp_selection="all"), 16, 8, 8),
    "b1-single-tilt": ("Baseline 1, one TRP, 102 degree tilt", replace(B1, tilt=102.0), 60, 0, 9),
}
# receiver choices (baseline 1, one TRP): what each Propagon default buys
ABLATIONS = {
    "default": ("Propagon defaults", {}),
    "alias-mainlobe": ("Elevation alias: main lobe (CMCC) instead of implied RCS", dict(alias="mainlobe")),
    "tx-element": ("Tx beam: one +45 degree element", dict(tx_beam="element")),
    "tx-txru": ("Tx beam: TXRU port 0 (2-element sub-array)", dict(tx_beam="txru")),
    "window-bh": ("Blackman-Harris instead of Hann window", dict(window="blackman-harris")),
    "no-coherence": ("No point-target (coherence) test", dict(coherence_min=None)),
    "no-gate": ("No multipath gate", dict(ghost_db=None)),
    "no-cluster": ("No per-TRP clustering", dict(cluster_m=0.01)),
}
ABL_DROPS = 40


def _drops(args):
    cfg, seed, idx = args
    sim = SN.SensingSimulation(cfg, seed=seed)
    return [(k, sim.run_drop(k, n_per_sector=0 if k >= 100000 else None)) for k in idx]


def run_config(pool, cfg, n, ne, seed):
    n, ne = max(2, int(round(n * F))), int(round(ne * F))
    idx = list(range(n)) + [100000 + k for k in range(ne)]
    parts = [(cfg, seed, idx[i::jobs]) for i in range(jobs)]
    res = dict(kv for part in pool.map(_drops, parts) for kv in part)
    return SN.SensingResult(cfg, [res[k] for k in range(n)], [res[100000 + k] for k in range(ne)])


def _cfg_info(cfg):
    d = asdict(cfg)
    keep = ("fc", "power_dbm", "si_x_db", "cpi_ms", "tilt", "trp_selection", "tx_beam", "window", "alias",
            "coherence_min", "ghost_db", "cluster_m", "comb", "period_symbols")
    return {k: d[k] for k in keep} | dict(resource_ratio=round(cfg.resource_ratio, 4), n_symbols=cfg.n_symbols,
                                          range_bin_m=round(cfg.range_bin_m, 3),
                                          velocity_bin=round(cfg.velocity_bin, 3),
                                          max_radial_speed=round(cfg.max_radial_speed, 2))


def _clean(x):
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, 5)
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def main():
    t0 = time.time()
    doc = dict(source="TR 38.765 V20.0.0 (Rel-20 NR ISAC study, UAV, gNB monostatic sensing); company "
                      "results R1-2601668 (data/isac_38765.json)", quick=quick, runs={}, ablations={},
               cases={c: SN.reference_ranges(c) for c in ("1-1", "1-3", "1-4", "1-6", "2-1", "2-3", "2-4", "2-6")})
    names = {"h_acc": "horizontal 90 %", "v_acc": "vertical 90 %", "vel_acc": "velocity 90 %", "p_md": "missed",
             "p_fa1": "false alarm 1", "p_fa2": "false alarm 2"}
    with mp.Pool(jobs) as pool:
        for key, (label, cfg, n, ne, seed) in RUNS.items():
            t1 = time.time()
            r = run_config(pool, cfg, n, ne, seed)
            cmp = SN.compare_38765(r)
            doc["runs"][key] = dict(label=label, config=_cfg_info(cfg), summary=r.summary(), compare=cmp,
                                    objectives=r.meets_objectives(), seconds=round(time.time() - t1, 1))
            print(f"\n{label} (case {cmp['case']}, {cmp['n_results']} company results), "
                  f"{r.summary()['n_drops']} drops, {time.time() - t1:.0f} s")
            for m, v in cmp["metrics"].items():
                if v["value"] is None or not math.isfinite(v["value"]):
                    continue
                pct = m.startswith("p_")
                f = (lambda x: f"{100 * x:6.2f} %") if pct else (lambda x: f"{x:7.2f}  ")
                rng = f"[{f(v['min'])}, {f(v['max'])}]" if v["min"] is not None else "no company value"
                flag = {True: "inside", False: "OUTSIDE", None: ""}[v["inside"]]
                print(f"  {names[m]:16s} {f(v['value'])}   companies {rng} {flag}")
        print("\nReceiver choices, baseline 1, one TRP per target:")
        for key, (label, kw) in ABLATIONS.items():
            cfg = replace(B1, **kw)
            r = run_config(pool, cfg, ABL_DROPS, 0, 11)
            s = r.summary()
            doc["ablations"][key] = dict(label=label, config=_cfg_info(cfg), summary=s)
            print(f"  {label:58s} missed {100 * s['missed_detection']:5.1f} %  false {100 * s['false_alarm_2']:5.1f} %"
                  f"  horizontal {s['horizontal_90']:5.2f} m  vertical {s['vertical_90']:5.2f} m")
    doc["seconds"] = round(time.time() - t0, 1)
    out.write_text(json.dumps(_clean(doc), indent=1), encoding="utf-8")
    print(f"\nwrote {out} ({doc['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
