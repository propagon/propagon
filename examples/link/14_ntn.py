"""Satellite links with Propagon Link (Link 3.0 module 4): TS 38.108 and the service link.

1. Every FR1-NTN PUSCH fixed reference channel of TS 38.108 Annex A is recomputed, then the
   PUSCH requirements of the satellite access node (clause 8.2: plain PUSCH with HARQ,
   repetition type A over two slots, DM-RS bundling over four or eight slots) are simulated
   on the NTN-TDLA100-200 and NTN-TDLC5-200 channels and compared with the requirement.
2. The service link along a 600 km pass: Doppler shift, Doppler rate and delay, and what the
   UE's pre-compensation leaves (update interval, its own carrier error, unknown motion).
3. A residual frequency offset against DM-RS bundling: per-slot estimation does not mind it,
   a bundle does unless the receiver estimates the offset.
4. HARQ over the long round trip: processes needed and the share of slots one user fills.

    python examples/link/14_ntn.py              # one row per kind and the satellite physics, ~3 min
    python examples/link/14_ntn.py --full --out docs/link-ntn-validation.json   # all 32 rows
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
from propagon.link import ntn
from propagon.link.conformance import check_frc, frc, pusch_slot, run_harq

# 1. Transport blocks per point, and the terrestrial requirements to compare with
N_TB = {"throughput": 200, "repetition": 1000, "bundling": 200}
COARSE_TB = {"throughput": 50, "repetition": 250, "bundling": 50}
# terrestrial counterparts of 8.2.4 and 8.2.5 in TS 38.104 V20.1.0 (read from the spec text):
# Table 8.2.7.2-1 (repetition type A, 1Tx 2Rx TDLB100-400, G-FR1-A3A-1, n2): -8.4 dB at 1 % residual BLER;
# Table 8.2.13.2-1 (DM-RS bundling FDD, 1Tx 2Rx TDLA30-10, G-FR1-A3B-5 pos1, n8): -9.9 dB at 70 %.
TERRESTRIAL = [
    {"table": "TS 38.104 8.2.7.2-1", "frc": "G-FR1-A3A-1", "channel": "TDLB100-400", "aggregation": 2,
     "bundling": False, "snr_db": -8.4, "target_bler": 0.01},
    {"table": "TS 38.104 8.2.13.2-1", "frc": "G-FR1-A3B-5", "channel": "TDLA30-10", "aggregation": 8,
     "bundling": True, "snr_db": -9.9, "fraction": 70},
]


def clean(o):
    """JSON-safe: NaN and infinities (crossing outside the SNR range) become null."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (np.floating, np.integer)):
        return clean(o.item())
    return o


def run_row(job):
    i, n_tb, coarse, seed = job
    req = ntn.pusch_requirements()[i]
    v = ntn.validate(req, n_tb=n_tb, coarse_tb=coarse, rng=seed)
    return {"index": i, **v.as_dict()}


def run_terrestrial(job):
    d, n_tb, seed = job
    f = frc(d["frc"])
    car, ch = pusch_slot(f, mapping="A")
    snr = np.round(d["snr_db"] + np.arange(-7.0, 0.01, 0.5), 2)
    r = run_harq(car, ch, f.qm, f.rate, snr, channel=d["channel"], n_rx=2, n_tb=n_tb, rng=seed,
                 rv_sequence=(0, 2, 3, 1), aggregation=d["aggregation"], bundling=d["bundling"])
    s = ntn.snr_at_bler(r, d["target_bler"]) if "target_bler" in d else r.snr_at(d["fraction"] / 100)
    return {**d, "simulated_snr_db": s, "margin_db": d["snr_db"] - s, "result": r.as_dict()}


# DM-RS bundling cases
BUNDLE_CASES = [("per slot, no offset", {"bundling": False}),
                ("per slot, 200 Hz", {"bundling": False, "cfo_hz": 200.0}),
                ("bundle, no offset", {}),
                ("bundle, 50 Hz", {"cfo_hz": 50.0}),
                ("bundle, 200 Hz", {"cfo_hz": 200.0}),
                ("bundle, 200 Hz, offset estimated", {"cfo_hz": 200.0, "frequency_offset": "estimate"}),
                ("bundle, 200 Hz, offset known", {"cfo_hz": 200.0, "frequency_offset": "known"}),
                ("bundle, no offset, offset estimated", {"frequency_offset": "estimate"})]
BUNDLE_SNR = np.arange(-12.0, -1.9, 1.0)


def run_bundle_case(job):
    """One receiver of the residual-offset comparison: the 8.2.5.2-1 1Rx row (G-FR1-NTN-A3-7, a bundle of
    four slots) with its channel replaced by NTN-TDLC5 at 10 Hz, so the bundle is long against the fading."""
    name, kw, n_tb = job
    req = ntn.pusch_requirements("8.2.5.2-1", n_rx=1)[0]
    tdl, _ = ntn.ntn_channel("NTN-TDLC5-200")
    r = ntn.run(req, BUNDLE_SNR, n_tb=n_tb, rng=5, channel=(tdl, 10.0), **kw)
    return {"case": name, "snr70_db": r.snr_at(0.7), "throughput": r.throughput.tolist()}


def physics(ex=None, n_tb=150):
    """The service link, pre-compensation, a residual offset against bundling, HARQ."""
    out = {}
    link = ntn.service_link(600e3, 2e9, max_elevation_deg=90, min_elevation_deg=10, step_s=1.0)
    print(f"\n600 km pass overhead, 2 GHz uplink, above 10 deg for {link.times[-1] - link.times[0]:.0f} s: "
          f"Doppler up to {np.max(np.abs(link.doppler_hz)) / 1e3:.1f} kHz "
          f"({np.max(np.abs(link.doppler_hz)) / 2e9 * 1e6:.1f} ppm), Doppler rate up to "
          f"{np.max(np.abs(link.doppler_rate_hz_s)):.0f} Hz/s, round trip {link.rtt_s.min() * 1e3:.2f} to "
          f"{link.rtt_s.max() * 1e3:.2f} ms")
    rows = []
    for name, kw in [("update every 10 ms, held", {"update_interval_s": 0.01}),
                     ("update every 100 ms, held", {"update_interval_s": 0.1}),
                     ("update every 1 s, held", {"update_interval_s": 1.0}),
                     ("update every 1 s, extrapolated", {"update_interval_s": 1.0, "hold": "linear"}),
                     ("GNSS 10 m, ephemeris 10 m and 0.1 m/s", {"gnss_error_m": 10, "ephemeris_error_m": 10,
                                                                     "ephemeris_velocity_error_mps": 0.1, "rng": 1}),
                     ("UE carrier error 0.1 ppm (TS 38.101-5 limit)", {"frequency_error_ppm": 0.1})]:
        p = ntn.precompensate(link, **kw)
        s = p.summary()
        rows.append({"case": name, **s})
        print(f"  {name:<46} residual offset up to {s['max_abs_cfo_hz']:7.1f} Hz, timing up to "
              f"{s['max_abs_timing_us']:6.2f} us")
    car_link = ntn.service_link(600e3, 2e9, ue_velocity=(33.3, 0, 0))
    p = ntn.precompensate(car_link, ue_velocity_known=False)
    rows.append({"case": "UE at 120 km/h along the track, motion not compensated", **p.summary()})
    print(f"  {'UE at 120 km/h, its motion not compensated':<46} residual offset up to "
          f"{p.summary()['max_abs_cfo_hz']:7.1f} Hz")
    out["pass"] = {"altitude_m": 600e3, "fc": 2e9, "rows": rows}

    print(f"\nA residual offset against DM-RS bundling (G-FR1-NTN-A3-7, bundle of 4 slots, 1 Rx, "
          f"NTN-TDLC5 at 10 Hz Doppler, {n_tb} blocks):")
    jobs = [(name, kw, n_tb) for name, kw in BUNDLE_CASES]
    res = list(ex.map(run_bundle_case, jobs)) if ex is not None else [run_bundle_case(j) for j in jobs]
    for d in res:
        s = d["snr70_db"]
        print(f"  {d['case']:<36} 70 % at {s:6.2f} dB" if np.isfinite(s) else f"  {d['case']:<36} never 70 %")
    out["bundling"] = {"snr_db": BUNDLE_SNR.tolist(), "n_tb": n_tb, "frc": "G-FR1-NTN-A3-7",
                       "channel": "NTN-TDLC5 at 10 Hz", "rows": res}

    print("\nHARQ round trip (30 deg elevation, gateway at 10 deg, 15 kHz):")
    rt = []
    for alt, pay in [(600e3, "regenerative"), (600e3, "transparent"), (1200e3, "transparent"),
                     (35786e3, "transparent")]:
        h = ntn.harq_round_trip(alt, 30.0, payload=pay)
        rt.append(h)
        print(f"  {alt / 1e3:7.0f} km {pay:<12} round trip {h['rtt_s'] * 1e3:7.2f} ms, {h['processes_needed']:4d} "
              f"processes needed; 16 fill {h['share'][16]:.0%}, 32 fill {h['share'][32]:.0%} of the slots")
    out["harq"] = rt
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="all 32 rows of TS 38.108 8.2.1, 8.2.4, 8.2.5")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    bad = [f.name for f in ntn.frcs() if any(x != y for x, y in check_frc(f).values())]
    print(f"{len(ntn.frcs())} FR1-NTN FRCs of TS 38.108 Annex A recomputed: {len(bad)} differ {bad}")
    reqs = ntn.pusch_requirements()
    if a.full:
        idx = list(range(len(reqs)))
    else:
        idx = [next(i for i, r in enumerate(reqs) if r.kind == k and r.n_rx == 2) for k in N_TB]
    scale = 1.0 if a.full else 0.25
    jobs = [(i, max(20, int(N_TB[reqs[i].kind] * scale)), max(10, int(COARSE_TB[reqs[i].kind] * scale)),
             2000 + i) for i in idx]
    jobs.sort(key=lambda j: -j[1] * reqs[j[0]].aggregation)               # longest first
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for d in ex.map(run_row, jobs):
            q = d["requirement"]
            out.append(d)
            what = "residual BLER" if d["metric"] == "residual_bler" else "throughput"
            print(f"{q['table']:>10} {q['kind']:<10} {q['n_rx']}Rx {q['channel']:<16} {q['frc']:<16} "
                  f"type {q['mapping']}  required {q['snr_db']:5.1f} dB  simulated {d['simulated_snr_db']:6.2f} dB  "
                  f"margin {d['margin_db']:5.2f} dB  ({what} {d['throughput_at_requirement']:.3f} at the "
                  f"requirement) {'pass' if d['passed'] else 'FAIL'}", flush=True)
        terr = []
        phys = physics(ex, n_tb=150 if a.full else 40)
        if a.full:
            terr = list(ex.map(run_terrestrial, [(d, 1000 if "target_bler" in d else 200, 3000 + k)
                                                for k, d in enumerate(TERRESTRIAL)]))
            for d in terr:
                print(f"{d['table']:>22}: required {d['snr_db']:5.1f} dB, simulated {d['simulated_snr_db']:6.2f} dB, "
                      f"margin {d['margin_db']:5.2f} dB")
    out.sort(key=lambda d: d["index"])
    for kind in N_TB:
        m = np.array([d["margin_db"] for d in out if d["requirement"]["kind"] == kind], float)
        if m.size:
            print(f"{kind:<10}: {m.size} rows, margin {np.nanmin(m):.1f} to {np.nanmax(m):.1f} dB "
                  f"(median {np.nanmedian(m):.1f})")
    print(f"{len(out)} requirements, {sum(d['passed'] for d in out)} met; {time.time() - t0:.0f} s")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(clean({"source": "examples/link/14_ntn.py", "spec": ntn.tables()["source"],
                             "link_version": LINK_VERSION, "frcs": {"total": len(ntn.frcs()), "differ": bad},
                             "n_tb": N_TB, "coarse_tb": COARSE_TB,
                             "receiver": "LMMSE channel estimation from the DM-RS (joint over the bundle for "
                                         "8.2.5), MMSE detection, LDPC belief propagation (20 iterations)",
                             "harq": {"max_transmissions": ntn.MAX_TRANSMISSIONS, "rtt_slots": 8},
                             "results": out, "terrestrial": terr, "physics": phys}),
                      f, indent=None, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    sys.exit(main())
