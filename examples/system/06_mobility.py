"""Propagon System 2.0, module 1: mobility.

Part 1 rebuilds the 3GPP HetNet mobility calibration of TR 36.839 (LTE, 2 GHz):

* hotspot (clause 5.3): one pico cell at half the inter-site distance on the
  boresight of a macro cell, users bouncing inside a 200 m circle around it at
  3, 30, 60 and 120 km/h, five handover parameter sets (Table 5.3.2.1);
* large area (clause 5.4.5): 57 macro cells with 57 picos at the site borders
  (and a macro-only network), straight lines with wrap-around at 30 km/h.

Propagon's handover failure, ping-pong, time-of-stay and radio-link-failure
statistics are printed next to the 3GPP company average and range (13 companies
for the hotspot, 16 for the large area; workbooks R2-116122 and R2-121706).
The full run writes docs/system-mobility.json.

Part 2 moves users through an NR network at 3.5 GHz (TR 38.901 UMa) with
SSB beam sweeping: cell quality from beam measurements, serving-beam switching,
beam failure detection and recovery, and the resulting radio link failures.

    python examples/system/06_mobility.py              # everything (~15 minutes)
    python examples/system/06_mobility.py --quick      # a smaller run (~1 minute)
    python examples/system/06_mobility.py --part nr    # only part 2 (updates the report)
"""
import json
import sys
from pathlib import Path

from propagon.cdl import TDL
from propagon.system import Network
from propagon.system.mobility import (Beams, Handover, MobilitySimulation, NetworkPropagation, TapFading,
                                      calibrate_36839)

# Settings: --quick runs a shorter version
quick = "--quick" in sys.argv
part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "all"
out = Path(__file__).resolve().parents[2] / "docs" / "system-mobility.json"
if quick:
    hot = dict(n_ues=12, duration={3: 120.0, 30: 60.0, 60: 60.0, 120: 60.0}, speeds=(30, 120))
    large = dict(n_ues=12, duration=60.0)
else:
    hot = dict(n_ues=40, duration={3: 300.0, 30: 120.0, 60: 120.0, 120: 120.0})
    large = dict(n_ues=60, duration=120.0)

# The report written to docs/system-mobility.json
report = {"source": "TR 36.839 V11.1.0; RAN2 workbooks R2-116122 (hotspot) and R2-121706 (large area)",
          "settings": {"hotspot": {k: v for k, v in hot.items()}, "large_area": large, "seed": 1}}
if part == "nr" and out.exists():
    report = json.loads(out.read_text())
for case, kw in (("hotspot", hot), ("large-area", large), ("macro-only", large)) if part != "nr" else ():
    cal = calibrate_36839(case, seed=1, **kw)
    print(f"== {case} ==")
    print(cal.table())
    print(f"within the company range: {100 * cal.within_range():.0f} % of {sum(r['n'] > 0 for r in cal.rows)} values")
    for m in ("HOF rate overall %", "ping-pong rate %", "HOF rate %", "HO/UE/s", "short ToS rate %", "RLF/UE/s"):
        w = cal.within_range(m)
        if w == w:
            print(f"  {m:<20s} {100 * w:5.0f} %")
    print()
    report[case] = {"within_range": cal.within_range(), "rows": cal.rows}

# Part 2: NR with SSB beams on a TR 38.901 UMa network at 3.5 GHz
net = Network.preset("38.901-UMa", fc=3.5e9)
prop = NetworkPropagation(net, seed=1)
fading = TapFading(TDL.from_3gpp("C", delay_spread=300e-9), n_rx=2, subcarrier_spacing=30e3, bands=(240, 612))
ho = Handover(a3_offset_db=3.0, ttt=0.16, filter_k=4, rsrp_period=0.02, name="NR, A3 3 dB / 160 ms")
print("== NR, 38.901 UMa 3.5 GHz, 60 km/h: cell-level signals, then 8 SSB beams per cell ==")
print(f"{'configuration':>26s} {'beam switches/UE/s':>18s} {'beam failures/UE/s':>18s} {'recovered %':>11s} "
      f"{'RLF/UE/s':>9s} {'by RA':>5s} {'HOF %':>6s} {'ping-pong %':>11s}")
nr = []
for hyst in (None, 1.0, 3.0, 6.0):
    sim = MobilitySimulation(net, ho, propagation=prop, speed_kmh=60, duration=30 if quick else 60,
                             n_ues=8 if quick else 30, fading=fading, subcarrier_spacing=30e3,
                             beams=None if hyst is None else Beams(switch_hysteresis_db=hyst), seed=1)
    r = sim.run()
    s = r.summary()
    nr.append(dict(beams=hyst is not None, hysteresis_db=hyst, **{k: v for k, v in s.items() if k != "types"}))
    label = "no beams (cell level)" if hyst is None else f"beams, hysteresis {hyst:.0f} dB"
    bs = s.get("beam_switch_per_ue_s", 0.0)
    bf = s.get("beam_failure_per_ue_s", 0.0)
    rec = s.get("bfr_success_rate", float("nan"))
    ra = r.rlf_reasons()["ra"]
    print(f"{label:>26s} {bs:18.2f} {bf:18.3f} {rec:11.0f} {s['rlf_per_ue_s']:9.4f} {ra:5d} {s['hof_rate']:6.1f} "
          f"{s['pingpong_rate']:11.1f}")
report["nr_beams"] = nr

if not quick:
    out.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nwrote {out}")
