"""Build the reference evaluation of propagon.imt2030: 5G NR with the IMT-2030 methods.

Usage (from the repository root):

    python tools/build_imt2030_reference.py run [--workers 2]   # every simulation, then the tables
    python tools/build_imt2030_reference.py merge a.json b.json # join parts that ran separately, then the tables
    python tools/build_imt2030_reference.py tables              # only the tables, from the saved evaluation

``run`` needs about two hours of processor time and up to 10 GB of memory per
process. It writes docs/imt2030-nr.json (the evaluation, for ``propagon imt2030
verify``) and docs/imt2030-nr.md (its report). The tables replace the text
between the markers of docs/imt2030.md and of an HTML page with the same
markers (``--html FILE``); ``--json FILE`` writes the results as a small file.
Both are for the website. The second table compares the uplink simulations with
the companies' results for IMT-2020 (docs/imt2030-companies.json, made by
tools/compare_imt2030_companies.py).
"""
from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

DOCS = Path(__file__).resolve().parents[1] / "docs"
SAVED = DOCS / "imt2030-nr.json"
NAMES = {"peak_data_rate": "Peak data rate", "user_data_rate": "User data rate, 5th percentile", "peak_se": "Peak spectral efficiency",
         "average_se": "Average spectral efficiency", "p5_se": "5th percentile spectral efficiency",
         "area_traffic_capacity": "Area traffic capacity", "connection_density": "Connection density", "mobility": "Mobility",
         "interruption": "Mobility interruption time", "user_latency": "User plane latency", "control_latency": "Control plane latency",
         "reliability": "Reliability", "composite": "Video both ways", "positioning": "Positioning error, 90 %",
         "bandwidth": "Bandwidth", "sensing": "Sensing", "ai": "AI functions", "energy": "Energy, share of full load",
         "resilience": "Resilience"}
UNITS = {"composite/DU-IC/rate": "Mbit/s", "composite/DU-IC/latency": "ms", "composite/DU-IC/users": "per TRxP",
         "bandwidth/maximum": "MHz", "horizontal_m": "m", "vertical_m": "m", "velocity_ms": "m/s"}
METRICS = {"horizontal_m": "horizontal error", "vertical_m": "vertical error", "velocity_ms": "speed error",
           "false_alarm": "false alarms", "success": "frames in time", "users": "users", "maximum": "largest"}


def result_rows(ev) -> list:
    """(requirement, where, required, result, met) of every row with a number or a statement."""
    from propagon.imt2030.report import format_required, format_value
    from propagon.imt2030.spec import ENVIRONMENTS
    out = []
    for r in ev.rows():
        env = {"RU-IC-D": "Rural, 4 km between sites (optional)"}.get(r["environment"]) or \
            (ENVIRONMENTS[r["environment"]][0] if r["environment"] in ENVIRONMENTS else "")
        where = [x for x in (env, {"DL": "down", "UL": "up"}.get(r["direction"]), f"{r['speed_kmh']:g} km/h" if r["speed_kmh"] else None,
                             METRICS.get(r["metric"], r["metric"]), r["load"],
                             {"IC": "immersive", "HRLLC": "low latency"}.get(r["usage_scenario"]) if r["key"].endswith("latency") else None) if x]
        unit = UNITS.get(r["id"]) or UNITS.get(r["metric"]) or (r["unit"] or "").replace("m2", "m²").replace("km2", "km²")
        met = {True: "yes", False: "no", None: "open"}[r["met"]]
        if r["op"] is None:
            met = "stated" if r["met"] else met
        out.append((NAMES[r["key"]], ", ".join(where), format_required(r).replace(">=", "≥").replace("<=", "≤") + (f" {unit}" if unit and r["op"] else ""),
                    format_value(r), met + (" (uncertain)" if r["certain"] is False else "")))
    return out


def company_rows(d: dict) -> list:
    """(what, Propagon, the companies)"""
    def span(v, f):
        v = sorted(v)
        return f.format(v[0]) + (" to " + f.format(v[-1]) if len(v) > 1 else "")
    out = []
    names = {"InH-IC": "indoor", "DU-IC": "dense urban", "RU-IC": "rural"}
    for e, q in d["companies"]["mobility"].items():
        for v, x in q["rate"].items():
            m = d["ours"]["mobility"][e][v]
            if v == next(iter(q["rate"])):
                out.append((f"Median uplink SINR, {names[e]} (dB)", f"{m['median_sinr_db']:.1f}", span(q["median_sinr_db"].values(), "{:.1f}")))
            for k, n in (("NLOS", "no line of sight"), ("LOS", "line of sight")):
                out.append((f"Mobility, {names[e]}, {v} km/h, {n} (bit/s/Hz)", f"{m[k]:.2f}", span(x[k].values(), "{:.2f}")))
    c, m = d["companies"]["connection_density"], d["ours"]["connection_density"]
    out.append(("Connection density in 180 kHz (million/km²)", f"{m['per_km2_in_180_khz'] / 1e6:.0f}",
                span([v / 1e6 for v in c["per_km2_in_180_khz"].values()], "{:.0f}")))
    for n, v in m["with_their_sinr"].items():
        k = n.split(" ")[0]
        out.append((f"The same from the SINR distribution of {k}", f"{v / 1e6:.0f}", f"{c['per_km2_in_180_khz'][k] / 1e6:.0f}"))
    for name, x in d["companies"]["efficiency"].items():
        for k, n, f in (("avg", "average", "{:.2f}"), ("p5", "5th percentile", "{:.3f}")):
            out.append((f"Uplink spectral efficiency, {name}, {n} (bit/s/Hz)", f.format(d["ours"]["efficiency"][name][k]),
                        span([v for y in x[k].values() for v in y], f)))
    return out


def markdown(rows, head) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def web(rows, head) -> str:
    def tr(cells, tag):
        return "<tr>" + "".join(f"<{tag}>{html.escape(c, quote=False)}</{tag}>" for c in cells) + "</tr>"
    return ('<div style="overflow-x:auto;margin-bottom:18px"><table><thead>' + tr(head, "th") + "</thead><tbody>\n"
            + "\n".join("  " + tr(r, "td") for r in rows) + "\n</tbody></table></div>")


def tables(html_path=None, json_path=None):
    from propagon.imt2030 import Evaluation, report
    from propagon.imt2030.report import format_value
    ev = Evaluation.load(SAVED)
    report(ev, DOCS / "imt2030-nr.md")
    parts = {"reference results": (result_rows(ev), ("Requirement", "Where", "Required", "5G NR", "Met"))}
    companies = DOCS / "imt2030-companies.json"
    if companies.exists():
        parts["companies"] = (company_rows(json.loads(companies.read_text())), ("Uplink of IMT-2020", "Propagon", "Companies"))
    for page, write in ((DOCS / "imt2030.md", markdown), (html_path, web)):
        if not page:
            continue
        t = Path(page).read_text(encoding="utf-8")
        for name, (rows, head) in parts.items():
            a, b = f"<!-- {name} -->", f"<!-- end of {name} -->"
            if a not in t or b not in t:
                raise SystemExit(f"{page} has no markers {a} and {b}")
            t = t[:t.index(a) + len(a)] + "\n" + write(rows, head) + "\n" + t[t.index(b):]
        Path(page).write_text(t, encoding="utf-8")
    s = ev.summary()
    if json_path:
        rows = {r["id"]: dict(value=format_value(r), met=r["met"], certain=r["certain"]) for r in ev.rows() if r["value"] is not None}
        Path(json_path).write_text(json.dumps(dict(candidate=ev.candidate.name, version=ev.runs[-1]["versions"]["propagon"],
                                                   met=s["met"], total=s["total"], rows=rows), ensure_ascii=False) + "\n", encoding="utf-8")
    print({k: s[k] for k in ("total", "met", "not_met", "open")}, s["acceptance"])


def main():
    from propagon.imt2030 import Evaluation, plan
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["run", "merge", "tables"])
    p.add_argument("files", nargs="*")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--html")
    p.add_argument("--json")
    a = p.parse_args()
    if a.action != "tables":
        ev = Evaluation(evaluator="Propagon reference run")
        if a.action == "run":
            ev.run(plan("full"), workers=a.workers, progress=lambda i, n, s, t: print(f"[{i}/{n}] {s} {t:.0f} s", flush=True))
        for f in a.files:
            ev.merge(Evaluation.load(f))
        ev.save(SAVED)
    tables(a.html, a.json)


if __name__ == "__main__":
    main()
