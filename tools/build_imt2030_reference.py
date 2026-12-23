"""Build the reference evaluation of propagon.imt2030: 5G NR with the IMT-2030 methods.

Usage (from the repository root):

    python tools/build_imt2030_reference.py run [--workers 2]   # every simulation, then the tables
    python tools/build_imt2030_reference.py merge a.json b.json # join parts that ran separately, then the tables
    python tools/build_imt2030_reference.py tables              # only the tables, from the saved evaluation

``run`` needs several hours of processor time and up to 5 GB of memory per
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
import math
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


def setup(r) -> str:
    """Test configuration and carrier behind a result, e.g. ``"B, 7 GHz"``."""
    from propagon.imt2030 import configuration
    name = ((r["result"] or {}).get("inputs") or {}).get("configuration")
    if not name:
        return ""
    env, letter = name.split("/")
    q = configuration(env, letter, r["key"] if r["key"] in ("positioning", "sensing") else None)
    return f"{letter}, {q['fc'] / 1e9:g} GHz"


def result_rows(ev) -> list:
    """(requirement, where, required, result, configuration, met) of every row with a number or a statement."""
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
                    format_value(r), setup(r), met + (" (uncertain)" if r["certain"] is False else "")))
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


def chart(ev) -> str:
    """Two inline SVG charts for the website: the results of 5G NR over the
    requirements, on a logarithmic axis, downlink and uplink."""
    names = [("Peak data rate", "peak_data_rate/{}"), ("Peak spectral efficiency", "peak_se/{}"),
             ("User data rate", "user_data_rate/DU-IC/{}"), ("Average, indoor", "average_se/InH-IC/{}"),
             ("Average, dense urban", "average_se/DU-IC/{}"), ("Average, rural", "average_se/RU-IC/{}"),
             ("Cell edge, indoor", "p5_se/InH-IC/{}"), ("Cell edge, dense urban", "p5_se/DU-IC/{}"),
             ("Cell edge, rural", "p5_se/RU-IC/{}"), ("Area traffic capacity", "area_traffic_capacity/InH-IC/{}")]
    rows = {r["id"]: r for r in ev.rows()}
    x0, x1, top, step = 164.0, 414.0, 34.0, 25.0
    lo, hi = math.log10(0.1), math.log10(10.0)

    def x(v):
        return x0 + (x1 - x0) * (min(max(math.log10(v), lo), hi) - lo) / (hi - lo)
    out = []
    for d, title in (("DL", "Downlink"), ("UL", "Uplink")):
        show = [(n, rows[k.format(d)]) for n, k in names if k.format(d) in rows and rows[k.format(d)]["value"] is not None]
        bottom = top + step * len(show)
        s = []
        for v, n in ((0.1, "1/10"), (0.2, "1/5"), (0.5, "1/2"), (2, "2 ×"), (5, "5 ×"), (10, "10 ×")):
            s.append(f'<path d="M{x(v):.1f} {top:g}V{bottom:g}" class="grid"/><text x="{x(v):.1f}" y="{bottom + 17:g}" text-anchor="middle" '
                     f'class="tick">{n}</text>')
        s.append(f'<path d="M{x(1):.1f} {top - 8:g}V{bottom:g}" stroke="#d5dae1" stroke-width="1.5"/><text x="{x(1):.1f}" y="{top - 14:g}" '
                 'text-anchor="middle" class="dl">required</text>')
        for i, (n, r) in enumerate(show):
            y, v = top + step * (i + 0.5), float(r["value"]) / float(r["value_required"])
            s.append(f'<g><title>{n}: {float(r["value"]):.3g} of {float(r["value_required"]):g} {r["unit"]}, {v:.2f} times the requirement</title>'
                     f'<rect x="0" y="{y - step / 2:.1f}" width="430" height="{step:g}" fill="transparent"/>'
                     f'<text x="{x0 - 12:g}" y="{y + 4:.1f}" text-anchor="end" class="lab" style="fill:#d5dae1">{n}</text>'
                     f'<path d="M{x(1):.1f} {y:.1f}H{x(v):.1f}" stroke="#338ced" stroke-width="2"/>'
                     f'<circle cx="{x(v):.1f}" cy="{y:.1f}" r="5" fill="#338ced" stroke="#0a0c0f" stroke-width="2"/></g>')
        met = sum(r["met"] is True for _, r in show)
        out.append(f'<div class="card"><h4>{title}: {met} of {len(show)} met</h4><svg class="chart" viewBox="0 0 430 {bottom + 26:g}" role="img" '
                   f'aria-label="{title}: results of 5G NR as multiples of the 6G requirements; the numbers are in the table below">'
                   + "".join(s) + "</svg></div>")
    return '<div class="grid2" style="margin-bottom:22px">' + "".join(out) + "</div>"


def tables(html_path=None, json_path=None):
    from propagon.imt2030 import Evaluation, report
    from propagon.imt2030.report import format_value
    ev = Evaluation.load(SAVED)
    report(ev, DOCS / "imt2030-nr.md")
    parts = {"reference results": (result_rows(ev), ("Requirement", "Where", "Required", "5G NR", "Configuration", "Met"))}
    companies = DOCS / "imt2030-companies.json"
    if companies.exists():
        parts["companies"] = (company_rows(json.loads(companies.read_text())), ("Uplink of IMT-2020", "Propagon", "Companies"))
    for page, write in ((DOCS / "imt2030.md", markdown), (html_path, web)):
        if not page:
            continue
        t = Path(page).read_text(encoding="utf-8")
        for name, text in dict({k: write(*x) for k, x in parts.items()}, **({"chart": chart(ev)} if write is web else {})).items():
            a, b = f"<!-- {name} -->", f"<!-- end of {name} -->"
            if a not in t or b not in t:
                raise SystemExit(f"{page} has no markers {a} and {b}")
            t = t[:t.index(a) + len(a)] + "\n" + text + "\n" + t[t.index(b):]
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
