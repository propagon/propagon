"""Sweeps: one study for several values of one setting, and the comparison."""
from __future__ import annotations

import re

from . import bars, fmt, lines, parse_numbers, table

MOST = 30
_NUMBER = re.compile(r"(-?[\d,]*\.?\d+(?:e[-+]?\d+)?)\s*(.*)", re.I)


def steps(study, values: dict, sweep: dict | None) -> list[tuple[str, dict]]:
    """The runs: ``(name, values of the form)``. Without a sweep, one without a name."""
    if not sweep or not sweep.get("field"):
        return [("", values)]
    f = next((f for f in study.fields if f["key"] == sweep["field"]), None)
    if f is None or f["type"] not in ("number", "choice"):
        raise ValueError("this setting cannot be varied")
    if f["type"] == "choice":
        return [(text, {**values, f["key"]: k}) for k, text in f["options"]]
    try:
        x = list(dict.fromkeys(parse_numbers(sweep.get("values", ""))))
    except ValueError:
        raise ValueError(f"Values of {f['label']}: write numbers like 1, 2, 5 or a range like 0:2:10") from None
    if f["integer"]:
        x = list(dict.fromkeys(round(v) for v in x))
    if not 2 <= len(x) <= MOST:
        raise ValueError(f"Values of {f['label']}: give 2 to {MOST} different values")
    unit = "" if not f["unit"] else f["unit"] if f["unit"] == "°" else " " + f["unit"]
    return [(f"{v:.10g}{unit}" if unit else f"{f['label']} {v:.10g}", {**values, f["key"]: v}) for v in x]


def _number(text):
    """``"12.3 Mbit/s"`` -> (12.3, "Mbit/s"); None when it is no plain number."""
    m = _NUMBER.fullmatch(str(text).strip())
    return (float(m[1].replace(",", "")), m[2]) if m and (not m[2] or len(m[2]) < 16) else None


def joined(study, steps, results) -> dict:
    """One result out of the results of all steps."""
    key = next(k for k in steps[0][1] if any(v[k] != steps[0][1][k] for _, v in steps))
    f = next(f for f in study.fields if f["key"] == key)
    names, x = [n for n, _ in steps], [v[key] for _, v in steps]
    label = f["label"] + (f" ({f['unit']})" if f.get("unit") else "")
    charts, kpis = [], []
    heads = list(dict.fromkeys(k for r in results for k, _ in r.get("kpis", [])))
    by = [dict(r.get("kpis", [])) for r in results]
    for h in heads:
        got = [_number(d[h]) if h in d else None for d in by]
        known = [g for g in got if g]
        if len(set(known)) < 2 or len({u for _, u in known}) > 1:
            continue
        y, unit = [g[0] if g else float("nan") for g in got], known[0][1]
        if f["type"] == "choice":
            charts.append(bars(h, unit, names, [(h, y)]))
        else:
            order = sorted(range(len(x)), key=lambda i: x[i])
            charts.append(lines(h, label, unit, [(h, [x[i] for i in order], [y[i] for i in order])]))
        if len(kpis) < 2:
            low, high = (pick(range(len(y)), key=lambda i: (y[i] != y[i], sign * y[i])) for pick, sign in ((min, 1), (min, -1)))
            kpis.append((f"{h}: lowest to highest", f"{fmt(y[low])} to {fmt(y[high])} {unit}".strip()))
    for c in results[0].get("charts", []):          # the curves of all steps in one chart, where that stays readable
        same = [next((q for q in r.get("charts", []) if q["title"] == c["title"] and q["kind"] == "lines"), None) for r in results]
        if c["kind"] != "lines" or c["equal"] or None in same:
            continue
        real = [[s for s in q["series"] if s["style"] != "dash"] for q in same]
        if sum(map(len, real)) <= 8:
            charts.append({**c, "series": [{**s, "name": n if len(rs) == 1 else f"{s['name']}, {n}"} for n, rs in zip(names, real) for s in rs]})
        elif len(steps) <= 8 and len(real[0]) <= 6 and len({tuple(s["name"] for s in rs) for rs in real}) == 1:
            charts += [{**c, "title": f"{c['title']}: {s['name']}", "series": [{**rs[k], "name": n} for n, rs in zip(names, real)]} for k, s in enumerate(real[0])]
    return dict(kpis=[("Runs", len(steps)), *kpis], charts=charts, tables=[table("Results", [f["label"], *heads], [[n, *(str(d.get(h, "–")) for h in heads)] for n, d in zip(names, by)])],
                notes=list(dict.fromkeys(n for r in results for n in r.get("notes", []) if n)))
