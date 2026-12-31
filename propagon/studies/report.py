"""The report of a study: one HTML file with the answer, charts, tables, assumptions and the setup."""
from __future__ import annotations

import csv
import html as _h
import math
import re

import numpy as np

from .core import fmt

W, H, L, R, T, B = 680, 330, 62, 18, 14, 46
RAMP_LIGHT = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")

_CSS = """
:root{color-scheme:light;--page:#f7f7f5;--card:#fff;--ink:#191919;--mute:#5d5d5d;--line:#e4e4e1;--wall:#d4d4d0;
--c1:#257de0;--c2:#f47230;--c3:#00b894;--c4:#f2a600;--c5:#ee7fac;--c6:#008a17;--c7:#6a4ce2;--c8:#ec4647}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#111;--card:#191919;--ink:#efefef;--mute:#a3a3a3;--line:#333;
--wall:#3b3b3b;--c1:#338ced;--c2:#e76624;--c3:#00a888;--c4:#d28e05;--c5:#e24d8b;--c6:#0aac23;--c7:#9887ef;--c8:#eb6263}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:40px 20px 60px}h1{font-size:30px;line-height:1.2;margin:0 0 6px}
h2{font-size:19px;margin:36px 0 10px}h3{font-size:16px;margin:0 0 8px}.mute,small{color:var(--mute)}
.answer{font-size:19px;margin:22px 0}.quick{border-left:3px solid var(--c4);padding:2px 0 2px 12px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:14px 0}
.tiles .card{margin:0;padding:12px 16px}.tiles b{display:block;font-size:20px;font-weight:600}
svg{display:block;width:100%;min-width:540px;height:auto}svg text{fill:var(--mute);font-size:12px}svg .v{fill:var(--ink)}svg .v,svg .g{paint-order:stroke;stroke:var(--card);stroke-width:4px;stroke-linejoin:round}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;margin:0 0 8px;font-size:14px}.legend i{display:inline-block;width:14px;height:4px;
border-radius:2px;margin-right:7px;vertical-align:middle}.wide{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:6px 10px;
border-bottom:1px solid var(--line)}th:first-child,td:first-child,.t{text-align:left}th{font-weight:600;vertical-align:bottom}
summary{cursor:pointer;color:var(--mute);font-size:14px;margin-top:8px}pre{overflow-x:auto;font-size:13px;line-height:1.45}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--card);padding:4px 9px;border-radius:6px;font-size:13px;
opacity:0;white-space:pre;z-index:9}
@media print{details>*{display:block}.card{break-inside:avoid}}
"""
_JS = """const t=document.getElementById('tip');document.addEventListener('pointermove',e=>{const m=e.target.closest('[data-t]');
if(!m){t.style.opacity=0;return}t.textContent=m.dataset.t;t.style.opacity=1;const r=t.getBoundingClientRect();
t.style.left=Math.min(innerWidth-r.width-8,e.clientX+12)+'px';t.style.top=Math.max(6,e.clientY-r.height-10)+'px'})"""


def esc(v) -> str:
    return _h.escape(str(v), quote=True)


def ticks(lo, hi, n=5, whole=False) -> list:
    """Round numbers from ``lo`` to ``hi``, only integers with ``whole``."""
    if not hi > lo:
        hi = lo + (abs(lo) or 1.0)
    raw = (hi - lo) / n
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw * 0.999)
    if whole:
        step = max(1, math.ceil(step))
    k0, k1 = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
    return [round(k * step, 10) for k in range(k0, k1 + 1)]


def _nums(*lists):
    return [v for a in lists for v in (a or []) if v is not None]


def _tick(v):
    return f"{v:,.6g}" if abs(v) >= 10000 else f"{v:g}"


def _short(v):
    return fmt(v) if abs(v) >= 100 else f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}".removesuffix(".0")


def _frame(c, y0, y1, xt, sx, sy) -> list:
    out = []
    for v in ticks(y0, y1):
        y = sy(v)
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--line)"/>'
                   f'<text x="{L - 8}" y="{y + 4:.1f}" text-anchor="end">{_tick(v)}</text>')
    for v, name in xt:
        out.append(f'<text x="{sx(v):.1f}" y="{H - B + 18}" text-anchor="middle">{esc(name)}</text>')
    if c.get("xlabel"):
        out.append(f'<text x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">{esc(c["xlabel"])}</text>')
    out.append(f'<text transform="translate(14 {(T + H - B) / 2}) rotate(-90)" text-anchor="middle">{esc(c["ylabel"])}</text>')
    return out


def _legend(names) -> str:
    if len(names) < 2:
        return ""
    return '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{esc(n)}</span>' for n, c in names) + "</div>"


def _lines(c) -> str:
    xs, ys = _nums(*(s["x"] for s in c["series"])), _nums(*(s[k] for s in c["series"] for k in ("y", "low", "high") if k in s))
    x0, x1 = min(xs), max(xs)
    if any(s["style"] == "step" for s in c["series"]) and x1 > x0:       # the last step is as wide as the others
        x1 += (x1 - x0) / (len(set(xs)) - 1)
    if x0 == x1:
        x0, x1 = x0 - 1, x1 + 1
    y0, y1 = c.get("ylim") or (min(0, min(ys)), max(ys) * 1.05 if max(ys) > 0 else 0)
    if y0 == y1:
        y1 = y0 + 1
    sx = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)
    sy = lambda v: H - B - (min(max(v, y0), y1) - y0) / (y1 - y0) * (H - T - B)
    out, names, k = _frame(c, y0, y1, [(v, _tick(v)) for v in ticks(x0, x1, 6, all(float(v).is_integer() for v in xs))], sx, sy), [], 0
    for s in c["series"]:
        pts = [(sx(x), sy(y), x, y) for x, y in zip(s["x"], s["y"]) if x is not None and y is not None]
        if not pts:
            continue
        if s["style"] == "dash":                    # a target, named at the end where the curves are further away
            lab = [(sx(x), sy(y)) for q in c["series"] if q["style"] != "dash" for x, y in zip(q["x"], q["y"]) if None not in (x, y)]
            gap = [min([abs(b - pts[e][1] + (-10 if pts[e][1] < T + 24 else 10)) for a, b in lab if abs(a - pts[e][0]) < 110], default=999) for e in (0, -1)]
            at = (pts[0][0] + 4, "start") if gap[0] > gap[1] else (pts[-1][0] - 4, "end")
            out.append(f'<path d="M{" L".join(f"{a:.1f} {b:.1f}" for a, b, *_ in pts)}" fill="none" stroke="var(--mute)" '
                       f'stroke-width="1.5" stroke-dasharray="6 4"/><text class="g" x="{at[0]:.1f}" y="{pts[-1][1] + (14 if pts[-1][1] < T + 24 else -6):.1f}" '
                       f'text-anchor="{at[1]}">{esc(s["name"])}: {fmt(pts[-1][3])}</text>')
            continue
        k += 1
        col = f"var(--c{min(k, 8)})"
        names.append((s["name"], col))
        if "low" in s:
            band = [(sx(x), sy(a), sy(b)) for x, a, b in zip(s["x"], s["low"], s["high"]) if None not in (x, a, b)]
            if band:
                out.append('<path d="M' + " L".join(f"{x:.1f} {b:.1f}" for x, _, b in band) + " L" +
                           " L".join(f"{x:.1f} {a:.1f}" for x, a, _ in band[::-1]) + f' Z" fill="{col}" opacity=".14"/>')
        if s["style"] != "dots":
            d = [f"{pts[0][0]:.1f} {pts[0][1]:.1f}"]
            for (_, q, *_), (a, b, *_) in zip(pts, pts[1:]):
                d += ([f"{a:.1f} {q:.1f}"] if s["style"] == "step" else []) + [f"{a:.1f} {b:.1f}"]
            if s["style"] == "step":
                d.append(f"{sx(x1):.1f} {pts[-1][1]:.1f}")
            out.append(f'<path d="M{" L".join(d)}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"/>')
        few = len(pts) <= 16
        for a, b, x, y in pts:
            if few:
                out.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{col}" stroke="var(--card)" stroke-width="2"/>')
            tip = f"{s['name']}\n{c['xlabel']}: {fmt(x)}\n{c['ylabel']}: {fmt(y)}"
            out.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="11" fill="transparent" data-t="{esc(tip)}"/>')
    return _legend(names) + f'<div class="wide"><svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(c["title"])}">{"".join(out)}</svg></div>'


def _bars(c) -> str:
    vals = _nums(*(s[k] for s in c["series"] for k in ("y", "high", "low") if k in s), [c.get("target")])
    y0, y1 = min(0, *vals), max(vals) * 1.1 if max(vals) > 0 else 1
    n, m = len(c["names"]), len(c["series"])
    slot = (W - L - R) / n
    bw = min(24.0 if m == 1 else 30.0, slot * 0.8 / m)
    sx = lambda i: L + (i + 0.5) * slot
    sy = lambda v: H - B - (v - y0) / (y1 - y0) * (H - T - B)
    room = int(slot / 6.5)
    short = [t if len(t) <= room else t[:max(1, room - 1)] + "…" for t in c["names"]]
    out = _frame(dict(c, xlabel=""), y0, y1, list(enumerate(short)), sx, sy)
    for j, s in enumerate(c["series"]):
        for i, v in enumerate(s["y"]):
            if v is None:
                continue
            x, y, z = sx(i) + (j - m / 2) * bw + 1, sy(v), sy(0)
            w, h = bw - 2, abs(z - y)
            q = min(4, h, w / 2)
            d = f"M{x:.1f} {z:.1f}V{y + q:.1f}q0 {-q:.1f} {q:.1f} {-q:.1f}h{w - 2 * q:.1f}q{q:.1f} 0 {q:.1f} {q:.1f}V{z:.1f}z" \
                if v >= 0 else f"M{x:.1f} {z:.1f}H{x + w:.1f}V{y:.1f}H{x:.1f}z"
            tip = f"{c['names'][i]}\n{s['name']}: {fmt(v)}"
            top = y
            err = ""
            if "low" in s and s["low"][i] is not None:
                a, b, mid = sy(s["low"][i]), sy(s["high"][i]), x + w / 2
                err = f'<path d="M{mid:.1f} {a:.1f}V{b:.1f}M{mid - 4:.1f} {a:.1f}h8M{mid - 4:.1f} {b:.1f}h8" stroke="var(--ink)" stroke-width="1.5" fill="none" pointer-events="none"/>'
                tip += f" ({fmt(s['low'][i])} to {fmt(s['high'][i])})"
                top = min(top, b)
            out.append(f'<path d="{d}" fill="var(--c{min(j + 1, 8)})" data-t="{esc(tip)}"/>{err}')
            if n * m <= 14:
                out.append(f'<text class="v" x="{x + w / 2:.1f}" y="{top - 5:.1f}" text-anchor="middle">{fmt(v) if m == 1 else _short(v)}</text>')
    if c.get("target") is not None:
        y = sy(c["target"])
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="var(--mute)" stroke-width="1.5" stroke-dasharray="6 4"/>'
                   f'<text class="g" x="{W - R}" y="{y - 5:.1f}" text-anchor="end">Target: {fmt(c["target"])}</text>')
    return _legend([(s["name"], f"var(--c{min(j + 1, 8)})") for j, s in enumerate(c["series"])]) + \
        f'<div class="wide"><svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(c["title"])}">{"".join(out)}</svg></div>'


def _heat(c) -> str:
    x, y, z = np.array(c["x"]), np.array(c["y"]), np.array([[np.nan if v is None else v for v in r] for r in c["z"]], float)
    good = z[np.isfinite(z)]
    lo = c["lo"] if c.get("lo") is not None else float(np.percentile(good, 2)) if good.size else 0.0
    hi = c["hi"] if c.get("hi") is not None else float(np.percentile(good, 98)) if good.size else 1.0
    hi = hi if hi > lo else lo + 1
    dx, dy = (x[1] - x[0] if len(x) > 1 else 1), (y[1] - y[0] if len(y) > 1 else 1)
    wide, high = len(x) * dx, len(y) * dy
    s = min((W - L - R) / wide, 560 / high)
    h = high * s
    X, Y = lambda v: L + (v - x[0] + dx / 2) * s, lambda v: T + h - (v - y[0] + dy / 2) * s
    n = len(RAMP_LIGHT)
    edge = [lo + (hi - lo) * i / n for i in range(n + 1)]
    tips = {q: f' data-t="{fmt(edge[i])} to {fmt(edge[i + 1])} {esc(c["unit"])}"' for i, q in enumerate(RAMP_LIGHT)}
    out = []
    for j, yy in enumerate(y):                      # neighbours of one colour become one rectangle
        i = 0
        while i < len(x):
            v = z[j, i]
            col = "var(--wall)" if np.isnan(v) else RAMP_LIGHT[int(np.clip((v - lo) / (hi - lo) * n, 0, n - 1))]
            k = i
            while k + 1 < len(x):
                q = z[j, k + 1]
                if (np.isnan(q) and col == "var(--wall)") or (not np.isnan(q) and not np.isnan(v) and
                                                              RAMP_LIGHT[int(np.clip((q - lo) / (hi - lo) * n, 0, n - 1))] == col):
                    k += 1
                else:
                    break
            a = X(x[i] - dx / 2)
            out.append(f'<rect x="{a:.1f}" y="{Y(yy + dy / 2):.1f}" width="{(k - i + 1) * dx * s + .4:.1f}" height="{dy * s + .4:.1f}" fill="{col}"{tips.get(col, "")}/>')
            i = k + 1
    for p in c["points"]:
        for i, (a, b) in enumerate(zip(p["x"], p["y"])):
            out.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="10" fill="var(--c2)" stroke="var(--card)" stroke-width="2" '
                       f'data-t="{esc(p["name"])} {i + 1}\n{fmt(a)}, {fmt(b)} m"/><text x="{X(a):.1f}" y="{Y(b) + 4:.1f}" text-anchor="middle" '
                       f'style="fill:#191919;font-weight:600" pointer-events="none">{i + 1}</text>')
    for v in ticks(float(x[0]), float(x[-1]), 6):
        out.append(f'<text x="{X(v):.1f}" y="{T + h + 17:.1f}" text-anchor="middle">{_tick(v)}</text>')
    for v in ticks(float(y[0]), float(y[-1]), 6):
        out.append(f'<text x="{L - 7}" y="{Y(v) + 4:.1f}" text-anchor="end">{_tick(v)}</text>')
    key = "".join(f'<rect x="{L + i * 34}" y="{T + h + 30:.1f}" width="33" height="10" fill="{q}"/>' for i, q in enumerate(RAMP_LIGHT))
    key += f'<text x="{L}" y="{T + h + 55:.1f}">{fmt(lo)}</text><text x="{L + n * 34}" y="{T + h + 55:.1f}" text-anchor="end">{fmt(hi)} {esc(c["unit"])}</text>'
    if np.isnan(z).any():
        key += f'<rect x="{L + n * 34 + 24}" y="{T + h + 30:.1f}" width="12" height="10" fill="var(--wall)"/><text x="{L + n * 34 + 42}" y="{T + h + 39:.1f}">Buildings</text>'
    return f'<div class="wide"><svg viewBox="0 0 {W} {T + h + 62:.0f}" role="img" aria-label="{esc(c["title"])}">{"".join(out)}{key}</svg></div>'


def rows_of(c) -> list:
    """A chart as table rows, the head first."""
    if c["kind"] == "lines":
        ci = any("low" in s for s in c["series"])
        out = [["series", c["xlabel"], c["ylabel"], *(["low", "high"] if ci else [])]]
        for s in c["series"]:
            n = len(s["x"])
            out += [[s["name"], a, b, *([lo, hi] if ci else [])] for a, b, lo, hi in
                    zip(s["x"], s["y"], s.get("low", [None] * n), s.get("high", [None] * n))]
        return out
    if c["kind"] == "bars":
        head, cols = [""], []
        for s in c["series"]:
            head.append(s["name"])
            cols.append(s["y"])
            if "low" in s:
                head += [f"{s['name']}, low", f"{s['name']}, high"]
                cols += [s["low"], s["high"]]
        return [head] + [[n, *(q[i] for q in cols)] for i, n in enumerate(c["names"])]
    return [[f"{c['ylabel']} \\ {c['xlabel']}", *c["x"]]] + [[y, *r] for y, r in zip(c["y"], c["z"])]


def _table(rows, most=None) -> str:
    left = [all(isinstance(q[j], str) and not re.match(r"^[\d\s.,<>+−–%-]*(\(|$)", q[j]) for q in rows[1:]) for j in range(len(rows[0]))]
    tag = lambda j: ' class="t"' if left[j] else ""
    cell = lambda v: "" if v is None else fmt(v) if isinstance(v, float) else esc(v)
    body = "".join("<tr>" + "".join(f"<td{tag(j)}>{cell(v)}</td>" for j, v in enumerate(r)) + "</tr>" for r in rows[1:][:most])
    return '<div class="wide"><table><thead><tr>' + "".join(f"<th{tag(j)}>{esc(v)}</th>" for j, v in enumerate(rows[0])) + f"</tr></thead><tbody>{body}</tbody></table></div>"


def html(r) -> str:
    """The report of a :class:`~propagon.studies.StudyResult` as an HTML page."""
    out = [f"<h1>{esc(r.question)}</h1><div class='mute'>{esc(r.about)}</div>"]
    if r.quick:
        out.append("<p class='quick'>This was a quick run with few users and repeats. Use it for a first look, and run the study "
                   "without the quick option before you decide anything.</p>")
    out.append(f"<p class='answer'>{esc(r.answer)}</p>")
    if r.kpis:
        out.append("<div class='tiles'>" + "".join(f"<div class='card'><small>{esc(a)}</small><b>{esc(b)}</b></div>" for a, b in r.kpis) + "</div>")
    if r.notes:
        out += [f"<p>{esc(n)}</p>" for n in r.notes]
    draw = dict(lines=_lines, bars=_bars, heat=_heat)
    if r.charts:
        out.append("<h2>Results</h2>")
    for c in r.charts:
        note = f"<small>{esc(c['note'])}</small>" if c.get("note") else ""
        more = "" if c["kind"] == "heat" else f"<details><summary>The numbers</summary>{_table(rows_of(c))}</details>"
        out.append(f"<div class='card'><h3>{esc(c['title'])}</h3>{draw[c['kind']](c)}{note}{more}</div>")
    for t in r.tables:
        out.append(f"<div class='card'><h3>{esc(t['title'])}</h3>{_table([t['head'], *t['rows']])}</div>")
    for head, items in (("What this assumes", r.assumptions), ("What it does not tell you", r.limits)):
        if items:
            out.append(f"<h2>{head}</h2><ul>" + "".join(f"<li>{esc(i)}</li>" for i in items) + "</ul>")
    out.append(f"<h2>Run it again</h2><p>Save this as <code>{esc(r.study)}.toml</code>, change what you like and run "
               f"<code>propagon study run {esc(r.study)}.toml</code>.</p><details><summary>The setup of this run</summary><pre>{esc(r.setup())}</pre></details>")
    out.append(f"<p class='mute'><small>Propagon {esc(r.version)}, {r.repeats} {'repeat' if r.repeats == 1 else 'repeats'}, seed {r.seed}, {fmt(r.seconds)} s. "
               "Powered by JuliaSpace LLC.</small></p>")
    return ("<!DOCTYPE html>\n<html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{esc(r.question)}</title><style>{_CSS}</style></head><body><main>{''.join(out)}</main><div id='tip'></div>"
            f"<script>{_JS}</script></body></html>\n")


def csv_files(r, folder) -> list:
    """One CSV per chart and table in ``folder``; returns the names."""
    names = []
    for title, rows in [(c["title"], rows_of(c)) for c in r.charts] + [(t["title"], [t["head"], *t["rows"]]) for t in r.tables]:
        base = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "data"
        name, n = base + ".csv", 1
        while name in names:
            n += 1
            name = f"{base}_{n}.csv"
        with open(folder / name, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        names.append(name)
    return names
