"""The Link and System workspaces: a catalog of studies.

A study is a function ``(p, ctx) -> result`` with a form. ``p`` holds the values of
the form; ``ctx.map`` spreads work over the processor cores and moves the progress
bar. The result is plain data that the window draws: ``kpis``, ``charts``,
``tables``, ``notes`` and ``files``. Every number comes from the public ``propagon`` package.
"""
from __future__ import annotations

import base64
import csv
import importlib
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np

GROUPS = {"link": ("link",), "system": ("system", "stack", "streets", "bench")}
# how the list on the left is grouped
SECTIONS = {
    "link": {"Performance": ("coded", "adaptation", "harq", "conformance"),
             "Signals and coding": ("modulation", "codes", "estimation", "waveforms", "filtered", "noma"),
             "Antennas and beams": ("mimo", "precoding", "beams", "ris"),
             "Radio hardware": ("amplifier", "impairments"),
             "Sensing, satellites and AI": ("sensing", "satellite", "neural")},
    "system": {"Networks": ("layout", "city", "random", "planning", "calibration"),
               "Capacity and traffic": ("scheduling", "xr", "carriers", "edge"),
               "Antennas and spectrum": ("mumimo", "cellfree", "beamai", "duplex"),
               "Movement and satellites": ("mobility", "sidelink", "satellites", "drones"),
               "Energy and 6G": ("energy", "imt2030"),
               "Phones and apps": ("apps", "webpage", "queues", "drive", "sleep"),
               "Protocols and control": ("latency", "connect", "rush", "slices", "protocols"),
               "Data for machine learning": ("streets", "dataset", "benchmark")},
}
_CATALOG: dict[str, "Study"] = {}


# --------------------------------------------------------------------------- #
# forms
# --------------------------------------------------------------------------- #
def number(key, label, value, lo=None, hi=None, unit="", integer=False, when=None, hint=""):
    return dict(key=key, label=label, type="number", value=value, min=lo, max=hi, unit=unit, integer=integer,
                when=when, hint=hint)


def whole(key, label, value, lo=0, hi=None, unit="", when=None, hint=""):
    return number(key, label, value, lo, hi, unit, True, when, hint)


def choice(key, label, value, options, when=None, hint=""):
    """``options``: a dict value -> text, or a list of values shown as they are."""
    if not isinstance(options, dict):
        options = {o: str(o) for o in options}
    return dict(key=key, label=label, type="choice", value=value, options=[[k, v] for k, v in options.items()],
                when=when, hint=hint)


def numbers(key, label, value, lo=None, hi=None, unit="", when=None, hint="", most=40):
    """A list of numbers typed as ``1, 2, 5`` or as a range ``0:2:10`` (from:step:to)."""
    return dict(key=key, label=label, type="numbers", value=value, min=lo, max=hi, unit=unit, when=when,
                hint=hint, most=most)


def several(key, label, value, options, when=None):
    """Check boxes: a list of the chosen values."""
    return dict(key=key, label=label, type="several", value=list(value), options=[[k, v] for k, v in options.items()],
                when=when, hint="")


def file(key, label, kind, when=None):
    """A file on this computer; empty when none is chosen. ``kind``: what the dialog shows, like ``Predictions (*.npz)``."""
    return dict(key=key, label=label, type="file", value="", kind=kind, when=when, hint="")


def parse_numbers(text) -> list[float]:
    if isinstance(text, (int, float)):
        return [float(text)]
    if isinstance(text, (list, tuple)):
        return [float(v) for v in text]
    out = []
    for part in re.split(r"[,;\s]+", str(text).strip()):
        if not part:
            continue
        r = [float(v) for v in part.split(":")]
        if len(r) == 1:
            out += r
        elif len(r) in (2, 3):
            a, step, b = (r[0], 1.0, r[1]) if len(r) == 2 else r
            if step == 0 or (b - a) / step < 0 or (b - a) / step > 1000:
                raise ValueError
            out += [round(a + i * step, 9) for i in range(int(math.floor((b - a) / step + 1e-9)) + 1)]
        else:
            raise ValueError
    return out


# --------------------------------------------------------------------------- #
# studies
# --------------------------------------------------------------------------- #
class Study:
    def __init__(self, fn, group, key, title, about, fields, memory):
        self.fn, self.group, self.key, self.title, self.about = fn, group, key, title, about
        self.fields, self.memory = fields, memory

    def describe(self) -> dict:
        return dict(key=self.key, group=self.group, title=self.title, about=self.about, fields=self.fields,
                    section=next(s for s, keys in SECTIONS[self.group].items() if self.key in keys))

    def check(self, values: dict) -> dict:
        """The values of the form with the right types; ``ValueError`` names the field that is wrong."""
        out = {}
        for f in self.fields:
            v = values.get(f["key"], f["value"])
            if f["type"] in ("number", "numbers"):
                try:
                    v = parse_numbers(v)
                except ValueError:
                    raise ValueError(f"{f['label']}: write numbers like 1, 2, 5 or a range like 0:2:10") from None
                if not v:
                    raise ValueError(f"{f['label']} is empty")
                if f["type"] == "numbers" and len(v) > f["most"]:
                    raise ValueError(f"{f['label']}: at most {f['most']} values")
                for x in v:
                    if not math.isfinite(x) or (f["min"] is not None and x < f["min"]) or (f["max"] is not None and x > f["max"]):
                        lim = " and ".join(t for t in ("" if f["min"] is None else f"at least {f['min']:g}",
                                                       "" if f["max"] is None else f"at most {f['max']:g}") if t)
                        raise ValueError(f"{f['label']} must be {lim or 'a number'}")
                if f["type"] == "number":
                    v = int(round(v[0])) if f["integer"] else v[0]
            elif f["type"] == "choice":
                keys = {str(k): k for k, _ in f["options"]}
                if str(v) not in keys:
                    raise ValueError(f"{f['label']}: unknown choice {v!r}")
                v = keys[str(v)]
            elif f["type"] == "file":
                v = str(v or "")
                if v and not Path(v).is_file():
                    raise ValueError(f"{f['label']}: {Path(v).name} is not there any more")
            else:
                v = [k for k, _ in f["options"] if k in v]
                if not v:
                    raise ValueError(f"{f['label']}: choose at least one")
            out[f["key"]] = v
        return out


def study(group, key, title, about, fields, memory=0.4):
    """Register a study. ``memory``: gigabytes one process needs, to limit how many run at once."""
    def add(fn):
        _CATALOG[key] = Study(fn, group, key, title, about, fields, memory)
        return fn
    return add


def catalog() -> dict[str, Study]:
    for modules in GROUPS.values():
        for m in modules:
            importlib.import_module(f"{__name__}.{m}")
    order = [k for sections in SECTIONS.values() for keys in sections.values() for k in keys]
    return {k: _CATALOG[k] for k in sorted(_CATALOG, key=order.index)}


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #
def lines(title, x, y, series, log=False, equal=False, note="", ylim=None):
    """``series``: tuples ``(name, x, y)`` or ``(name, x, y, style)`` with style ``line``, ``dots``, ``dash`` or ``step``."""
    out = []
    for s in series:
        style, v = s[3] if len(s) > 3 else "line", np.array(s[2], float)
        if log:                                    # no error seen: the line falls to the bottom once, then ends
            zero = v <= 0
            v[zero] = np.nan
            if style != "dots":
                v[1:][zero[1:] & ~zero[:-1]] = 0
        out.append(dict(name=str(s[0]), x=_list(s[1]), y=_list(v), style=style))
    return dict(kind="lines", title=title, xlabel=x, ylabel=y, series=out, log=log, equal=equal, note=note, ylim=ylim)


def cdf(title, x, named, n=120, note=""):
    series = []
    for name, v in named:
        v = np.asarray(v, float).ravel()
        v = np.sort(v[np.isfinite(v)])
        if v.size:
            q = np.linspace(0, 1, min(n, max(2, v.size)))
            series.append((name, np.quantile(v, q), 100 * q))
    return lines(title, x, "Share below (%)", series, note=note)


def heat(title, x, y, z, xs, ys, unit="", points=None, equal=True, note=""):
    """``z``: rows from the lowest ``ys`` up."""
    return dict(kind="heat", title=title, xlabel=x, ylabel=y, x=_list(xs), y=_list(ys),
                z=[_list(r, 2) for r in np.asarray(z, float)], unit=unit, equal=equal, note=note,
                points=[dict(name=str(n), x=_list(a), y=_list(b)) for n, a, b in points or []])


def bars(title, y, names, series, note=""):
    return dict(kind="bars", title=title, ylabel=y, names=[str(n) for n in names], note=note,
                series=[dict(name=str(n), y=_list(v)) for n, v in series])


def frames(title, pictures, names, legend=(), note=""):
    """Pictures of the same thing at several moments, ``(height, width, 3)`` bytes each, with a slider."""
    import io

    from PIL import Image
    out = []
    for a in pictures:
        f = io.BytesIO()
        Image.fromarray(np.asarray(a, np.uint8)).save(f, "JPEG", quality=88)
        out.append("data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode())
    h, w = np.shape(pictures[0])[:2]
    return dict(kind="frames", title=title, frames=out, names=list(names), legend=[list(v) for v in legend], width=w, height=h, note=note)


def table(title, head, rows):
    return dict(title=title, head=[str(h) for h in head], rows=[[_cell(c) for c in r] for r in rows])


def _list(a, digits=None):
    a = np.asarray(a, float).ravel()
    if digits is not None:
        return [round(float(v), digits) if np.isfinite(v) else None for v in a]
    return [float(f"{v:.6g}") if np.isfinite(v) else None for v in a]


def _cell(c):
    if isinstance(c, (bool, np.bool_)):
        return "Yes" if c else "No"
    if isinstance(c, (float, np.floating)):
        return fmt(c)
    if isinstance(c, (int, np.integer)):
        return int(c)
    return "" if c is None else str(c)


def fmt(v, digits=3) -> str:
    """A number as people write it: three significant digits, no exponent unless it is tiny."""
    v = float(v)
    if not math.isfinite(v):
        return "–"
    if v == 0:
        return "0"
    if abs(v) < 1e-3:
        return f"{v:.1e}"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.{max(0, digits - 1 - math.floor(math.log10(abs(v))))}f}"


def save(result: dict, folder, files=None) -> list[str]:
    """Write a result as ``result.json``, one CSV per chart and table, and its files (in the folder ``files``)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps({**result, "charts": [c for c in result.get("charts", []) if c["kind"] != "frames"]}, indent=1, allow_nan=False), encoding="utf-8")
    names = ["result.json"]
    for name in result.get("files", []) if files else []:
        shutil.copy2(Path(files) / name, folder / name)
        names.append(name)

    def write(title, rows):
        base = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "data"
        name, n = base + ".csv", 1
        while name in names:
            n += 1
            name = f"{base}_{n}.csv"
        with open(folder / name, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        names.append(name)
    for c in result.get("charts", []):
        if c["kind"] == "lines":
            write(c["title"], [["series", c["xlabel"], c["ylabel"]]] + [[s["name"], x, y] for s in c["series"]
                                                                        for x, y in zip(s["x"], s["y"])])
        elif c["kind"] == "frames":
            base = re.sub(r"[^a-z0-9]+", "_", c["title"].lower()).strip("_")
            for i, f in enumerate(c["frames"]):
                (folder / f"{base}_{i + 1:03d}.jpg").write_bytes(base64.b64decode(f.split(",", 1)[1]))
                names.append(f"{base}_{i + 1:03d}.jpg")
        elif c["kind"] == "bars":
            write(c["title"], [["", *(s["name"] for s in c["series"])]] +
                  [[n, *(s["y"][i] for s in c["series"])] for i, n in enumerate(c["names"])])
        else:
            write(c["title"], [[f"{c['ylabel']} \\ {c['xlabel']}", *c["x"]]] + [[y, *r] for y, r in zip(c["y"], c["z"])])
    for t in result.get("tables", []):
        write(t["title"], [t["head"]] + t["rows"])
    return names
