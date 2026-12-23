"""Field measurements next to a coverage map: read a table of places and signal levels, compare, save."""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import numpy as np

from propagon.scene import enu_from_latlon

from .studies import cdf, fmt, lines

MOST = 500_000                                     # rows
FEW = 5                                            # cells: fewer say nothing
LAT = ("latitude", "lat", "gpslat", "gpslatitude", "ylat")
LON = ("longitude", "lon", "lng", "long", "gpslon", "gpslongitude", "xlon")
EAST, NORTH = ("x", "xm", "east", "eastm", "easting"), ("y", "ym", "north", "northm", "northing")
LEVEL = ("rsrp", "ssrsrp", "nrrsrp", "ltersrp", "rscp", "rxpower", "receivedpower", "power", "rss", "rssi", "rxlev", "signal", "signalstrength", "level", "dbm", "measured")


def _plain(name) -> str:
    """A column name without case, units and signs: ``SS-RSRP (dBm)`` is ``ssrsrp``."""
    name = re.sub(r"\(.*?\)|\[.*?\]", "", str(name).lower())
    short = re.sub(r"[^a-z0-9]", "", name)
    return re.sub(r"(?<=[a-z])dbm$", "", short) or short


def _number(text, comma) -> float:
    text = text.strip()
    try:
        return float(text.replace(",", ".") if comma else text)
    except ValueError:
        return np.nan


def read(path, origin=None) -> dict:
    """The measurements of a CSV file in metres of the map. ``origin``: latitude and longitude of the map's zero."""
    path = Path(path)
    raw = path.read_bytes()
    for coding in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            text = raw.decode(coding)
            break
        except UnicodeError:
            continue
    head = next((q for q in text.splitlines() if q.strip()), "")
    mark = max(";\t,", key=head.count)
    rows = [r for r in csv.reader(io.StringIO(text, newline=""), delimiter=mark) if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError(f"{path.name} has no table. The first line must name the columns")
    if len(rows) > MOST + 1:
        raise ValueError(f"{path.name} has {len(rows) - 1:,} rows. Up to {MOST:,} fit here")
    names = [_plain(c) for c in rows[0]]

    def column(known):
        return next((names.index(k) for k in known if k in names), None)
    lat, lon, x, y, level = map(column, (LAT, LON, EAST, NORTH, LEVEL))
    globe = lat is not None and lon is not None
    if level is None or not (globe or (x is not None and y is not None)):
        what = "the signal level (such as rsrp, rssi or power)" if level is None else "the place (latitude and longitude, or x and y in metres)"
        raise ValueError(f"{path.name} has no column for {what}. Its columns are: {', '.join(c.strip() for c in rows[0])[:200]}")
    if globe and origin is None:
        raise ValueError("This map has no place on Earth, but the file has latitudes and longitudes. Use a real map, or columns x and y in metres")
    a, b = (lat, lon) if globe else (x, y)
    need, comma = max(a, b, level), mark != ","
    v = np.array([[_number(r[k], comma) for k in (a, b, level)] if len(r) > need else [np.nan] * 3 for r in rows[1:]])
    ok = np.isfinite(v).all(1) & (v[:, 2] > -200) & (v[:, 2] < 100)
    if globe:
        ok &= (np.abs(v[:, 0]) <= 90) & (np.abs(v[:, 1]) <= 180)
    if not ok.any():
        raise ValueError(f"{path.name} has no row with a place and a signal level in dBm")
    p = v[ok]
    if globe:
        p[:, 0], p[:, 1] = enu_from_latlon(p[:, 0].copy(), p[:, 1].copy(), origin)
    if ok.sum() > 1 and np.median(p[:, 2]) > 0:
        raise ValueError(f"The levels in the column {rows[0][level].strip()} are above 0. They must be in dBm, such as -95")
    return dict(name=path.name, level=rows[0][level].strip(), x=np.round(p[:, 0], 2).tolist(), y=np.round(p[:, 1], 2).tolist(),
                dbm=np.round(p[:, 2], 2).tolist(), skipped=int((~ok).sum()))


def compare(measured: dict, cover: dict) -> dict:
    """Measured levels against the received power of a coverage map. All measurements in one cell of the
    map are averaged (as power) first, which takes out most of the fast fading."""
    x, y, dbm = (np.asarray(measured[k], float) for k in ("x", "y", "dbm"))
    gx, gy = np.asarray(cover["x"], float), np.asarray(cover["y"], float)
    z = np.array([[np.nan if v is None else v for v in row] for row in cover["layers"]["power"]], float)
    if len(gx) < 2 or len(gy) < 2:
        raise ValueError("The coverage map needs at least two points in each direction")
    i, j = (np.rint((v - g[0]) / ((g[-1] - g[0]) / (len(g) - 1))).astype(int) for v, g in ((x, gx), (y, gy)))
    on = (i >= 0) & (j >= 0) & (i < len(gx)) & (j < len(gy))
    cell = np.where(on, j * len(gx) + i, -1)
    cells, back = np.unique(cell[on], return_inverse=True)
    n = np.bincount(back)
    mean = 10 * np.log10(np.bincount(back, 10 ** (dbm[on] / 10)) / n) if len(cells) else np.zeros(0)
    sim = z.ravel()[cells]
    ok = np.isfinite(sim)
    m, s, e = mean[ok], sim[ok], sim[ok] - mean[ok]
    used = np.zeros(len(x), bool)
    used[np.nonzero(on)[0]] = ok[back] if len(cells) else False
    diff = np.full(len(x), np.nan)
    diff[used] = z.ravel()[cell[used]] - dbm[used]
    notes = []
    if (~on).sum():
        notes.append(f"{(~on).sum():,} of {len(x):,} measurements are outside the coverage map.")
    if (on & ~used).sum():
        notes.append(f"{(on & ~used).sum():,} measurements are in buildings or where the simulation finds no signal. They are left out.")
    out = dict(notes=notes, cells=int(ok.sum()), used=int(used.sum()), kpis=[], charts=[], shift=None,
               difference=[None if not np.isfinite(v) else round(float(v), 1) for v in diff])
    if ok.sum() < FEW:
        notes.insert(0, f"Only {int(ok.sum())} cells of the map have a measurement and a simulated level. At least {FEW} are needed to compare.")
        return out
    bias, spread = float(e.mean()), float(e.std())
    r = float(np.corrcoef(m, s)[0, 1]) if m.std() > 0 and s.std() > 0 else np.nan
    sign = lambda v: ("+" if v > 0 else "") + fmt(v).replace("-", "\u2212")  # noqa: E731
    out["shift"] = round(-bias, 1)
    out["kpis"] = [["mean difference", f"{sign(bias)} dB"], ["RMS error", f"{fmt(np.sqrt(np.mean(e ** 2)))} dB"], ["spread without the mean", f"{fmt(spread)} dB"],
                   ["correlation", "none" if not np.isfinite(r) else f"{r:.2f}"], ["map cells compared", f"{int(ok.sum()):,}"]]
    k = np.linspace(0, len(m) - 1, min(len(m), 1500)).astype(int)
    ends = [float(min(m.min(), s.min())), float(max(m.max(), s.max()))]
    out["charts"] = [lines("Simulated against measured", "Measured (dBm)", "Simulated (dBm)", [("Map cells", m[k], s[k], "dots"), ("Equal", ends, ends, "dash")]),
                     cdf("Size of the difference", "dB", [("As simulated", np.abs(e)), ("Without the mean", np.abs(e - bias))])]
    return out


def save(path, measured: dict, difference) -> None:
    """The measurements with the simulated level and the difference in each place."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["x_m", "y_m", "measured_dbm", "simulated_dbm", "simulated_minus_measured_db"])
        for x, y, v, d in zip(measured["x"], measured["y"], measured["dbm"], difference):
            w.writerow([x, y, v, *(("", "") if d is None else (round(v + d, 1), d))])
