"""Where the 200 m height map of Mars is wrong: writes propagon/data/mars_200m_wrong.json.

    python tools/make_mars_wrong_areas.py              # reads both maps of the whole planet once (13 GB, about 5 minutes)

The map "mars-200m" joins heights from pictures of ESA's Mars Express (HRSC) with
those of NASA's laser altimeter (MOLA). Whole strips of pictures in it are wrong, with
false hills and holes of 100 m and more; Gusev crater, where Spirit landed, lies in one.
"mars-463m" holds the laser's heights alone. Both maps are averaged over cells of 1/16
degree (3.7 km). Two kinds of areas are marked:

- strips: the difference of the maps, over one degree, is more than twice what the noise
  of the pictures and the steepness of the ground explain;
- smooth land where the pictures show hills that the laser does not see: within a cell
  they are rougher by more than 8 m, and the land itself by less than 30 m."""
import base64
import json
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from propagon.planets import HEIGHT_MAPS, MARS
from propagon.terrain import geotiff_info

FILE = Path(__file__).resolve().parents[1] / "propagon" / "data" / "mars_200m_wrong.json"
CELLS, OUT = 16, 8                                                               # cells per degree: of the comparison, of the list
NOISE, STEEP, LIMIT = 8.0, 0.3, 2.0                                              # m of the pictures, share of the relief, how many times more is wrong
SMOOTH = 30.0                                                                    # m: smooth land


def averages(name, rows=32):
    """Mean and spread of a global map in cells of 1/16 degree, read as a stream."""
    url, i = HEIGHT_MAPS[name].url, geotiff_info(HEIGHT_MAPS[name].url)
    width, height, starts = i["width"], i["height"], np.asarray(i["tags"][273], np.int64)
    if i["compression"] != 1 or i["rows_per_strip"] != 1 or np.any(np.diff(starts) != 2 * width):
        raise ValueError("expected an uncompressed map in one piece")
    degree = i["dx"] * (1 if i["metres"] != 1 else np.degrees(1 / MARS.equatorial_radius))
    column = np.minimum((np.arange(width) + 0.5) * degree * CELLS, 360 * CELLS - 1).astype(int)
    row = np.minimum((np.arange(height) + 0.5) * degree * CELLS, 180 * CELLS - 1).astype(int)
    first, sums = np.searchsorted(column, np.arange(360 * CELLS)), np.zeros((3, 180 * CELLS, 360 * CELLS))

    def read(r):
        end = min(r + rows, height)
        ask = urllib.request.Request(url, headers={"Range": f"bytes={starts[r]}-{starts[end - 1] + 2 * width - 1}"})
        for wait in (1, 3, 9, 27):
            try:
                raw = urllib.request.urlopen(ask, timeout=120).read()
                break
            except OSError:
                time.sleep(wait)
        z = np.frombuffer(raw, i["dtype"]).reshape(end - r, width).astype(float)
        good = z > -32000
        return r, end, [np.add.reduceat(np.where(good, q, 0.0), first, 1) for q in (1.0, z, z * z)]
    with ThreadPoolExecutor(12) as pool:
        for a in range(0, height, 48 * rows):
            for r, end, parts in pool.map(read, range(a, min(a + 48 * rows, height), rows)):
                for total, part in zip(sums, parts):
                    np.add.at(total, row[r:end], part)
            print(f"{name}: {min(a + 48 * rows, height)} of {height} rows", flush=True)
    n, s, q = sums
    return s / n, np.sqrt(np.maximum(q / n - (s / n) ** 2, 0))


def around(z, n=17):
    """Mean over n x n cells, across the edge at 180 degrees."""
    h = n // 2
    c = np.pad(np.pad(np.pad(z, ((0, 0), (h, h)), "wrap"), ((h, h), (0, 0)), "edge").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / n ** 2


def wrong_areas(pictures, rough_pictures, laser, rough):
    """The areas, from mean and spread of both maps in the cells."""
    east = np.roll(laser, -1, 1) - np.roll(laser, 1, 1)
    north = np.zeros_like(laser)
    north[1:-1] = laser[2:] - laser[:-2]
    relief = (east ** 2 + north ** 2) / 8 + rough ** 2
    strips = around((pictures - laser) ** 2) > LIMIT ** 2 * (NOISE ** 2 + STEEP ** 2 * around(relief))
    noisy = (around(rough_pictures ** 2 - rough ** 2, 5) > NOISE ** 2) & (around(relief, 5) < SMOOTH ** 2)
    return strips | (around(noisy.astype(float), 5) > 0.5)                       # without crumbs


def write(pictures, rough_pictures, laser, rough):
    k = CELLS // OUT
    marked = wrong_areas(pictures, rough_pictures, laser, rough).reshape(180 * OUT, k, 360 * OUT, k).mean((1, 3)) >= 0.5
    share = (marked * np.cos(np.radians(90 - (np.arange(180 * OUT) + 0.5) / OUT))[:, None]).sum() / (360 * OUT * 180 * OUT * 2 / np.pi)
    FILE.write_text(json.dumps({
        "about": "Areas where the height map mars-200m (HRSC and MOLA) is wrong, by comparison with mars-463m (MOLA); made by tools/make_mars_wrong_areas.py",
        "rows": 180 * OUT, "columns": 360 * OUT, "share": round(float(share), 4),
        "cells": base64.b64encode(zlib.compress(np.packbits(marked).tobytes(), 9)).decode()}, indent=1) + "\n")
    print(f"{100 * share:.1f} % of Mars marked, {FILE.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    write(*averages("mars-200m"), *averages("mars-463m"))
