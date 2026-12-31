#!/usr/bin/env python3
"""Radio noise of thunderstorms from 30 Hz to 500 kHz: figures 1 (curves B and C) and 2 (curves A and B) of Recommendation ITU-R P.372-16 (08/2022).

    curl -L -o p372.pdf 'https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.372-16-202208-S!!PDF-E.pdf'
    python tools/extract_p372_storms.py p372.pdf

The figures are pictures in the PDF. The script finds their grids, follows the two curves from 10 kHz to the left and to the right through the gaps of the
dashes, and writes them, 20 points per decade, to propagon/data/p372_storms.json. Needs PyMuPDF. The reading is good to about 0.5 dB."""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "propagon" / "data" / "p372_storms.json"


def picture(doc, number):
    """Dark points of a figure and its grid lines."""
    page = next(p for p in doc if f"FIGURE {number}\n" in p.get_text().replace(" \n", "\n") and p.get_images() and "Fa" in p.get_text())
    pix = __import__("pymupdf").Pixmap(doc, page.get_images()[0][0])
    dark = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3].mean(2) < 110
    cols, rows = (np.nonzero(dark.sum(k) > 0.6 * dark.sum(k).max())[0] for k in (0, 1))
    return dark, cols, rows


def follow(dark, cols, rows, decades, low, step, start, slope, right):
    """Decade and level of a curve from one side of the figure. ``low``: level of the lowest grid line, ``step``: between grid lines, in dB."""
    lines = [q.mean() for q in np.split(rows, np.nonzero(np.diff(rows) > 1)[0] + 1)]
    pitch = (lines[-1] - lines[0]) / round((lines[-1] - lines[0]) / np.median(np.diff(lines)))         # some lines may be missing
    edge = (cols[0] + 0.5, cols[-1] - 0.5)
    free = [c for c in range(int(edge[0]) + 2, int(edge[1]) - 1) if np.abs(cols - c).min() > 1]
    sign, at, value, out = (1, edge[0], start, []) if right else (-1, edge[1], start, [])
    for c in free[::sign]:
        r = np.nonzero(dark[:, c])[0]
        r = r[np.abs(r[:, None] - rows).min(1) > 1]
        r = r[(r > lines[0]) & (r < lines[-1])]
        if not len(r):
            continue
        runs = [q for q in np.split(r, np.nonzero(np.diff(r) > 1)[0] + 1) if len(q) >= 3]
        want = value + slope * abs(c - at)
        near = min((low + (lines[-1] - q.mean()) / pitch * step for q in runs), key=lambda v: abs(v - want), default=None)
        if near is None or abs(near - want) > 1.5:
            continue
        if len(out) > 4:
            slope = 0.8 * slope + 0.2 * (near - value) / abs(c - at)
        at, value = c, near
        x = decades[0] + (c - edge[0]) / (edge[1] - edge[0]) * (decades[1] - decades[0])
        if (right and near < 12) or (not right and x < 1.4):
            break
        out.append((x, near))
    return np.array(sorted(out))


def main():
    import pymupdf
    doc = pymupdf.open(sys.argv[1])
    one, two = picture(doc, 1), picture(doc, 2)
    curves = dict(loud=(follow(*one, (-1, 4), 120, 20, 173.6, 0.02, False), follow(*two, (4, 8), 0, 20, 172.5, -0.11, True)),
                  quiet=(follow(*one, (-1, 4), 120, 20, 149.2, -0.02, False), follow(*two, (4, 8), 0, 20, 148.5, -0.32, True)))
    f = np.arange(1.5, 5.7001, 0.05)
    out = dict(about="Noise figure Fa in dB of thunderstorms at the surface. From 10 kHz: exceeded in 0.5 percent (loud) and in 99.5 percent (quiet) of all hours at all places; "
                     "below: largest and smallest value expected. Figures 1 and 2 of Recommendation ITU-R P.372-16, read by tools/extract_p372_storms.py.",
               frequency_hz=[float(f"{10 ** v:.4g}") for v in f])
    for name, (a, b) in curves.items():
        print(name, f"{len(a)} points from {10 ** a[0, 0]:.0f} Hz, {len(b)} up to {10 ** b[-1, 0] / 1e3:.0f} kHz; at 10 kHz {a[-1, 1]:.1f} and {b[0, 1]:.1f} dB")
        both = np.concatenate([a, b])
        got = []
        for v in f:                                                                      # a short parabola through the points around
            far = np.abs(both[:, 0] - v)
            near = far < max(0.06, np.sort(far)[9] * 1.001)
            got.append(np.polynomial.Polynomial.fit(both[near, 0] - v, both[near, 1], 2)(0.0))
        out[name] = [round(float(v), 1) for v in got]
    OUT.write_text(json.dumps(out) + "\n")
    print(OUT, len(f))


if __name__ == "__main__":
    main()
