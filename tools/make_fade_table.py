"""How much of the reserve for fading near the Sun is left when a block of the code lasts as long as several fades.

    python tools/make_fade_table.py            # writes propagon/data/fade_margin.json, about ten minutes
    python tools/make_fade_table.py --check    # compares it with random draws of the fading

A link past the Sun is a steady wave plus a scattered one whose spectrum is a bell curve that holds half of its power within a width B
(``propagon.spaceweather.spectral_broadening``). At the low rates of deep space a code block survives when its mean power is high enough, so what counts
is the mean over the block and not the lowest moment. The scattered wave over the block is a sum of independent parts, the
eigenvectors of its correlation, and the mean power a sum of squares with known weights. Its distribution follows from the
moment generating function by an integral along a line through the saddle point. The table holds the margin in dB over the margin of a block that is much
shorter than a fade, for the index m, the span (duration of the block times B) and the share of the blocks that may be lost.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parents[1] / "propagon" / "data" / "fade_margin.json"
INDEX = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
SPAN = (0.003, 0.01, 0.03, 0.055, 0.1, 0.17, 0.25, 0.4, 0.6, 0.9, 1.3, 2.0, 3.0, 5.0, 10.0, 25.0, 100.0)
OUTAGE = (0.001, 0.003, 0.01, 0.03, 0.1)


def parts(m, span):
    """Mean power of a block as ``rest + sum |sqrt(q_k) + sqrt(w_k) g_k|^2``: weights w, steady shares q and the rest."""
    steady, n = math.sqrt(max(1 - m * m, 0.0)), int(max(48, 12 * span + 32))
    t = (np.arange(n) + 0.5) / n * span
    w, v = np.linalg.eigh(np.exp(-2 * (np.pi / 1.349 * (t[:, None] - t)) ** 2) / n)
    k = w > 1e-10
    q = steady * v[:, k].sum(0) ** 2 / n
    return w[k] * (1 - steady), q, max(steady - q.sum(), 0.0)


def below(x, w, q, rest):
    """Probability that the mean power stays below ``x`` (less than its mean 1)."""
    y = x - rest
    if y <= 0:
        return 0.0
    lo, hi = -1e9, 0.0                                                             # the saddle point: slope of the logarithm of the function = y
    for _ in range(200):
        c = -math.sqrt(-lo * -hi) if hi < -1e-6 else (lo + hi) / 2 if lo > -1e-6 else -math.sqrt(-lo * 1e-6)
        z = 1 - c * w
        if float(np.sum(w / z + q / z ** 2)) > y:
            hi = c
        else:
            lo = c
        if abs(hi - lo) < 1e-9 * abs(lo):
            break
    z = 1 - c * w
    wide = 1 / math.sqrt(float(np.sum(w ** 2 / z ** 2 + 2 * q * w / z ** 3)))
    many = float(w.sum() ** 2 / np.sum(w ** 2)) > 4                                 # with several parts the function falls quickly
    v = wide * np.sinh(np.linspace(0, math.asinh(200.0 if many else 3e4), 801 if many else 6001))
    t = c + 1j * v[:, None]
    f = np.exp(((t * q) / (1 - t * w) - np.log(1 - t * w)).sum(1) - t[:, 0] * y) / -t[:, 0]
    return float(np.sum(0.5 * (f.real[1:] + f.real[:-1]) * np.diff(v))) / math.pi


def margins(m, span):
    """dB below the mean that hold for all but the shares ``OUTAGE`` of the blocks."""
    p = parts(m, span)
    db = np.linspace(0.0, 35.0 if span < 0.5 else 14.0 if span < 2 else 6.0, 141)
    f = np.array([below(10 ** (-d / 10), *p) for d in db[1:]])
    ok = f > 1e-7
    return np.interp(np.log(OUTAGE), np.log(f[ok])[::-1], db[1:][ok][::-1])


def small(span):
    """Limit for weak fading: the spread of the mean over the block against that of the wave."""
    x = math.pi * math.sqrt(2) / 1.349 * span                                       # correlation exp(-(x tau)^2)
    return math.sqrt((math.sqrt(math.pi) * x * math.erf(x) + math.exp(-x * x) - 1) / x ** 2)


def make():
    from propagon.spaceweather import fade_margin
    left = np.empty((len(OUTAGE), len(INDEX), len(SPAN)))
    for j, m in enumerate(INDEX):
        for k, span in enumerate(SPAN):
            left[:, j, k] = small(span) if m == 0 else margins(m, span) / [fade_margin(m, o) for o in OUTAGE]
        print(m, left[2, j].round(3))
    text = json.dumps(dict(about="margin for the mean power of a code block over the margin for its lowest moment; made by tools/make_fade_table.py",
                           index=INDEX, span=SPAN, outage=OUTAGE, left=left.round(4).tolist()), separators=(",", ":"))
    FILE.write_text(text + "\n", encoding="utf-8")
    print(f"{FILE}: {len(text) / 1e3:.0f} kB")


def check(draws=400000):
    from propagon.spaceweather import fade_margin
    rng, worst = np.random.default_rng(3), 0.0
    for m in (0.15, 0.45, 0.75, 1.0):
        for span in (0.05, 0.2, 0.5, 1.6, 7.0):
            w, q, rest = parts(m, span)
            p = np.full(draws, rest)
            for a, b in zip(w, q):
                p += (math.sqrt(b) + math.sqrt(a / 2) * rng.standard_normal(draws)) ** 2 + a / 2 * rng.standard_normal(draws) ** 2
            drawn, ours = -10 * np.log10(np.quantile(p, [0.01, 0.1])), [fade_margin(m, o, span) for o in (0.01, 0.1)]
            worst = max(worst, float(np.abs(drawn - ours).max()))
            print(f"index {m}, span {span}: 1 % of the blocks {drawn[0]:.2f} dB, table {ours[0]:.2f}; 10 % {drawn[1]:.2f} dB, table {ours[1]:.2f}")
    print(f"largest difference {worst:.2f} dB")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--check", action="store_true")
    check() if a.parse_args().check else make()
