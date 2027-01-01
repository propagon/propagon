"""Photons that a flash needs in pulse position modulation, for ``propagon.laser.photons_needed``.

    python tools/make_ppm_table.py            # writes propagon/data/ppm_photons.json, about a minute
    python tools/make_ppm_table.py --check    # compares the formula of the capacity with random draws, and the table with the formula between its points

For every order, code rate and number of noise photons per slot: the number of signal photons in the flash at which ``propagon.laser.ppm_capacity`` reaches
``code rate * log2(order)``, in dB.
"""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from propagon.laser import photons_needed, ppm_capacity

FILE = Path(__file__).resolve().parents[1] / "propagon" / "data" / "ppm_photons.json"
ORDERS, CODES = (4, 8, 16, 32, 64, 128, 256), (1 / 3, 1 / 2, 2 / 3)
NOISE = np.arange(-5.0, 3.01, 0.25)                                                 # logarithm of the photons per slot


def needed(order, code, noise):
    """Signal photons in dB, by the rule of false position in the logarithm."""
    want = code * math.log2(order)

    def miss(x):
        return ppm_capacity(order, 10 ** (x / 10), noise) - want
    a = 10 * math.log10(-math.log(1 - code)) - 0.01                                 # without noise
    b = a + 1.0
    while miss(b) < 0:
        a, b = b, b + 2.0
    fa, fb = miss(a), miss(b)
    for _ in range(60):
        c = b - fb * (b - a) / (fb - fa) if abs(fb - fa) > 1e-12 else (a + b) / 2
        c = min(max(c, a + 0.02 * (b - a)), b - 0.02 * (b - a))
        fc = miss(c)
        a, fa, b, fb = (c, fc, b, fb) if fc < 0 else (a, fa, c, fc)
        if b - a < 1e-3 or abs(fc) < 1e-6:
            break
    return (a + b) / 2 if b - a < 1e-3 else c


def row(job):
    order, code = job
    return [round(needed(order, code, 10 ** x), 3) for x in NOISE]


def make():
    jobs = [(m, c) for m in ORDERS for c in CODES]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(row, jobs))
    table = {str(m): rows[3 * k:3 * k + 3] for k, m in enumerate(ORDERS)}
    text = json.dumps(dict(about="signal photons per flash in dB that a code needs, over the logarithm of the noise photons per slot; made by tools/make_ppm_table.py",
                           noise=NOISE.tolist(), codes=CODES, photons_db=table), separators=(",", ":"))
    FILE.write_text(text + "\n", encoding="utf-8")
    print(f"{FILE}: {len(text) / 1e3:.1f} kB")


def drawn(order, signal, noise, draws=200000):
    """Capacity from random counts."""
    g, r = np.random.default_rng(1), math.log1p(signal / noise)
    flash, others = g.poisson(signal + noise, draws), g.poisson(noise, (draws, order - 1))
    return math.log2(order) - np.log2(1 + np.exp((others - flash[:, None]) * r).sum(1)).mean()


def check():
    worst = max(abs(ppm_capacity(*q) - drawn(*q)) for q in ((16, 0.976, 0.00605), (64, 2.787, 0.05), (64, 1.715, 0.2), (256, 2.573, 0.9), (16, 9.0, 5.0), (4, 0.5, 0.01)))
    print(f"formula against random draws: {worst:.4f} bit at most")
    worst = max(abs(10 * math.log10(photons_needed(m, c, 10 ** x)) - needed(m, c, 10 ** x)) for m, c in ((4, 1 / 2), (16, 2 / 3), (128, 1 / 3)) for x in np.arange(-4.875, 2.9, 0.75))
    print(f"table against formula between its points: {worst:.3f} dB at most")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check() if p.parse_args().check else make()
