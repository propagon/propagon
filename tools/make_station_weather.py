"""Vapour, clouds and rain over ground stations, from the world maps of the ITU: the numbers for the stations outside NASA's network in ``propagon.deepspace``.

    python tools/make_station_weather.py MAPS

``MAPS``: a folder with the files of these recommendations, unpacked, the inner zip files too. They are free at www.itu.int but may not be passed on, so
only a few numbers for each station are kept here: P.836-6 (vapour), P.840-9 part 1 (liquid water in clouds), P.837-8 (rain of each month), P.1510-1
(temperature of each month) and P.839-4 (height of the rain).

The loss straight up at 32 GHz that is not passed in 90, 95 and 99 % of the time, above that of the median: vapour, plus the root of the squares of clouds and
rain. Rain counts with the rate that P.837-8 gives for the same share of the time, up to the height of P.839-4. The method of P.618-14 for rain is not used: it
scales the rain of 0.01 % of the time and gives rain in 5 % of the time also where it rains in 1 %. At NASA's three stations, where radiometers measured for 9
to more than 20 years, it gives 0.6 dB too much at 95 % and 1.4 dB at 99 % (rms); the way used here is off by 0.04, 0.12 and 0.44 dB at 90, 95 and 99 %."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from propagon import deepspace as ds                                                     # noqa: E402
from propagon.absorption import zenith_attenuation_db                                    # noqa: E402
from propagon.environment import rain_coefficients                                       # noqa: E402

GHZ, SHARES = 32.0, (10, 5, 1)                                                           # % of the time in which the loss is higher
DAYS = (31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_open = {}


def table(name):
    """A map as an array; the file is looked for in all folders below MAPS."""
    if name not in _open:
        path = next(os.path.join(d, f) for d, _, files in os.walk(sys.argv[1]) for f in files if f.lower() == name.lower())
        with open(path) as f:
            _open[name] = np.array([[float(v) for v in line.split()] for line in f if line.strip()])
    return _open[name]


def between(m, lat, lon, top, left, step, down=-1, change=lambda v, i, j: v):
    """The four values around a place, weighted by distance. First row at latitude ``top``, first column at longitude ``left``; ``down``: -1 from north to south."""
    r, c = (lat - top) / (down * step), (lon - left) / step
    i, j = int(r), int(c)
    return sum(wa * wb * change(m[a, b], a, b) for a, wa in ((i, 1 - r + i), (i + 1, r - i)) for b, wb in ((j, 1 - c + j), (j + 1, c - j)))


def vapour(kind, share, lat, lon, height):
    """Density at the ground in g/m3 (``"RHO"``) or the column in kg/m2 (``"V"``) passed in ``share`` % of the time, brought to the ``height`` in km."""
    scale = table(f"VSCH_{share}_v4.txt")
    ground = lambda i, j: between(table("TOPO_0DOT5.txt"), 90 - 1.125 * i, 1.125 * j, 90.5, -0.5, 0.5)
    return between(table(f"{kind}_{share}_v4.txt"), lat, lon % 360, 90, 0, 1.125, change=lambda v, i, j: v * math.exp((ground(i, j) - height) / scale[i, j]))


def cloud_db(share, lat, lon):
    """Loss straight up in clouds, P.840-9 eqs. (2) to (14)."""
    f, t = GHZ, 300 / 273.75 - 1
    e0, e2, fp = 77.66 + 103.3 * t, 3.52, 20.20 - 146 * t + 316 * t * t
    e1, fs = 0.0671 * e0, 39.8 * fp
    im = f * (e0 - e1) / (fp * (1 + (f / fp) ** 2)) + f * (e1 - e2) / (fs * (1 + (f / fs) ** 2))
    re = (e0 - e1) / (1 + (f / fp) ** 2) + (e1 - e2) / (1 + (f / fs) ** 2) + e2
    k = 0.819 * f / (im * (1 + ((2 + re) / im) ** 2))
    k *= 0.1522 * math.exp(-(f + 23.9589) ** 2 / 3.2991e3) + 11.51 * math.exp(-(f - 219.2096) ** 2 / 2.7595e6) - 10.4912
    return k * between(table(f"L_{share}.TXT"), lat, lon, -90, -180, 0.25, down=1)


def rain_db(share, lat, lon, height):
    """Loss straight up in rain: the rate passed in ``share`` % of the time (P.837-8, annex 1) from the ground to the height of the rain (P.839-4)."""
    typical, chance = [], []
    for month, days in enumerate(DAYS, 1):
        celsius = between(table(f"T_Month{month:02d}.TXT"), lat, lon, -90, -180, 0.75, down=1) - 273.15
        mm = between(table(f"MT_Month{month:02d}.TXT"), lat, lon, -90.125, -180.125, 0.25, down=1)
        rate = 0.5874 * math.exp(0.0883 * max(celsius, 0))
        p = 100 * mm / (24 * days * rate)
        typical.append(rate if p <= 70 else mm / (24 * days * 0.7))
        chance.append(min(p, 70))
    rates = np.exp(np.linspace(-9, 6, 6001))
    q = [[0.5 * math.erfc((math.log(r) + 0.7938 - math.log(t)) / 1.26 / math.sqrt(2)) for t in typical] for r in rates]
    over = np.array(q) @ (np.array(DAYS) * chance) / 365.25                              # % of the time with more rain than each rate
    if share >= over[0]:
        return 0.0
    rate = np.exp(np.interp(-share, -over, np.log(rates)))
    k, a = rain_coefficients(GHZ, 90.0, polarization="C")
    top = between(table("h0.txt"), lat, lon % 360, 90, 0, 1.5) + 0.36
    return float(k * rate ** a * max(top - height, 0))


def station(lat, lon, height_m):
    """``(density of the vapour in g/m3 on an average day, (loss in 90, 95, 99 % of the time above that of the median in dB))``."""
    h = height_m / 1e3
    each = (zenith_attenuation_db(GHZ, 8.0, h) - zenith_attenuation_db(GHZ, 2.0, h)) / (12 * math.exp(-h / 2))                                  # dB for 1 kg/m2 of vapour
    wet = [each * (vapour("V", s, lat, lon, h) - vapour("V", 50, lat, lon, h)) for s in SHARES]
    cloud = [cloud_db(s, lat, lon) - cloud_db(50, lat, lon) for s in SHARES]
    return vapour("RHO", 50, lat, lon, h), [w + math.hypot(c, rain_db(s, lat, lon, h)) for w, c, s in zip(wet, cloud, SHARES)]


if __name__ == "__main__":
    miss = []
    for name, place in ds.STATIONS.items():
        density, loss = station(*place)
        kept = ds._WEATHER.get(name)
        print(f"{name:12s} {density:6.2f} g/m3 (kept {ds._VAPOUR.get(name)}), " + " ".join(f"{v:.3f}" for v in loss) + f" dB (kept {kept})")
        if name in ds._NASA:
            miss.append(np.subtract(loss, kept))
    print("against the radiometers of NASA, rms:", np.round(np.sqrt(np.mean(np.square(miss), 0)), 3), "dB")
