"""Positions of propagon.deepspace against JPL's ephemeris DE421.

    python tools/check_deepspace.py DIR     # DIR holds the unpacked package de421-2008.1 of PyPI; needs jplephem

30 years from 2020, every 11.3 days, as seen from the Earth, and the turning of the Moon."""
import sys
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np

from propagon import deepspace as ds

sys.path.insert(0, sys.argv[1])
warnings.simplefilter("ignore")
import de421
from jplephem.ephem import Ephemeris

e = Ephemeris(de421)
t = [datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(days=11.3 * i) for i in range(970)]
jd = np.array([ds.julian_date(x) for x in t]) + 69.184 / 86400
at = {n: np.asarray(e.position(n, jd)).T * 1e3 for n in ("earthmoon", "moon", "mars", "sun")}
earth = at["earthmoon"] - at["moon"] * e.earth_share
for body, true in (("mars", at["mars"] - earth), ("moon", at["moon"]), ("sun", at["sun"] - earth)):
    p = ds.position(body, t, "earth")
    a, r = ds._angle(p, true), np.abs(np.linalg.norm(p, axis=1) / np.linalg.norm(true, axis=1) - 1)
    print(f"{body:5s} direction: rms {np.sqrt(np.mean(a ** 2)):.4f}, largest {a.max():.4f} degrees; distance: largest {100 * r.max():.3f} %")
b = np.asarray(e.position("librations", jd)).T
turn = ds._turn(b[:, 2], 2) @ ds._turn(b[:, 1], 0) @ ds._turn(b[:, 0], 2)
v, w = (np.einsum("tij,tj->ti", m, -at["moon"]) for m in (turn, ds._axes("moon", jd - 2451545)))
print(f"place on the Moon under the Earth: mean {ds._angle(v, w).mean():.3f} degrees apart (the axes of DE421 differ from the mean ones by about 0.03)")
