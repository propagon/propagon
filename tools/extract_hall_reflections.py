"""Reflection losses of a glass wall at 234 and 318 GHz from published hall
measurements -> propagon/data/hall_reflections.json.

Source: N. Lafir, P. Kyosti, S. Das, V. Hovinen, M. Tariq, "Sub-THz Double
directional channel sounder measurements data (234 GHz and 318 GHz)",
University of Oulu, Zenodo 10.5281/zenodo.22924163 (CC BY 4.0), scenario
Saalastinsali Hall: multipath components (departure and arrival azimuth, gain,
delay) of 38 line-of-sight links, no reflected path identified.

What is derived here, link by link:

* direct path: the strongest component within 0.5 m of the link distance;
* for every other component (strongest first, one per 1 ns of delay): the wall
  normal and the incidence angle that turn the departure into the arrival
  direction (azimuths as defined by the compasses of the report's Figure 1.1),
  and the loss beyond the free-space spreading of the direct path. That takes
  out the antenna gains, which are the same for both paths;
* kept: components of transmitter 2 (which faces the glass wall) whose normal
  points within 15 degrees of the glass wall's (-135 degrees in the plan).

* the distance from the transmitter to the reflecting plane, computed from each
  component alone: it must be the same for one wall. Components more than 2 m
  from the median belong to another reflector and are dropped.

The curved concrete wall
is left out because it focuses the reflections (losses below 0 dB), the other
walls because few components hit them.

    python tools/extract_hall_reflections.py DIR     # DIR with the .mat files; needs scipy
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

C = 0.299792458                                          # m per ns
NORMAL, TOL = -135.0, 15.0


def directions(tx_az, rx_az):
    """Unit vectors of travel after departure and before arrival (x east, y north
    in the plan): both compasses have 0 = south, 90 = east."""
    a, b = np.radians(tx_az), np.radians(rx_az)
    return np.array([np.sin(a), -np.cos(a)]), -np.array([np.sin(b), -np.cos(b)])


rows = []
for f in (234, 318):
    m = loadmat(Path(sys.argv[1]) / f"Multipath_{f}GHz_Saalasti_Hall_HR145.mat", squeeze_me=True,
                struct_as_record=False)["RTData"]
    for r in m:
        if int(r.TxIdx) != 2:
            continue
        p = sorted(((float(q.TxTheta), float(q.RxTheta), float(q.gain), C * float(getattr(q, "del")))
                    for q in np.atleast_1d(r.RTpaths)), key=lambda q: -q[2])
        los = next(q for q in p if abs(q[3] - r.linkDist) < 0.5)
        toward = -directions(0, los[1])[1]               # receiver -> transmitter
        seen = []
        for q in p:
            if q[3] < r.linkDist + 1.5 or any(abs(q[3] - s) < C for s in seen):
                continue
            seen.append(q[3])
            k1, k2 = directions(*q[:2])
            n = k2 - k1
            az = np.degrees(np.arctan2(n[1], n[0]))
            if abs((az - NORMAL + 180) % 360 - 180) > TOL:
                continue
            c = min(np.linalg.norm(n) / 2, 1.0)
            loss = los[2] - q[2] - 20 * np.log10(q[3] / r.linkDist)
            wall = np.array([np.cos(np.radians(NORMAL)), np.sin(np.radians(NORMAL))])
            d_tx = (q[3] * c + r.linkDist * (toward @ wall)) / 2
            rows.append(dict(fc_ghz=f, rx=int(str(r.TxName).split("Rx(")[1].split(",")[0]),
                             incidence_deg=round(float(np.degrees(np.arccos(c))), 1), loss_db=round(float(loss), 2),
                             path_m=round(q[3], 2), wall_distance_m=round(float(d_tx), 2)))
d = np.array([r["wall_distance_m"] for r in rows])
other = np.abs(d - np.median(d)) > 2.0                   # reflected somewhere else
print("another reflector:", [(r["fc_ghz"], r["rx"], r["wall_distance_m"]) for r, o in zip(rows, other) if o])
rows = [r for r, o in zip(rows, other) if not o]
d = d[~other]
print(f"{len(rows)} reflections; wall distance {np.median(d):.1f} m, spread {d.std():.2f} m")
for r in rows:
    print(r)
out = Path(__file__).resolve().parents[1] / "propagon" / "data" / "hall_reflections.json"
out.write_text(json.dumps(dict(
    source="N. Lafir, P. Kyosti, S. Das, V. Hovinen, M. Tariq, University of Oulu, Sub-THz double-directional channel "
           "sounder measurements, Zenodo 10.5281/zenodo.22924163, CC BY 4.0; reflection losses derived by "
           "tools/extract_hall_reflections.py",
    material="glass wall, Saalastinsali Hall", rows=rows), indent=1) + "\n", encoding="utf-8")
