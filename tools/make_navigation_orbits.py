"""Write ``propagon/data/navigation_orbits.json``, the orbits of the GPS and Galileo satellites that :func:`propagon.deepspace.navigation` uses.

    for d in 062 063 064; do
        curl -O https://noaa-cors-pds.s3.amazonaws.com/rinex/2025/$d/IGS0OPSFIN_2025${d}0000_01D_15M_ORB.SP3.gz; done
    python tools/make_navigation_orbits.py IGS0OPSFIN_2025*.SP3.gz

GPS: elements that fit the final orbits of the International GNSS Service of 3 to 5 March 2025, when NASA's receiver LuGRE worked on the Moon. The size
of each orbit is then set to the one whose ground track repeats every sidereal day, as the real satellites are steered. Galileo: the 24 places of the
reference constellation in the service definition document of the open service, moved to the same day with the rates given there. The distances that
LuGRE measured to 16 of those satellites put them within 2 degrees of their places.
"""
import argparse
import gzip
import json
import pathlib
from datetime import datetime, timedelta, timezone

import numpy as np

from propagon.orbit import OMEGA_EARTH, Constellation, gmst

EPOCH = datetime(2025, 3, 4, tzinfo=timezone.utc)
GPS_AHEAD = 18                                              # s of GPS time before UTC
BLOCKS = {"IIF": (3, 6, 8, 9, 10, 24, 25, 26, 27, 30, 32), "III": (1, 4, 11, 14, 18, 23, 28)}      # these send L5 as well


def read(paths):
    """Seconds after the epoch, and metres in the axes of the turning Earth: {satellite: {second: place}}."""
    out = {}
    for path in paths:
        for line in gzip.open(path, "rt"):
            if line[0] == "*":
                now = datetime(*(int(v) for v in line[1:].split()[:5]), tzinfo=timezone.utc) - timedelta(seconds=GPS_AHEAD)
            elif line[:2] == "PG":
                p = [1e3 * float(line[4 + 14 * i:18 + 14 * i]) for i in range(3)]
                if any(p):
                    out.setdefault(int(line[2:4]), {})[(now - EPOCH).total_seconds()] = p
    return out


def satellite(p):
    """From size, the two parts of the eccentricity, tilt, node and the angle from the node."""
    a, ex, ey, tilt, node, u = p
    e, w = np.hypot(ex, ey), np.arctan2(ey, ex)
    m = np.radians(u) - w
    x = m
    for _ in range(20):
        x = m + e * np.sin(x)
    return Constellation(a, e, tilt, node, np.degrees(w), np.degrees(2 * np.arctan2(np.sqrt(1 + e) * np.sin(x / 2), np.sqrt(1 - e) * np.cos(x / 2))), EPOCH)


def fit(places):
    sec, r = np.array(sorted(places)), np.array([places[s] for s in sorted(places)])
    k = int(np.argmin(np.abs(sec)))
    turn = gmst(EPOCH) + OMEGA_EARTH * sec[[k - 1, k, k + 1]]
    q = np.stack([np.cos(turn) * r[k - 1:k + 2, 0] - np.sin(turn) * r[k - 1:k + 2, 1], np.sin(turn) * r[k - 1:k + 2, 0] + np.cos(turn) * r[k - 1:k + 2, 1],
                  r[k - 1:k + 2, 2]], -1)
    up = np.cross(q[1], q[2] - q[0])
    up /= np.linalg.norm(up)
    node = np.arctan2(up[0], -up[1])
    line = np.array([np.cos(node), np.sin(node), 0])
    p = np.array([26560e3, 0, 0, np.degrees(np.arccos(up[2])), np.degrees(node), np.degrees(np.arctan2(q[1] @ np.cross(up, line), q[1] @ line)) - 360 * sec[k] / 43082])
    step = np.array([1.0, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4])
    for _ in range(12):
        miss = (r - satellite(p).ecef(sec)[0]).ravel()
        slope = np.stack([(satellite(p + d).ecef(sec) - satellite(p - d).ecef(sec)).ravel() / 2 for d in np.diag(step)], -1)
        p = p + step * np.linalg.lstsq(slope, miss, rcond=None)[0]
    return p, float(np.sqrt(np.mean(miss ** 2) * 3))


def repeat(p):
    """The size of the orbit with two turns while the Earth turns once below its node."""
    p = p.copy()
    for _ in range(6):
        node, w, m = (float(v[0]) for v in satellite(p).j2_rates())
        p[0] *= ((w + m) / (2 * (OMEGA_EARTH - node))) ** (2 / 3)
    return p


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("files", nargs="+")
    rows, worst = [], 0
    for prn, places in sorted(read(a.parse_args().files).items()):
        p, miss = fit(places)
        worst = max(worst, miss)
        c = satellite(repeat(p))
        block = next((b for b, members in BLOCKS.items() if prn in members), "")
        rows.append([f"GPS {prn:02d} {block}".strip(), round(float(c.semi_major_axis[0])), *(round(float(v[0]) % 360, 5) for v in (
            c.eccentricity, c.inclination, c.raan, c.arg_perigee, c.true_anomaly))])
    days = (EPOCH - datetime(2016, 11, 21, tzinfo=timezone.utc)).total_seconds() / 86400
    for k in range(24):
        plane, place = divmod(k, 8)
        rows.append([f"Galileo {'ABC'[plane]}{place + 1}", 29600318, 0.0, 56.0, round((317.632 + 120 * plane - 0.02764398 * days) % 360, 5), 0.0,
                     round((225.153 + 15 * plane + 45 * place + 613.72253566 * days) % 360, 5)])
    text = json.dumps(dict(about="mean orbits at the epoch: size in m, eccentricity, tilt, node, perigee, place in degrees", epoch=EPOCH.isoformat(),
                           sources=["GPS: fitted to the final orbits of the International GNSS Service, 3 to 5 March 2025, from the open archive of NOAA (noaa-cors-pds)",
                                    "Galileo: reference constellation, Galileo Open Service Service Definition Document"]), indent=1)[:-2]
    text += ',\n "satellites": [\n' + ",\n".join("  " + json.dumps(r) for r in rows) + "\n ]\n}\n"
    json.loads(text)
    out = pathlib.Path(__file__).resolve().parent.parent / "propagon" / "data" / "navigation_orbits.json"
    out.write_text(text, encoding="utf-8")
    print(f"{out.name}: {len(rows)} satellites, {len(text) / 1e3:.0f} kB; largest miss of the GPS fits {worst / 1e3:.1f} km")


if __name__ == "__main__":
    main()
