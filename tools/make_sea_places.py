"""Real sea depths and real sea water for the places of propagon/data/sea_places.json.

    pip install zstandard h5py
    python tools/make_sea_places.py --casts DIR            # DIR/*.nc, see below

* depth: GEBCO_2024 Grid (15 arc seconds, about 460 m), read with range requests from the copy at Zenodo (doi 10.5281/zenodo.15741950);
* water: one measured cast (temperature and salt over depth) from the World Ocean Database of NOAA, the nearest one that goes deep enough. The files are
  at https://noaa-wod-pds.s3.amazonaws.com/<year>/wod_ctd_<year>.nc and wod_osd_<year>.nc (100 to 800 MB per year); used here: CTD of 1992, 1998,
  2001, 2003, 2005, 2007, 2010, 2015, 2018 and 2019, bottles of 1978, 1985, 1988, 1992 and 1995.

``PLACES`` holds what is typed by hand: names, the ends of the line, and the kind of ground and water, which are assumptions.
"""
import argparse
import json
import math
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import terrain

GEBCO = "https://zenodo.org/api/records/15741950/files/gebco_2024_sub_ice_cog.tif/content"
OPEN = threading.Lock()                                                          # one reader at a time
FILE = Path(pg.__file__).parent / "data" / "sea_places.json"

# id, name, sea, from (lat, lon), to (lat, lon), ground, light, what
PLACES = [
    ("mariana", "Mariana Trench", "Pacific Ocean", (10.9, 142.59), (11.9, 142.59), "clay", "clear ocean", "The deepest place of the oceans, the Challenger Deep, crossed from south to north"),
    ("monterey", "Monterey Canyon", "Pacific Ocean", (36.79, -121.84), (36.70, -122.25), "silt", "coastal", "A canyon as deep as the Grand Canyon that begins at a harbour in California; vehicles work here all year"),
    ("gibraltar", "Strait of Gibraltar", "Mediterranean Sea", (35.90, -5.80), (36.02, -5.25), "sandy gravel", "clear ocean", "Warm salty water flows out below, cooler water in above, and ships cross on top"),
    ("singapore", "Singapore Strait", "South China Sea", (1.215, 103.88), (1.285, 104.13), "muddy sand", "harbour", "One of the busiest waterways in the world, warm, shallow and murky"),
    ("dover", "Strait of Dover", "English Channel", (50.72, 1.15), (51.10, 1.62), "coarse sand", "coastal", "Hundreds of ships a day over sand and strong tides"),
    ("dogger", "Dogger Bank", "North Sea", (54.75, 1.60), (55.05, 2.50), "fine sand", "coastal", "A shallow bank with large wind farms, 130 km from the coast"),
    ("rotterdam", "Port of Rotterdam", "North Sea", (51.99, 3.98), (52.05, 3.40), "medium sand", "harbour", "The way into the largest port of Europe"),
    ("gotland", "Gotland Deep", "Baltic Sea", (57.35, 20.10), (57.05, 19.55), "clay", "coastal", "Brackish water with little salt: radio gets further than in the ocean"),
    ("sognefjord", "Sognefjord", "Norwegian Sea", (61.135, 5.80), (61.140, 6.22), "silt", "coastal", "A fjord more than a kilometre deep between steep walls of rock"),
    ("fram", "Fram Strait", "Arctic Ocean", (78.90, -1.0), (78.90, 5.0), "clay", "clear ocean", "The deep door between the Arctic and the Atlantic; sound is bent up to the cold surface"),
    ("beaufort", "Beaufort Sea", "Arctic Ocean", (72.0, -148.0), (73.2, -148.0), "clay", "clear ocean", "Cold fresher water on top of warmer salty water. The ice itself is not modelled"),
    ("ionian", "Calypso Deep", "Mediterranean Sea", (36.42, 20.80), (36.62, 21.45), "clay", "pure sea", "The deepest place of the Mediterranean, with some of the clearest water"),
    ("cartagena", "Cartagena", "Mediterranean Sea", (37.56, -0.98), (37.30, -0.90), "fine sand", "coastal", "Near the harbour where the sound channels used to check this model were measured"),
    ("blacksea", "Black Sea slope", "Black Sea", (43.70, 31.0), (42.90, 31.9), "clay", "coastal", "Fresh water on top, salty water without oxygen below"),
    ("redsea", "Red Sea", "Red Sea", (21.35, 37.80), (21.35, 38.50), "clay", "clear ocean", "Hot and very salty: 21 degrees even at the bottom"),
    ("oman", "Gulf of Oman", "Arabian Sea", (25.30, 57.20), (24.50, 58.40), "silt", "coastal", "Tankers pass on top; the salty water of the Persian Gulf runs out at 250 m"),
    ("mexico", "Mississippi Canyon", "Gulf of Mexico", (28.75, -89.20), (28.00, -88.40), "clay", "coastal", "Deep oil fields where robots work at 1,500 m"),
    ("aloha", "Station ALOHA", "Pacific Ocean", (21.85, -158.20), (22.75, -158.0), "clay", "pure sea", "North of Hawaii, measured every month since 1988, with a cable to the shore"),
    ("bermuda", "Bermuda slope", "Atlantic Ocean", (32.25, -64.77), (31.85, -64.70), "medium sand", "pure sea", "From a coral bank down to 4 km within an hour's sail"),
    ("reef", "Great Barrier Reef edge", "Coral Sea", (-16.72, 146.25), (-16.20, 146.80), "coarse sand", "clear ocean", "The outer edge of the reef and the slope behind it"),
    ("drake", "Drake Passage", "Southern Ocean", (-58.40, -64.0), (-59.40, -62.0), "clay", "clear ocean", "The roughest sea of the world: waves of 4 to 5 m are normal"),
    ("southchina", "South China Sea", "South China Sea", (18.60, 115.0), (18.00, 116.2), "clay", "clear ocean", "A warm deep basin with a strong layer near the surface"),
    ("titanic", "Titanic wreck", "Atlantic Ocean", (42.35, -50.20), (41.60, -49.90), "clay", "clear ocean", "3,800 m deep, south of Newfoundland"),
    ("tag", "Mid-Atlantic Ridge", "Atlantic Ocean", (26.14, -45.10), (26.14, -44.45), "rock", "pure sea", "Mountains under the sea with hot springs"),
    ("japan", "Japan Trench", "Pacific Ocean", (38.10, 143.20), (38.10, 144.40), "clay", "clear ocean", "Where the earthquake of 2011 began; sensors on the ground report through cables and sound"),
    ("biscay", "Celtic Sea shelf edge", "Atlantic Ocean", (47.75, -6.60), (47.05, -7.40), "medium sand", "coastal", "From the shelf at 150 m down to the deep Bay of Biscay"),
    ("endeavour", "Endeavour Ridge", "Pacific Ocean", (47.95, -129.50), (47.95, -128.60), "rock", "clear ocean", "An observatory with cables 2,200 m below the surface"),
    ("grancanaria", "Taliarte, Gran Canaria", "Atlantic Ocean", (27.985, -15.355), (27.90, -15.20), "medium sand", "clear ocean", "Beside the harbour where the magnetic links used to check this model were measured"),
]


class Gebco:
    """Blocks of the depth map, unpacked with zstandard."""

    def __init__(self):
        self.info, self.kept, self.lock = terrain.geotiff_info(GEBCO), {}, threading.Lock()

    def block(self, row, col):
        key = (row, col)
        if key not in self.kept:
            import zstandard
            tags = self.info["tags"]
            n = row * math.ceil(tags[256][0] / tags[322][0]) + col
            a, size = tags[324][n], tags[325][n]
            req = urllib.request.Request(GEBCO, headers={"Range": f"bytes={a}-{a + size - 1}"})
            raw = urllib.request.urlopen(req, timeout=120).read()
            out = zstandard.ZstdDecompressor().decompress(raw, max_output_size=2 * 512 * 512)
            z = np.frombuffer(out, "<i2").reshape(512, 512).astype(float)
            if tags.get(317, (1,))[0] == 2:
                z = np.cumsum(z, 1)
            with self.lock:
                self.kept[key] = z
        return self.kept[key]

    def height(self, lat, lon):
        """Height in m above the sea by bilinear interpolation."""
        r, c = (90 - np.asarray(lat, float)) * 240 - 0.5, (np.asarray(lon, float) + 180) * 240 - 0.5
        r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
        out = np.zeros(r.shape)
        for dr in (0, 1):
            for dc in (0, 1):
                rr, cc = r0 + dr, (c0 + dc) % 86400
                v = np.empty(r.shape)
                for a, b in set(zip((rr // 512).ravel().tolist(), (cc // 512).ravel().tolist())):
                    m = (rr // 512 == a) & (cc // 512 == b)
                    v[m] = self.block(a, b)[rr[m] % 512, cc[m] % 512]
                out += v * (1 - np.abs(r - rr)) * (1 - np.abs(c - (c0 + dc)))
        return out


def distance(a, b):
    p, q = np.radians(a[0]), np.radians(b[0])
    h = np.sin((q - p) / 2) ** 2 + np.cos(p) * np.cos(q) * np.sin(np.radians(np.asarray(b[1]) - a[1]) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def casts(folder):
    """Every cast of the yearly files: place, depth it reaches, and where to find it."""
    import h5py
    out = []
    for path in sorted(Path(folder).glob("*.nc")):
        with h5py.File(path, "r") as f:
            rows = {k: np.where(f[k + "_row_size"][:] < 0, 0, f[k + "_row_size"][:]).astype(np.int64) for k in ("z", "Temperature", "Salinity")}
            first = {k: np.concatenate([[0], np.cumsum(v)[:-1]]) for k, v in rows.items()}
            lat, lon = f["lat"][:], f["lon"][:]
            z = f["z"][:]
            ok = (rows["z"] > 8) & (rows["Temperature"] == rows["z"]) & (rows["Salinity"] == rows["z"]) & (f["Temperature_WODprofileflag"][:] == 0) & (f["Salinity_WODprofileflag"][:] == 0)
            i = np.nonzero(ok)[0]
            last = z[first["z"][i] + rows["z"][i] - 1]
            out.append((path, i, lat[i], lon[i], last, {k: first[k][i] for k in first}, rows["z"][i], f["date"][i], f["wod_unique_cast"][i]))
    return out


def water(all_casts, place, depth, levels=36):
    """The nearest cast from the top 12 m to at least 85 percent of the usual depth, or to 1,800 m; to half of that if there is none within 200 km."""
    import h5py
    for need in (min(0.85 * depth, 1800.0), min(0.42 * depth, 900.0)):
        near = []
        for path, i, lat, lon, last, first, count, date, cast in all_casts:
            far = distance(place, (lat, lon))
            near += [(float(far[j]), path, {k: int(v[j]) for k, v in first.items()}, int(count[j]), int(date[j]), int(cast[j]), float(lat[j]), float(lon[j]))
                     for j in np.nonzero((far < 200) & (last > need))[0]]                # further away may be another sea
        for _, path, first, n, date, cast, lat, lon in sorted(near, key=lambda c: c[0]):
            with OPEN, h5py.File(path, "r") as f:
                z, t, s = (f[k][first[k]:first[k] + n].astype(float) for k in ("z", "Temperature", "Salinity"))
                good = (f["Temperature_WODflag"][first["Temperature"]:first["Temperature"] + n] == 0) & (f["Salinity_WODflag"][first["Salinity"]:first["Salinity"] + n] == 0)
            good &= (t > -3) & (t < 40) & (s > 0) & (s < 45)
            z, t, s = z[good], t[good], s[good]
            if len(z) >= 6 and z.min() <= 12 and z.max() >= need and np.diff(np.sort(z)).max() < max(0.2 * need, 15):
                break
        else:
            continue
        break
    else:
        raise SystemExit(f"no cast within 200 km of {place}")
    o = np.argsort(z, kind="stable")
    z, t, s = z[o], t[o], s[o]
    # means in bins that grow with depth
    edge = np.unique(np.concatenate([np.arange(0, 100, 10), np.geomspace(100, max(z[-1], 101), max(levels - 10, 2))]))
    edge = edge[edge < z[-1]]
    edge = np.append(edge, z[-1] + 1e-6)
    rows = []
    for a, b in zip(edge[:-1], edge[1:]):
        m = (z >= a) & (z < b)
        if m.any():
            rows.append((z[m].mean(), t[m].mean(), s[m].mean()))
    rows = np.array(rows)
    return dict(depth=[round(float(v), 1) for v in rows[:, 0]], temperature=[round(float(v), 2) for v in rows[:, 1]], salinity=[round(float(v), 2) for v in rows[:, 2]],
                date=f"{date // 10000}-{date // 100 % 100:02d}-{date % 100:02d}", cast=cast, km_away=round(float(distance(place, (lat, lon)))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--casts", required=True)
    a = p.parse_args()
    gebco, found = Gebco(), casts(a.casts)

    def one(row):
        key, name, sea, start, end, ground, light, what = row
        t = np.linspace(0, 1, 121)
        lat, lon = start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1])
        depth = -gebco.height(lat, lon)
        length = float(distance(start, end))
        w = water(found, (float(lat[60]), float(lon[60])), float(np.median(depth)))
        print(f"{key:12s} {length:6.1f} km  depth {depth.min():7.0f} to {depth.max():6.0f} m   cast {w['km_away']:4d} km away, {w['date']}, down to {w['depth'][-1]:.0f} m,"
              f" {w['temperature'][0]:.1f} to {w['temperature'][-1]:.1f} C, salt {w['salinity'][0]:.1f} to {w['salinity'][-1]:.1f}", flush=True)
        return dict(id=key, name=name, sea=sea, what=what, start=list(start), end=list(end), length_km=round(length, 2), seabed=ground, light=light,
                    depths=[round(float(v)) if v > 100 else round(float(v), 1) for v in depth], water=w)
    with ThreadPoolExecutor(6) as pool:
        rows = list(pool.map(one, PLACES))
    about = ("Places in the sea. depths: water depth in m at 121 points at equal steps from start to end (latitude, longitude), from the GEBCO_2024 Grid (GEBCO Compilation Group, 2024). "
             "water: one measured cast from the World Ocean Database (NOAA), the nearest that goes deep enough, averaged in layers. seabed and light: kinds of ground and water, assumed (tools/make_sea_places.py).")
    FILE.write_text('{"about": ' + json.dumps(about) + ',\n"places": [\n' + ",\n".join(json.dumps(r) for r in rows) + "\n]}\n")


if __name__ == "__main__":
    main()
