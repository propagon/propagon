"""City pipeline (2.13): any place on Earth to a finished scenario file in one call.

Downloads Overture Maps buildings and the Copernicus GLO-30 terrain for the area (cached in
~/.cache/propagon), places base stations on roofs, traces a street-level grid and writes the
scenario. A 200 m x 200 m area at two carriers takes about a minute on a laptop CPU.
"""
import os
import tempfile

import numpy as np

from propagon import atlas

# 1. Downtown Chicago, a square of half-side 100 m around the Loop, at 3.5 and 28 GHz
out = os.path.join(tempfile.mkdtemp(), "chicago-loop.pgs")
sc = atlas.city_scenario("chicago-loop", 41.8819, -87.6278, radius_m=100, carriers=[3.5e9, 28e9],
                         n_bs=2, grid_spacing=5, rx_height=1.5,
                         meta={"city": "Chicago", "country": "United States"}, out=out)
s = sc.summary()
print(f"{s['name']}: {s.get('n_buildings')} buildings, carriers {s['carriers_ghz']} GHz, "
      f"transmitters {s['tx_sets']}, receivers {s['rx_sets']}, {s['n_paths']} paths")
print("traced in", sc.meta["trace_seconds"], "s; file", round(os.path.getsize(out) / 1e6, 1), "MB")
print("data:", "; ".join(a.split(",")[0] for a in sc.meta["attribution"]))

# 2. Where the base stations went, and what the grid receives from them
print("base stations (x, y, z in m):\n", np.round(sc.tx_sets["bs"].positions, 1))
for fc in sc.carriers:
    g = np.max([sc.paths("bs", "grid", fc, i).gain_db() for i in range(len(sc.tx_sets["bs"]))], axis=0)
    ok = np.isfinite(g)
    print(f"{fc / 1e9:4.1f} GHz: {ok.mean():.0%} of the grid reached, median best-server gain {np.median(g[ok]):.1f} dB")

# 3. A channel dataset from the new file, exactly as for any other scenario
ds = atlas.generate(atlas.load(out), {"scenario": {"tx_set": "bs", "rx_set": "grid", "carrier": 28e9},
                                      "tx_array": {"rows": 4, "cols": 4}, "ofdm": {"subcarriers": 32, "spacing": 120e3}})
print("dataset H:", ds.H.shape)
