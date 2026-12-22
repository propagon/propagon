"""Ray-tracing results from and to other tools (3.2): Sionna RT, Wireless
InSite, NVIDIA's Aerial Omniverse Digital Twin and MATLAB, all in Propagon's
scenario format.

Needs ``pip install propagon[interop]`` (SciPy, PyArrow and OpenUSD). None of the
other tools has to be installed: this script writes their files itself and reads
them back. Writes to the folder ``interop_files``.
"""
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import atlas, interop

out = Path("interop_files")
fc = 3.5e9

# 1. A scenario traced by Propagon: two sites and terminals in a small city
scene = pg.city_grid(3, 3, seed=2)
rng = np.random.default_rng(0)
ue = np.c_[rng.uniform(-100, 100, (80, 2)), np.full(80, 1.5)]
ue = ue[scene.inside(ue) < 0]
sites = np.array([[-42.0, -42.0, 10.0], [40.0, -42.0, 12.0]])
sc = atlas.trace_scenario("city", scene, {"bs": sites}, {"ue": ue}, fc, max_depth=2, mixed=True, wall_model="slab")
ours = [sc.paths("bs", "ue", fc, j) for j in range(2)]
print(f"{len(ue)} terminals, {sum(int(p.valid.sum()) for p in ours)} paths")


def report(tool, imported, polarization):
    link = imported.links[0]
    paths = [imported.paths(link["tx_set"], link["rx_set"], link["fc"], j) for j in range(2)]
    r = interop.compare_paths(ours, paths, polarization=polarization)
    print(f"{tool:16s} {r['matched']} paths matched, {r['only_a'] + r['only_b']} not; "
          f"largest gain difference {r['path_gain_diff_db']['max']:.1e} dB, "
          f"delay {r['max_delay_diff_s'] * 1e12:.1e} ps")


# 2. Wireless InSite: city and terrain files, transmitter and receiver sets, .p2m results
interop.save_insite(sc, out / "insite")
print(sorted(f.name for f in (out / "insite").iterdir())[:4], "...")
insite = interop.load_insite(out / "insite", fc=fc)
report("Wireless InSite", insite, "vv")

# 3. Aerial Omniverse Digital Twin: Parquet tables and an OpenUSD stage
interop.save_aodt(sc, out / "aodt", power_w=20.0)
aodt = interop.load_aodt(out / "aodt", scene=out / "aodt" / "scene.usd")
rep = aodt.meta["import_report"]
print("length unit:", rep["meters_per_unit"], "m; radiated power:", rep["radiated_power"], "; polarization:",
      rep["polarization"])
report("AODT", aodt, "full")

# 4. MATLAB: comm.Ray objects through a MAT-file and two small MATLAB functions
interop.save_matlab(sc, out / "rays.mat")
pg.save_scene(scene, out / "scene.glb")
print("MATLAB functions:", [f.name for f in interop.matlab_tools(out)])
matlab = interop.load_matlab(out / "rays.mat", scene=out / "scene.glb")
report("MATLAB", matlab, "vv")

# 5. Sionna RT: arrays with the names, shapes and codes of its Paths object
arrays = interop.to_sionna(sc)
print({k: arrays[k].shape for k in ("a", "tau", "interactions", "vertices")})
sionna = interop.load_sionna(arrays, scene=scene)
report("Sionna RT", sionna, "full")

# 6. Trace the imported scene again: does Propagon find the same channel in the other tool's files?
for tool, q in (("Wireless InSite", insite), ("AODT", aodt), ("MATLAB", matlab)):
    r = interop.regenerate(q)
    print(f"{tool:16s} {r['matched']} of {r['matched'] + r['only_a']} imported paths found again, "
          f"field error {r['field_error']:.1e}")

# 7. An import is a normal scenario: channels, datasets, one .pgs file
bs = pg.AntennaArray(rows=4, cols=4)
ch = insite.paths("tx1", "rx2", fc, 0).to_channel(tx_array=bs, rx_index=[0])[0]
print("channel coefficients (times, rx, tx, paths):", ch.coeff.shape)
insite.save(out / "city.pgs")
print("saved", (out / "city.pgs").stat().st_size // 1024, "kB")
