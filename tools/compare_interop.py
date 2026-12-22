"""Check the ray-tracing importers (3.2) and write docs/interop-benchmark.json.

1. In an environment with Sionna RT and Propagon::

       python tools/compare_interop.py sionna /tmp/interop

   traces a Propagon city and Sionna's street canyon with Sionna RT and saves
   the paths with ``propagon.interop.save_sionna``.

2. Anywhere (needs pyarrow, usd-core and scipy)::

       python tools/compare_interop.py compare /tmp/interop

   imports those files, traces the same scenes with Propagon and compares path
   by path, and does the same for Wireless InSite, AODT and MATLAB files written
   by Propagon itself (their software is not needed, so these are round trips).
"""
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import atlas, interop

FC = 3.5e9
CASES = {"specular": dict(max_depth=3, refraction=False), "refraction": dict(max_depth=2, refraction=True),
         "diffraction": dict(max_depth=2, refraction=False, diffraction=True, diffraction_lit_region=True),
         "scattering": dict(max_depth=1, refraction=False, diffuse_reflection=True)}


def city():
    sc = pg.city_grid(3, 3, seed=2)
    rng = np.random.default_rng(0)
    rx = np.c_[rng.uniform(-100, 100, (80, 2)), np.full(80, 1.5)]
    return sc, np.array([[-42, -42, 10.0], [40, -42, 12]]), rx[sc.inside(rx) < 0]


def sionna(folder):
    import mitsuba as mi
    import sionna.rt as srt
    folder.mkdir(parents=True, exist_ok=True)
    sc, tx, rx = city()
    pg.save_scene(sc, folder / "city.xml", fc=FC)
    src = Path(srt.scene.simple_street_canyon).parent
    shutil.copytree(src, folder / "canyon", dirs_exist_ok=True)
    jobs = {"city": (folder / "city.xml", tx, rx),
            "canyon": (folder / "canyon" / Path(srt.scene.simple_street_canyon).name, np.array([[-30, 0.5, 8.0]]),
                       np.c_[np.linspace(-20, 60, 20), np.linspace(-6, 6, 20), np.full(20, 1.5)])}
    for name, (xml, tx, rx) in jobs.items():
        s = srt.load_scene(str(xml), merge_shapes=False)
        s.frequency = FC
        s.tx_array = s.rx_array = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")
        for i, p in enumerate(tx):
            s.add(srt.Transmitter(f"t{i}", position=mi.Point3f(*map(float, p))))
        for i, p in enumerate(rx):
            s.add(srt.Receiver(f"r{i}", position=mi.Point3f(*map(float, p))))
        for case, kw in CASES.items():
            if case == "scattering":
                for m in s.radio_materials.values():
                    m.scattering_coefficient = 0.4
            p = srt.PathSolver()(s, samples_per_src=10 ** 6 if case != "scattering" else 20000,
                                 max_num_paths_per_src=10 ** 7, synthetic_array=True, **kw)
            print(interop.save_sionna(p, folder / f"{name}-{case}.npz"))


def row(r):
    out = {k: r[k] for k in ("matched", "only_a", "only_b", "field_error", "max_delay_diff_s")}
    out["path_gain_diff_db"] = r["path_gain_diff_db"]
    out["total_gain_diff_db"] = r["total_gain_diff_db"]
    return json.loads(json.dumps(out), parse_float=lambda x: float(f"{float(x):.3g}"))


def compare(folder):
    warnings.simplefilter("ignore", interop.InteropWarning)
    out = dict(fc=FC, note="a: imported paths, b: the same scene traced again by Propagon")
    res = out["sionna"] = {}
    for f in sorted(folder.glob("*-*.npz")):
        name, case = f.stem.split("-")
        xml = folder / "city.xml" if name == "city" else next((folder / "canyon").glob("*.xml"))
        # the canyon's ground is a mesh of its own: keep it as it is
        q = interop.load_sionna(f, scene=pg.load_scene(xml, ground="keep" if name == "canyon" else "auto"))
        if case == "scattering":                       # random points: check geometry against delays instead
            n, worst = 0, 0.0
            for l in q.links:
                for j in range(len(q.device_set("tx"))):
                    p = q.paths("tx", "rx", FC, j)
                    on = p.valid & np.any(p.interactions == 3, -1)
                    i, s = np.nonzero(on)
                    tau = interop.base.path_length(p.tx, p.rx[i], p.points[i, s], p.interactions[i, s]) / 299792458.0
                    n += len(i)
                    worst = max(worst, float(np.abs(tau - p.delay[i, s]).max(initial=0.0)))
            res[f.stem] = dict(paths=n, max_delay_from_points_diff_s=float(f"{worst:.3g}"))
        else:
            res[f.stem] = row(interop.regenerate(q, polarization="full"))
        print(f.stem, res[f.stem])
    sc, tx, rx = city()
    s = atlas.trace_scenario("city", sc, {"bs": tx}, {"ue": rx}, FC, max_depth=2, mixed=True, wall_model="slab")
    old = [s.paths("bs", "ue", FC, j) for j in range(len(tx))]
    rt = out["round_trip"] = {}
    for tool, write, read, pol in (
            ("sionna", lambda d: None, lambda d: interop.load_sionna(interop.to_sionna(s), sc), "full"),
            ("insite", lambda d: interop.save_insite(s, d), lambda d: interop.load_insite(d, fc=FC), "vv"),
            ("aodt", lambda d: interop.save_aodt(s, d), lambda d: interop.load_aodt(d, scene=d / "scene.usd"), "full"),
            ("matlab", lambda d: (interop.save_matlab(s, d / "rays.mat"), pg.save_scene(sc, d / "scene.glb")),
             lambda d: interop.load_matlab(d / "rays.mat", scene=d / "scene.glb"), "vv")):
        d = folder / tool
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        t0 = time.time()
        write(d)
        q = read(d)
        dt = time.time() - t0
        l = q.links[0]
        new = [q.paths(l["tx_set"], l["rx_set"], l["fc"], j) for j in range(len(tx))]
        rt[tool] = dict(file=row(interop.compare_paths(old, new, polarization=pol)),
                        traced_again=row(interop.regenerate(q, polarization=pol)), seconds=round(dt, 2))
        print(tool, rt[tool])
    Path(__file__).parents[1].joinpath("docs", "interop-benchmark.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    {"sionna": sionna, "compare": compare}[sys.argv[1]](Path(sys.argv[2]))
