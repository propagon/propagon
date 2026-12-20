"""Same scene, same task in Propagon and NVIDIA Sionna RT: paths, gains and run time.

The two tools need different Python environments, so the script has three steps:

    python tools/compare_sionna_rt.py export  OUT          # Propagon env: scene + tasks
    SIONNA_PY tools/compare_sionna_rt.py sionna OUT        # env with `pip install sionna-rt`
    python tools/compare_sionna_rt.py compare OUT          # Propagon env: trace, compare, JSON

``export`` writes every scene as PLY meshes plus a Mitsuba XML file (the format
Sionna RT loads) and the transmitter and receiver positions. ``sionna`` traces
them with Sionna's PathSolver and stores delays and path coefficients. ``compare``
traces the same scenes with Propagon, matches the paths of every receiver by
delay and writes ``docs/raytrace-benchmark.json``.

Physics is set the same in both: line of sight and specular reflections up to
``max_depth``, no ground plane, no diffraction, scattering or transmission,
isotropic vertically polarised antennas, and 20 cm walls of ITU-R P.2040
concrete (Sionna's single-layer slab and Propagon's ``wall_model="slab"``).
Sionna RT is studied and run here, never copied.

Since 2.5 two more steps compare the interaction physics on the Chicago and
8 by 8 grid scenes (``docs/interaction-benchmark.json``):

    SIONNA_PY tools/compare_sionna_rt.py sionna-physics OUT
    python tools/compare_sionna_rt.py compare-physics OUT

``refraction``: line of sight, reflections and transmission through walls (20 cm
concrete slabs), up to two interactions. ``diffraction``: edge diffraction
alone and combined with reflections, up to two interactions.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time

import numpy as np

GEO = os.path.join(os.path.dirname(__file__), "..", "tests", "data", "chicago_1130_s_michigan.geojson")
SCENES = {
    # name: (builder, carrier, transmitter, receiver box half-size, n receivers, max depth)
    "chicago-south-loop": ("chicago", 28e9, [12.0, -20.0, 25.0], 140.0, 400, 2),
    "grid-8x8": ("grid8", 3.5e9, [0.0, 0.0, 20.0], 300.0, 1000, 3),
    "grid-24x24": ("grid24", 3.5e9, [0.0, 0.0, 30.0], 900.0, 2000, 2),
}


def _scene(builder):
    import propagon as pg
    from propagon.materials import Material, get_material, register_material

    kind = os.environ.get("COMPARE_MATERIAL", "concrete")       # "concrete" or "metal"
    base = get_material("itu-" + kind)
    mat = register_material(Material(f"itu-{kind}-20cm", base.a, base.b, base.c, base.d, base.f_range_ghz,
                                     thickness=0.2, bands=base.bands, source=base.source))
    if builder == "chicago":
        path = os.environ.get("PROPAGON_CHICAGO", GEO)
        return pg.from_geojson(path, center=(41.8685, -87.6244), radius_m=150, material=mat.name,
                               use_materials=False)
    n = 8 if builder == "grid8" else 24
    return pg.city_grid(n, n, seed=1, material=mat.name)


def _write_ply(path, tris):
    # shared (welded) vertices: Sionna finds diffraction wedges from shared edges
    V, F = np.unique(np.round(tris.reshape(-1, 3), 6), axis=0, return_inverse=True)
    F = F.reshape(-1, 3)
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\n"
                 f"property float y\nproperty float z\nelement face {len(F)}\n"
                 "property list uchar int vertex_indices\nend_header\n").encode())
        V.astype("<f4").tofile(f)
        rec = np.zeros(len(F), dtype=[("n", "u1"), ("i", "<i4", 3)])
        rec["n"], rec["i"] = 3, F
        rec.tofile(f)


def export(out):
    os.makedirs(out, exist_ok=True)
    for name, (builder, fc, tx, R, n, depth) in SCENES.items():
        sc = _scene(builder)
        tris = sc.triangles()[0]
        rng = np.random.default_rng(11)
        rx = np.c_[rng.uniform(-R, R, (4 * n, 2)), np.full(4 * n, 1.5)]
        rx = rx[sc.inside(rx) < 0][:n]
        d = os.path.join(out, name)
        os.makedirs(os.path.join(d, "meshes"), exist_ok=True)
        _write_ply(os.path.join(d, "meshes", "buildings.ply"), tris)
        with open(os.path.join(d, "scene.xml"), "w") as f:
            f.write('<scene version="2.1.0">\n'
                    '  <bsdf type="itu-radio-material" id="concrete">\n'
                    f'    <string name="type" value="{os.environ.get("COMPARE_MATERIAL", "concrete")}"/>\n'
                    '    <float name="thickness" value="0.2"/>\n'
                    '  </bsdf>\n'
                    '  <shape type="ply" id="mesh-buildings">\n'
                    '    <string name="filename" value="meshes/buildings.ply"/>\n'
                    '    <boolean name="face_normals" value="true"/>\n'
                    '    <ref id="concrete" name="bsdf"/>\n'
                    '  </shape>\n'
                    '</scene>\n')
        np.savez(os.path.join(d, "task.npz"), tx=np.array(tx, float), rx=rx, fc=fc, depth=depth,
                 n_triangles=len(tris))
        print(name, len(tris), "triangles,", len(rx), "receivers")


def sionna(out, samples=10**6, repeats=3):
    import mitsuba as mi
    import sionna.rt as srt

    for name in SCENES:
        d = os.path.join(out, name)
        task = np.load(os.path.join(d, "task.npz"))
        scene = srt.load_scene(os.path.join(d, "scene.xml"))
        scene.frequency = float(task["fc"])
        arr = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.tx_array, scene.rx_array = arr, arr
        scene.add(srt.Transmitter("tx", position=mi.Point3f(*[float(x) for x in task["tx"]])))
        for i, p in enumerate(task["rx"]):
            scene.add(srt.Receiver(f"rx{i}", position=mi.Point3f(*[float(x) for x in p])))
        solver = srt.PathSolver()
        kw = dict(max_depth=int(task["depth"]), los=True, specular_reflection=True, diffuse_reflection=False,
                  refraction=False, diffraction=False, synthetic_array=True, samples_per_src=samples,
                  max_num_paths_per_src=10**7)
        times = []
        for r in range(repeats + 1):                      # the first call compiles the kernels
            t = time.perf_counter()
            paths = solver(scene, **kw)
            a, tau = paths.cir(normalize_delays=False, out_type="numpy")
            times.append(time.perf_counter() - t)
        a = np.asarray(a)[:, 0, 0, 0, :, 0]               # (n_rx, n_paths)
        tau = np.asarray(tau).reshape(a.shape[0], -1)
        np.savez(os.path.join(d, f"sionna_{samples}.npz"), a=a, tau=tau, t_first=times[0], t=np.median(times[1:]),
                 variant=mi.variant(), samples=samples, version=getattr(srt, "__version__", "?"))
        print(name, f"first {times[0]:.2f} s, then {np.median(times[1:]):.2f} s, variant {mi.variant()}")


def _match(d0, g0, d1, g1, tol=1e-10):
    """Paths of one receiver matched by delay: (n matched, extra 0, extra 1, max gain diff dB)."""
    used = np.zeros(len(d1), bool)
    diffs, m = [], 0
    for di, gi in zip(d0, g0):
        j = np.nonzero(~used & (np.abs(d1 - di) < tol))[0]
        if len(j):
            k = j[np.argmin(np.abs(d1[j] - di))]
            used[k] = True
            m += 1
            diffs.append(abs(10 * np.log10(gi / g1[k])))
    return m, len(d0) - m, int((~used).sum()), (max(diffs) if diffs else 0.0)


def compare(out, repeats=3):
    import propagon as pg

    results = dict(propagon=pg.__version__, machine=platform.processor() or platform.machine(),
                   python=platform.python_version(), scenes={})
    try:
        import torch
        torch_ok = True
        results["torch"] = torch.__version__
    except ImportError:
        torch_ok = False
    for name, (builder, fc, *_rest) in SCENES.items():
        d = os.path.join(out, name)
        task = np.load(os.path.join(d, "task.npz"))
        sc = _scene(builder)
        tx, rx, depth = task["tx"], task["rx"], int(task["depth"])
        row = dict(triangles=int(task["n_triangles"]), receivers=int(len(rx)), max_depth=depth, fc=float(fc))
        kw = dict(max_depth=depth, diffraction=False, ground=False, wall_model="slab", n_rays=100000)
        runs = [("propagon 2.3 engine, NumPy", "brute", "numpy"), ("propagon 2.4, NumPy", "bvh", "numpy")]
        if torch_ok:
            runs.append(("propagon 2.4, PyTorch CPU", "bvh", "torch"))
            import torch
            if torch.cuda.is_available():
                runs.append(("propagon 2.4, PyTorch CUDA", "bvh", "torch-cuda"))
        timing = {}
        paths = None
        for label, engine, be in runs:
            if engine == "brute" and row["triangles"] > 5000:
                continue                                   # minutes: skip the old engine on big scenes
            bk = dict(name="numpy") if be == "numpy" else dict(name="torch", device="cuda" if be == "torch-cuda" else "cpu")
            ts = []
            with pg.use_backend(**bk):
                for r in range(repeats):
                    rt = pg.RayTracer(sc, engine=engine, **kw)
                    t = time.perf_counter()
                    p = rt.trace(tx, rx, fc)
                    ts.append(time.perf_counter() - t)
            timing[label] = float(np.median(ts))
            if paths is None:
                paths = p
            print(name, label, f"{timing[label]:.2f} s")
        row["time_s"] = timing
        import glob
        row["sionna"] = []
        for s_path in sorted(glob.glob(os.path.join(d, "sionna_*.npz")), key=lambda q: int(q.split("_")[-1][:-4])):
            S = np.load(s_path)
            a_s, tau_s = S["a"], S["tau"]
            g_p = paths.path_gain("V")
            tot = dict(matched=0, only_propagon=0, only_sionna=0)
            worst, tot_db = 0.0, []
            for i in range(len(rx)):
                v = paths.valid[i]
                ks = (np.abs(a_s[i]) > 0) & (tau_s[i] >= 0)
                m, e0, e1, w = _match(paths.delay[i, v], g_p[i, v], tau_s[i, ks], np.abs(a_s[i, ks]) ** 2)
                tot["matched"] += m
                tot["only_propagon"] += e0
                tot["only_sionna"] += e1
                worst = max(worst, w)
                gp, gs = g_p[i, v].sum(), (np.abs(a_s[i, ks]) ** 2).sum()
                if gp > 0 and gs > 0:
                    tot_db.append(10 * np.log10(gp / gs))
            row["sionna"].append(dict(version=str(S["version"]), variant=str(S["variant"]), rays=int(S["samples"]),
                                      time_s=float(S["t"]), first_call_s=float(S["t_first"]), paths=tot,
                                      max_path_gain_diff_db=float(worst),
                                      total_gain_diff_db=dict(median=float(np.median(tot_db)),
                                                              max_abs=float(np.max(np.abs(tot_db))))))
            print(name, int(S["samples"]), tot, f"worst path {worst:.3f} dB")
        results["scenes"][name] = row
    path = os.path.join(os.path.dirname(__file__), "..", "docs", "raytrace-benchmark.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    print("wrote", os.path.normpath(path))


# --------------------------------------------------------------------------- #
# 2.5: interaction physics (refraction through walls, diffraction mixed with
# reflections) on the same exported scenes
# --------------------------------------------------------------------------- #
PHYSICS = {
    # case: (Sionna PathSolver flags, Propagon RayTracer flags, max depth)
    "refraction": (dict(refraction=True, diffraction=False),
                   dict(refraction=True, max_transmissions=2, diffraction=False), 2),
    "diffraction": (dict(refraction=False, diffraction=True, diffraction_lit_region=True),
                    dict(diffraction=True, mixed=True), 2),
}
PHYSICS_SCENES = ("chicago-south-loop", "grid-8x8")


def sionna_physics(out, samples=10**6):
    import mitsuba as mi
    import sionna.rt as srt

    for name in PHYSICS_SCENES:
        d = os.path.join(out, name)
        task = np.load(os.path.join(d, "task.npz"))
        scene = srt.load_scene(os.path.join(d, "scene.xml"))
        scene.frequency = float(task["fc"])
        arr = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.tx_array, scene.rx_array = arr, arr
        scene.add(srt.Transmitter("tx", position=mi.Point3f(*[float(x) for x in task["tx"]])))
        for i, p in enumerate(task["rx"]):
            scene.add(srt.Receiver(f"rx{i}", position=mi.Point3f(*[float(x) for x in p])))
        for case, (flags, _, depth) in PHYSICS.items():
            solver = srt.PathSolver()
            kw = dict(max_depth=depth, los=True, specular_reflection=True, diffuse_reflection=False,
                      synthetic_array=True, samples_per_src=samples, max_num_paths_per_src=10**7, **flags)
            solver(scene, **kw)                               # compile
            t = time.perf_counter()
            paths = solver(scene, **kw)
            a, tau = paths.cir(normalize_delays=False, out_type="numpy")
            dt = time.perf_counter() - t
            a = np.asarray(a)[:, 0, 0, 0, :, 0]
            tau = np.asarray(tau).reshape(a.shape[0], -1)
            inter = np.asarray(paths.interactions.numpy() if hasattr(paths.interactions, "numpy")
                               else paths.interactions)
            np.savez(os.path.join(d, f"sionna_{case}.npz"), a=a, tau=tau, t=dt, inter=inter,
                     version=getattr(srt, "__version__", "?"), variant=mi.variant())
            print(name, case, f"{dt:.2f} s", a.shape)


def _grazing_deg(rt, p, tx, i, j):
    """Angle (deg) between the incident wave and the nearer face of the wedge, for a
    single-diffraction path ``j`` of receiver ``i``."""
    E = rt.edges
    e, Q = p.faces[i, j, 0], p.points[i, j, 0]
    v = tx - Q
    u = v - (v @ E.e[e]) * E.e[e]
    a = np.degrees(np.mod(np.arctan2(u @ E.n0[e], u @ E.t0[e]), 2 * np.pi))
    return float(min(a, E.n[e] * 180.0 - a))


def compare_physics(out):
    import propagon as pg

    res = dict(propagon=pg.__version__, cases={})
    for case, (_, flags, depth) in PHYSICS.items():
        res["cases"][case] = {}
        for name in PHYSICS_SCENES:
            builder, fc = SCENES[name][0], SCENES[name][1]
            d = os.path.join(out, name)
            task = np.load(os.path.join(d, "task.npz"))
            S = np.load(os.path.join(d, f"sionna_{case}.npz"))
            sc = _scene(builder)
            rx = task["rx"]
            rt = pg.RayTracer(sc, max_depth=depth, ground=False, wall_model="slab", n_rays=100000, **flags)
            t = time.perf_counter()
            p = rt.trace(task["tx"], rx, fc)
            dt = time.perf_counter() - t
            g = p.path_gain("V")
            n_int = (p.interactions > 0).sum(-1) + (p.transmissions if p.transmissions is not None else 0)
            keep = p.valid & (n_int <= depth)               # Sionna counts every interaction in max_depth
            tot = dict(matched=0, only_propagon=0, only_sionna=0)
            by = {}
            tot_db, diffs = [], []
            for i in range(len(rx)):
                v = keep[i]
                ks = (np.abs(S["a"][i]) > 0) & (S["tau"][i] >= 0)
                d0, g0 = p.delay[i, v], g[i, v]
                d1, g1 = S["tau"][i, ks], np.abs(S["a"][i, ks]) ** 2
                used = np.zeros(len(d1), bool)
                strong = g0.max() / 1e3 if len(g0) else 0.0       # paths within 30 dB of the strongest
                for jj, (di, gi, kd) in enumerate(zip(d0, g0, p.kind[i, v])):
                    j = np.nonzero(~used & (np.abs(d1 - di) < 1e-10))[0]
                    nm = pg.raytrace.KIND_NAMES[int(kd)]
                    b = by.setdefault(nm, dict(matched=0, only_propagon=0, diff_db=[], diff_strong_db=[]))
                    if len(j):
                        k = j[np.argmin(np.abs(d1[j] - di))]
                        used[k] = True
                        tot["matched"] += 1
                        b["matched"] += 1
                        b["diff_db"].append(10 * np.log10(gi / g1[k]))
                        if gi >= strong:
                            b["diff_strong_db"].append(10 * np.log10(gi / g1[k]))
                        jp = np.nonzero(v)[0][jj]
                        if kd == pg.raytrace.KIND_DIFFRACTION and n_int[i, jp] == 1:
                            gz = _grazing_deg(rt, p, task["tx"], i, jp)
                            key = "single_grazing" if gz < 10 else "single_not_grazing"
                            b.setdefault(key, []).append(10 * np.log10(gi / g1[k]))
                    else:
                        tot["only_propagon"] += 1
                        b["only_propagon"] += 1
                tot["only_sionna"] += int((~used).sum())
                gp, gs = g0.sum(), g1.sum()
                if gp > 0 and gs > 0:
                    tot_db.append(10 * np.log10(gp / gs))
            for b in by.values():
                for key, lab in (("single_grazing", "single_diffraction_grazing_db"),
                                 ("single_not_grazing", "single_diffraction_not_grazing_db")):
                    if key in b:
                        x = np.abs(np.array(b.pop(key)))
                        b[lab] = dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)), n=int(len(x)))
                for key, lab in (("diff_db", "path_diff_db"), ("diff_strong_db", "strong_path_diff_db")):
                    x = np.abs(np.array(b.pop(key))) if len(b[key]) else np.zeros(1)
                    b[lab] = dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)), max=float(x.max()),
                                  n=int(len(x)))
            row = dict(paths=tot, by_kind=by, time_s=dict(propagon=dt, sionna=float(S["t"])),
                       total_gain_diff_db=dict(median=float(np.median(np.abs(tot_db))),
                                               p90=float(np.percentile(np.abs(tot_db), 90)),
                                               max=float(np.max(np.abs(tot_db)))))
            res["cases"][case][name] = row
            print(case, name, tot, {k: (v["matched"], round(v["path_diff_db"]["median"], 3),
                                        round(v["strong_path_diff_db"]["median"], 3)) for k, v in by.items()},
                  "total", {k: round(v, 3) for k, v in row["total_gain_diff_db"].items()})
    suffix = "" if os.environ.get("COMPARE_MATERIAL", "concrete") == "concrete" else "-" + os.environ["COMPARE_MATERIAL"]
    path = os.path.join(os.path.dirname(__file__), "..", "docs", f"interaction-benchmark{suffix}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    step, out = sys.argv[1], sys.argv[2]
    if step == "sionna":
        for n in (sys.argv[3:] or ["1000000"]):
            sionna(out, samples=int(float(n)))
    elif step == "sionna-physics":
        sionna_physics(out)
    else:
        {"export": export, "compare": compare, "compare-physics": compare_physics}[step](out)
