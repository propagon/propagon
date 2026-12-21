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

Since 2.6 three steps compare the Doppler shifts of a moving scene
(``docs/doppler-benchmark.json``): the 8 by 8 grid with 24 metal vehicles (cars,
vans, buses, trucks) driving along the streets, a moving roadside transmitter at
6 m and moving receivers, line of sight and reflections up to two bounces:

    python tools/compare_sionna_rt.py export-doppler OUT
    SIONNA_PY tools/compare_sionna_rt.py sionna-doppler OUT
    python tools/compare_sionna_rt.py compare-doppler OUT

Since 2.7 two steps compare radio maps (``docs/radiomap-benchmark.json``) on the
8 by 8 grid exported by ``export``: a 400 m square map of 4 m cells at 1.5 m,
line of sight and reflections up to two bounces, first with an isotropic
transmitter, then with a 4 by 4 TR 38.901 array and a steering precoder.
Sionna's map is the mean over each cell from its shoot-and-bounce rays;
Propagon's is the mean of 3 by 3 traced points per cell:

    SIONNA_PY tools/compare_sionna_rt.py sionna-radiomap OUT
    python tools/compare_sionna_rt.py compare-radiomap OUT

Since 2.8 two steps compare gradients (``docs/gradient-benchmark.json``) on the
exported 8 by 8 grid, first 300 receivers: line of sight and reflections up to
three bounces, then line of sight, one reflection and transmission through up
to two walls. Sionna differentiates its paths with Dr.Jit (evaluated loops,
forward mode for scalar parameters, reverse mode for receiver positions),
Propagon with :class:`propagon.difftrace.DiffTracer`. The quantity is the log
of each receiver's path gain with a vertically polarised receive antenna, and
its derivatives with respect to the transmitter and receiver positions and the
wall permittivity, conductivity and thickness, on the receivers where both tools
find the same paths:

    SIONNA_PY tools/compare_sionna_rt.py sionna-gradients OUT
    python tools/compare_sionna_rt.py compare-gradients OUT

Since 2.9 three steps load scene files in both tools (``docs/scene-benchmark.json``):
Sionna RT's own example scenes ``simple_street_canyon_with_cars`` and ``munich``
read by :func:`propagon.load_scene` from Sionna's Mitsuba XML, and a Propagon
city with cars written by :func:`propagon.save_scene` and read by Sionna. Line of
sight and specular reflections (up to three bounces in the street canyon, two in
the other scenes), receivers outdoors at 1.5 m. ``SIONNA_SCENES`` is the folder
of Sionna's scenes (``python -c "import os, sionna.rt as r;
print(os.path.dirname(os.path.dirname(r.scene.munich)))"``):

    SIONNA_SCENES=... python tools/compare_sionna_rt.py export-scenes OUT
    SIONNA_PY tools/compare_sionna_rt.py sionna-scenes OUT
    python tools/compare_sionna_rt.py compare-scenes OUT

Since 2.9 two more steps compare radar echoes (``docs/radar-benchmark.json``) on
the Propagon city written by ``export-scenes``: a transmitter at 10 m, a
monostatic receiver at the transmitter and 60 bistatic receivers, at 28 GHz.
Targets: a point of constant 10 m^2 RCS, and a TR 38.901 Clause 7.9.2 vehicle
with five scattering points (RCS model 2, no random parts) turned by 30
degrees. Line of sight and specular reflections, at most three interactions
per echo counting the target (Sionna's ``RCSSolver`` and
:func:`propagon.radar.radar_echoes` with ``max_depth=3``):

    SIONNA_PY tools/compare_sionna_rt.py sionna-radar OUT
    python tools/compare_sionna_rt.py compare-radar OUT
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


# --------------------------------------------------------------------------- #
# Doppler of a moving scene (2.6)
# --------------------------------------------------------------------------- #
DOPPLER_TX, DOPPLER_TX_V, DOPPLER_FC = [0.0, 0.0, 6.0], [0.0, 2.0, 0.0], 28e9   # roadside unit


def _doppler_scene():
    """The 8 by 8 grid plus 24 cars on the streets (positions, headings and speeds from a fixed seed)."""
    from propagon import objects as O
    sc = _scene("grid8")
    rng = np.random.default_rng(5)
    pitch = 80.0
    lanes = (np.arange(-3, 4) * pitch)            # street centre lines between the blocks
    k = 0
    while k < 24:
        along_x = rng.random() < 0.5
        lane = 0.0 if k < 16 else float(rng.choice(lanes))     # most on the transmitter's two streets
        c = lane + rng.choice([-1, 1]) * 2.5
        u = float(rng.uniform(-280, 280))
        pos = (u, c, 0.0) if along_x else (c, u, 0.0)
        heading = rng.choice([0.0, 180.0]) + (0.0 if along_x else 90.0)
        speed = float(rng.uniform(5, 25))
        v = speed * np.array([np.cos(np.radians(heading)), np.sin(np.radians(heading)), 0.0])
        make = (O.car, O.van, O.bus, O.truck)[int(rng.integers(4))]
        car = make(name=f"car{k}", position=pos, orientation=(heading, 0, 0), velocity=v)
        tris = car.world_triangles()
        if np.any(sc.inside(tris.reshape(-1, 3) + [0, 0, 0.01]) >= 0):
            continue
        if any(np.linalg.norm(o.position - car.position) < 8 for o in sc.objects.values()):
            continue
        sc.add_object(car)
        k += 1
    # receivers on the sidewalks and streets near the transmitter's two streets and one street over
    u = rng.uniform(-300, 300, 2000)
    w = rng.choice([0.0, 80.0, -80.0], 2000) + rng.uniform(-9, 9, 2000)
    xy = np.where((rng.random(2000) < 0.5)[:, None], np.c_[u, w], np.c_[w, u])
    rx = np.c_[xy, np.full(2000, 1.5)]
    rx = rx[sc.inside(rx) < 0]
    clear = np.array([all(np.max(np.abs(r[:2] - o.position[:2])) > 9.0 for o in sc.objects.values()) for r in rx])
    rx = rx[clear][:400]
    vr = np.c_[rng.uniform(-15, 15, (len(rx), 2)), np.zeros(len(rx))]
    return sc, rx, vr


def export_doppler(out):
    sc, rx, vr = _doppler_scene()
    d = os.path.join(out, "doppler")
    os.makedirs(os.path.join(d, "meshes"), exist_ok=True)
    tris, _, _, _ = sc.triangles()
    obj = sc.triangle_objects()
    _write_ply(os.path.join(d, "meshes", "buildings.ply"), tris[obj < 0])
    shapes = ('  <shape type="ply" id="mesh-buildings">\n    <string name="filename" value="meshes/buildings.ply"/>\n'
              '    <boolean name="face_normals" value="true"/>\n    <ref id="concrete" name="bsdf"/>\n  </shape>\n')
    for j, o in enumerate(sc.objects.values()):
        _write_ply(os.path.join(d, "meshes", f"{o.name}.ply"), o.world_triangles())
        shapes += (f'  <shape type="ply" id="mesh-{o.name}">\n    <string name="filename" value="meshes/{o.name}.ply"/>\n'
                   '    <boolean name="face_normals" value="true"/>\n    <ref id="metal" name="bsdf"/>\n  </shape>\n')
    with open(os.path.join(d, "scene.xml"), "w") as f:
        f.write('<scene version="2.1.0">\n'
                '  <bsdf type="itu-radio-material" id="concrete">\n    <string name="type" value="concrete"/>\n'
                '    <float name="thickness" value="0.2"/>\n  </bsdf>\n'
                '  <bsdf type="itu-radio-material" id="metal">\n    <string name="type" value="metal"/>\n'
                '    <float name="thickness" value="0.002"/>\n  </bsdf>\n' + shapes + '</scene>\n')
    np.savez(os.path.join(d, "task.npz"), tx=np.array(DOPPLER_TX), tx_v=np.array(DOPPLER_TX_V), rx=rx, rx_v=vr,
             fc=DOPPLER_FC, depth=2, names=np.array([o.name for o in sc.objects.values()]),
             car_v=np.array([o.velocity for o in sc.objects.values()]))
    print("doppler:", len(tris), "triangles,", len(sc.objects), "cars,", len(rx), "receivers")


def sionna_doppler(out, samples=10**6):
    import mitsuba as mi
    import sionna.rt as srt

    d = os.path.join(out, "doppler")
    task = np.load(os.path.join(d, "task.npz"))
    scene = srt.load_scene(os.path.join(d, "scene.xml"), merge_shapes=False)
    scene.frequency = float(task["fc"])
    arr = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.tx_array, scene.rx_array = arr, arr
    scene.add(srt.Transmitter("tx", position=mi.Point3f(*[float(x) for x in task["tx"]]),
                              velocity=mi.Vector3f(*[float(x) for x in task["tx_v"]])))
    for i, (p, v) in enumerate(zip(task["rx"], task["rx_v"])):
        scene.add(srt.Receiver(f"rx{i}", position=mi.Point3f(*[float(x) for x in p]),
                               velocity=mi.Vector3f(*[float(x) for x in v])))
    for n, v in zip(task["names"], task["car_v"]):
        scene.objects[str(n)].velocity = mi.Vector3f(*[float(x) for x in v])
    solver = srt.PathSolver()
    kw = dict(max_depth=int(task["depth"]), los=True, specular_reflection=True, diffuse_reflection=False,
              refraction=False, diffraction=False, synthetic_array=True, samples_per_src=samples,
              max_num_paths_per_src=10**7)
    solver(scene, **kw)
    t = time.perf_counter()
    paths = solver(scene, **kw)
    a, tau = paths.cir(normalize_delays=False, out_type="numpy")
    fd = paths.doppler.numpy() if hasattr(paths.doppler, "numpy") else np.asarray(paths.doppler)
    dt = time.perf_counter() - t
    a = np.asarray(a)[:, 0, 0, 0, :, 0]
    tau = np.asarray(tau).reshape(a.shape[0], -1)
    fd = np.asarray(fd).reshape(a.shape[0], -1)
    np.savez(os.path.join(d, "sionna_doppler.npz"), a=a, tau=tau, fd=fd, t=dt,
             version=getattr(srt, "__version__", "?"), variant=mi.variant())
    print("doppler", f"{dt:.2f} s", a.shape)


def compare_doppler(out):
    import propagon as pg

    d = os.path.join(out, "doppler")
    task = np.load(os.path.join(d, "task.npz"))
    S = np.load(os.path.join(d, "sionna_doppler.npz"))
    sc, rx, vr = _doppler_scene()
    assert np.allclose(rx, task["rx"])
    rt = pg.RayTracer(sc, max_depth=2, ground=False, wall_model="slab", diffraction=False, n_rays=100000)
    t = time.perf_counter()
    p = rt.trace(task["tx"], rx, float(task["fc"]), tx_velocity=task["tx_v"], rx_velocity=vr)
    dt = time.perf_counter() - t
    from propagon.raytrace import path_doppler
    car = path_doppler(p.tx, p.points, p.interactions, p.dod, p.doa, p.valid, p.fc, np.zeros(3), np.zeros(3),
                       list(sc.objects.values()))
    both, only_p, only_s, dfd, dfd_car, n_car = 0, 0, 0, [], [], 0
    for i in range(len(rx)):
        ok = np.abs(S["a"][i]) > 0
        ts, fs = S["tau"][i][ok], S["fd"][i][ok]
        v = p.valid[i]
        tp, fp, cp = p.delay[i, v], p.doppler[i, v], np.abs(car[i, v]) > 1e-9
        used = np.zeros(len(ts), bool)
        for k in range(len(tp)):
            m = np.nonzero(~used & (np.abs(ts - tp[k]) < 1e-11))[0]
            if not len(m):
                only_p += 1
                continue
            j = m[np.argmin(np.abs(fs[m] - fp[k]))]        # equal delays: pick the matching Doppler
            used[j] = True
            both += 1
            dfd.append(abs(fs[j] - fp[k]))
            if cp[k]:
                n_car += 1
                dfd_car.append(abs(fs[j] - fp[k]))
        only_s += int((~used).sum())
    q = lambda x: dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(np.max(x))) \
        if len(x) else None                                                    # noqa: E731
    res = dict(propagon=pg.__version__, sionna=str(S["version"]), sionna_variant=str(S["variant"]),
               fc=float(task["fc"]), cars=len(sc.objects), receivers=len(rx), paths_both=both,
               only_propagon=only_p, only_sionna=only_s, paths_touching_cars=n_car,
               doppler_diff_hz=q(dfd), doppler_diff_hz_car_paths=q(dfd_car),
               max_abs_doppler_hz=float(np.abs(p.doppler).max()),
               time_s=dict(propagon=round(dt, 2), sionna=round(float(S["t"]), 2)),
               cpu=platform.processor() or platform.machine())
    print(json.dumps(res, indent=1))
    path = os.path.join(os.path.dirname(__file__), "..", "docs", "doppler-benchmark.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", os.path.normpath(path))


# --------------------------------------------------------------------------- #
# Radio maps (2.7)
# --------------------------------------------------------------------------- #
RM_SCENE, RM_SIZE, RM_CELL, RM_Z = "grid-8x8", 400.0, 4.0, 1.5
RM_TX, RM_YAW_DEG, RM_STEER_DEG = [0.0, 0.0, 20.0], 45.0, (20.0, -8.0)   # steer: azimuth, elevation in the array frame


def _steer_local(az_deg, el_deg):
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def sionna_radiomap(out, samples=10**7):
    import mitsuba as mi
    import sionna.rt as srt

    d = os.path.join(out, RM_SCENE)
    task = np.load(os.path.join(d, "task.npz"))
    res = {}
    for case in ("iso", "precoded"):
        scene = srt.load_scene(os.path.join(d, "scene.xml"))
        scene.frequency = float(task["fc"])
        if case == "iso":
            scene.tx_array = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        else:
            scene.tx_array = srt.PlanarArray(num_rows=4, num_cols=4, vertical_spacing=0.5, horizontal_spacing=0.5,
                                             pattern="tr38901", polarization="V")
        scene.rx_array = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.add(srt.Transmitter("tx", position=mi.Point3f(*RM_TX),
                                  orientation=mi.Point3f(float(np.radians(RM_YAW_DEG)), 0.0, 0.0)))
        kw = dict(center=mi.Point3f(0.0, 0.0, RM_Z), orientation=mi.Point3f(0, 0, 0),
                  size=mi.Point2f(RM_SIZE, RM_SIZE), cell_size=mi.Point2f(RM_CELL, RM_CELL),
                  samples_per_tx=samples, max_depth=2, los=True, specular_reflection=True,
                  diffuse_reflection=False, refraction=False, diffraction=False)
        if case == "precoded":
            lam = 299792458.0 / float(task["fc"])
            pos = np.asarray(scene.tx_array.positions(lam).numpy())
            pos = pos.T if pos.shape[0] == 3 and pos.shape[-1] != 3 else pos   # (N, 3) local
            w = np.exp(-1j * 2 * np.pi / lam * pos @ _steer_local(*RM_STEER_DEG)) / np.sqrt(len(pos))
            kw["precoding_vec"] = (mi.Float(w.real.astype(np.float32)), mi.Float(w.imag.astype(np.float32)))
        solver = srt.RadioMapSolver()
        solver(scene, **kw)                                                    # compile
        t = time.perf_counter()
        rmap = solver(scene, **kw)
        dt = time.perf_counter() - t
        g = np.asarray(rmap.path_gain.numpy())[0]                              # forces the evaluation
        dt = time.perf_counter() - t
        c = np.asarray(rmap.cell_centers.numpy())
        res[case] = dict(g=g, c=c, t=dt)
        print("radio map", case, g.shape, f"{dt:.2f} s")
    np.savez(os.path.join(d, "sionna_radiomap.npz"), g_iso=res["iso"]["g"], g_pre=res["precoded"]["g"],
             centers=res["iso"]["c"], t_iso=res["iso"]["t"], t_pre=res["precoded"]["t"], samples=samples,
             version=getattr(srt, "__version__", "?"), variant=mi.variant())


def compare_radiomap(out):
    import propagon as pg
    from propagon import radiomap as rm
    from propagon.coverage import Site

    d = os.path.join(out, RM_SCENE)
    task = np.load(os.path.join(d, "task.npz"))
    S = np.load(os.path.join(d, "sionna_radiomap.npz"))
    fc = float(task["fc"])
    sc = _scene(SCENES[RM_SCENE][0])
    n = int(round(RM_SIZE / RM_CELL))
    x = (np.arange(n) - (n - 1) / 2) * RM_CELL
    surf = rm.ground(x, x, RM_Z, sc, cell_samples=3)
    cen = S["centers"].reshape(-1, 3)
    assert np.allclose(np.sort(cen[:, 0]), np.sort(surf.points[:, 0]), atol=1e-3), "cell grids differ"
    rt = pg.RayTracer(sc, max_depth=2, ground=False, wall_model="slab", diffraction=False, n_rays=100000)
    out_res = dict(propagon=pg.__version__, sionna=str(S["version"]), sionna_variant=str(S["variant"]),
                   sionna_samples=int(S["samples"]), fc=fc, cells=int(n * n), cell_m=RM_CELL, cases={})
    ant = pg.AntennaArray(4, 4, polarization="V", element="3gpp")
    w = rm.steering_precoder(ant, rotation_matrix_deg(RM_YAW_DEG) @ _steer_local(*RM_STEER_DEG), fc,
                             orientation=(RM_YAW_DEG, 0.0, 0.0))
    for case, site, prec, key, tkey in (("isotropic", Site(RM_TX), None, "g_iso", "t_iso"),
                                       ("precoded 4x4", Site(RM_TX, antenna=ant, azimuth_deg=RM_YAW_DEG), w,
                                        "g_pre", "t_pre")):
        t = time.perf_counter()
        m = rm.radio_map([site], surf, fc, tracer=rt, precoders=[prec] if prec is not None else None)
        dt = time.perf_counter() - t
        gp = m.path_gain[0]                                                     # (M,) row-major (y, x)
        gs = np.asarray(S[key]).reshape(-1)
        # Sionna cell order: match by cell centre
        order = np.lexsort((np.round(cen[:, 0], 3), np.round(cen[:, 1], 3)))
        mine = np.lexsort((np.round(surf.points[:, 0], 3), np.round(surf.points[:, 1], 3)))
        a, b = gp[mine], gs[order]
        ok = surf.valid[mine] & (a > 0) & (b > 0)
        diff = 10 * np.log10(a[ok]) - 10 * np.log10(b[ok])
        strong = ok & (10 * np.log10(np.maximum(a, 1e-30)) > np.nanmax(10 * np.log10(np.maximum(a, 1e-30))) - 60)
        ds = 10 * np.log10(a[strong]) - 10 * np.log10(b[strong])
        only_p = int((surf.valid[mine] & (a > 0) & ~(b > 0)).sum())
        only_s = int((surf.valid[mine] & ~(a > 0) & (b > 0)).sum())
        q = lambda v: dict(median=float(np.median(np.abs(v))), p90=float(np.percentile(np.abs(v), 90)),  # noqa: E731
                           mean_signed=float(np.mean(v)))
        out_res["cases"][case] = dict(cells_both=int(ok.sum()), only_propagon=only_p, only_sionna=only_s,
                                      diff_db=q(diff), diff_db_within_60db=q(ds),
                                      time_s=dict(propagon=round(dt, 2), sionna=round(float(S[tkey]), 2)))
        print(case, json.dumps(out_res["cases"][case]))
    # the same map with one traced point per cell (no cell averaging)
    one = rm.ground(x, x, RM_Z, sc)
    t = time.perf_counter()
    rm.radio_map([Site(RM_TX)], one, fc, tracer=rt)
    out_res["time_one_point_per_cell_s"] = round(time.perf_counter() - t, 2)
    path = os.path.join(os.path.dirname(__file__), "..", "docs", "radiomap-benchmark.json")
    with open(path, "w") as f:
        json.dump(out_res, f, indent=1)
    print("wrote", os.path.normpath(path))


# --------------------------------------------------------------------------- #
# 2.8: gradients
# --------------------------------------------------------------------------- #
GRAD_RX = 300
GRAD_CASES = {
    # case: (Sionna flags, Propagon flags)
    "reflection": (dict(max_depth=3, specular_reflection=True, refraction=False),
                   dict(max_depth=3, diffraction=False)),
    "refraction": (dict(max_depth=1, specular_reflection=True, refraction=True),
                   dict(max_depth=1, diffraction=False, refraction=True, max_transmissions=2)),
}
GRAD_PARAMS = ("relative_permittivity", "conductivity", "thickness", "tx0", "tx1", "tx2")


def sionna_gradients(out, samples=10**6):
    import drjit as dr
    import mitsuba as mi
    import sionna.rt as srt

    d = os.path.join(out, "grid-8x8")
    task = np.load(os.path.join(d, "task.npz"))
    rx = task["rx"][:GRAD_RX]

    def build():
        scene = srt.load_scene(os.path.join(d, "scene.xml"))
        scene.frequency = float(task["fc"])
        arr = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.tx_array, scene.rx_array = arr, arr
        scene.add(srt.Transmitter("tx", position=mi.Point3f(*[float(x) for x in task["tx"]])))
        for i, p in enumerate(rx):
            scene.add(srt.Receiver(f"rx{i}", position=mi.Point3f(*[float(x) for x in p])))
        return scene

    flat = lambda x: np.array(x).ravel()                     # noqa: E731
    for case, (flags, _) in GRAD_CASES.items():
        solver = srt.PathSolver()
        solver.loop_mode = "evaluated"                       # symbolic loops have no gradients
        kw = dict(los=True, diffuse_reflection=False, diffraction=False, synthetic_array=True,
                  samples_per_src=samples, max_num_paths_per_src=10**7, **flags)

        def log_gain(scene):
            paths = solver(scene, **kw)
            ar, ai = paths.a
            g = dr.sum(dr.square(ar) + dr.square(ai), axis=-1)
            a, tau = paths.cir(normalize_delays=False, out_type="numpy")
            return dr.log(dr.maximum(g, 1e-30)), np.asarray(tau).reshape(len(rx), -1), \
                np.asarray(a)[:, 0, 0, 0, :, 0]

        t0 = time.perf_counter()
        res = {}
        scene = build()
        pos = []
        for i in range(len(rx)):
            r = scene.get(f"rx{i}")
            p = mi.Point3f(r.position)
            dr.enable_grad(p)
            r.position = p
            pos.append(p)
        lg, tau, a = log_gain(scene)
        dr.backward(dr.sum(lg, axis=None))                   # each receiver's gain depends on its own position
        res["d_rx"] = np.stack([flat(dr.grad(p)) for p in pos])
        res["tau"], res["a"] = tau, a
        def setter(scene, name):
            if name.startswith("tx"):
                t = scene.get("tx")
                p = mi.Point3f(t.position)
                dr.enable_grad(p)
                t.position = p
                return (p.x, p.y, p.z)[int(name[2])]
            m = scene.radio_materials["concrete"]
            v = mi.Float(getattr(m, name))
            dr.enable_grad(v)
            setattr(m, name, v)
            return v

        for name in GRAD_PARAMS:                              # forward mode: one pass per scalar parameter
            scene = build()
            v = setter(scene, name)
            dr.enable_grad(v)
            lg, _, _ = log_gain(scene)
            dr.forward(v)
            res["d_" + name] = flat(dr.grad(lg))
        np.savez(os.path.join(d, f"sionna_grad_{case}.npz"), rx=rx, t=time.perf_counter() - t0,
                 version=getattr(srt, "__version__", "?"), variant=mi.variant(), **res)
        print(case, f"{time.perf_counter() - t0:.1f} s")


def compare_gradients(out):
    import torch

    import propagon as pg
    from propagon.difftrace import DiffTracer

    d = os.path.join(out, "grid-8x8")
    task = np.load(os.path.join(d, "task.npz"))
    res = dict(propagon=pg.__version__, scene="grid-8x8", receivers=GRAD_RX, cases={},
               quantity="log path gain per receiver, vertically polarised isotropic antennas")
    for case, (_, flags) in GRAD_CASES.items():
        S = np.load(os.path.join(d, f"sionna_grad_{case}.npz"))
        rt = pg.RayTracer(_scene("grid8"), ground=False, wall_model="slab", n_rays=200000, **flags)
        dt = DiffTracer(rt, float(task["fc"]))
        tx = torch.tensor(task["tx"], dtype=torch.float64, requires_grad=True)
        rx = torch.tensor(S["rx"], requires_grad=True)
        dt.parameters("eps_r", "sigma", "thickness")
        t0 = time.perf_counter()
        P = dt.trace(tx, rx)
        g = torch.zeros(P.n_rx, dtype=torch.float64).index_add(0, P.rx_index, P.a[:, 0, 0].abs() ** 2)
        lg = torch.log(g.clamp_min(1e-30))
        d_rx = torch.autograd.grad(lg.sum(), rx, retain_graph=True)[0].numpy()
        ref = P.reference
        N = len(S["rx"])
        match = np.zeros(N, bool)
        for i in range(N):
            d0 = np.sort(ref.delay[i, ref.valid[i]])
            ks = (np.abs(S["a"][i]) > 0) & (S["tau"][i] >= 0)
            d1 = np.sort(S["tau"][i][ks])
            match[i] = len(d0) == len(d1) and len(d0) > 0 and np.allclose(d0, d1, rtol=0, atol=1e-10)
        J = {k: np.zeros(N) for k in GRAD_PARAMS}
        for i in np.nonzero(match)[0]:
            gr = torch.autograd.grad(lg[i], [dt.eps_r, dt.sigma, dt.thickness, tx], retain_graph=True,
                                     allow_unused=True)
            gr = [z if z is not None else torch.zeros(3, dtype=torch.float64) for z in gr]
            J["relative_permittivity"][i], J["conductivity"][i], J["thickness"][i] = gr[0][0], gr[1][0], gr[2][0]
            J["tx0"][i], J["tx1"][i], J["tx2"][i] = gr[3].numpy()
        t_pg = time.perf_counter() - t0
        cmp = {}
        pairs = [(k, J[k], S["d_" + k]) for k in GRAD_PARAMS] + \
                [(f"rx{c}", d_rx[:, c], S["d_rx"][:, c]) for c in range(3)]
        for name, a, b in pairs:
            a, b = a[match], b[match]
            rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-3 * np.abs(b).max())
            cmp[name] = dict(nrmse=float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2))),
                             median_rel=float(np.median(rel)), p90_rel=float(np.percentile(rel, 90)))
        gdb = 10 * np.log10(g.detach().numpy()[match])
        sdb = 10 * np.log10(np.sum(np.abs(S["a"][match]) ** 2, 1))
        res["cases"][case] = dict(receivers_with_paths=int((g.detach().numpy() > 0).sum()),
                                  receivers_same_paths=int(match.sum()), gradients=cmp,
                                  gain_diff_db_median=float(np.median(np.abs(gdb - sdb))),
                                  time_s=dict(propagon_trace_and_all_gradients=round(t_pg, 2),
                                              sionna_all_passes=round(float(S["t"]), 2)),
                                  sionna=dict(version=str(S["version"]), variant=str(S["variant"])))
        worst = max(v["nrmse"] for v in cmp.values())
        print(case, f"{match.sum()} receivers, worst normalised RMS difference {worst:.1e}")
    path = os.path.join(os.path.dirname(__file__), "..", "docs", "gradient-benchmark.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", os.path.normpath(path))


# --------------------------------------------------------------------------- #
# 2.9: scene files read and written by both tools
# --------------------------------------------------------------------------- #
SCENE_FILES = {
    # name: (Sionna scene folder or None for a Propagon-written city, carrier, tx, rx half-size, n rx, depth)
    "simple_street_canyon_with_cars": ("simple_street_canyon_with_cars", 3.5e9, [-30.0, 0.0, 20.0], 45.0, 200, 3),
    "munich": ("munich", 3.5e9, [8.5, 21.0, 27.0], 250.0, 300, 2),
    "propagon-city-with-cars": (None, 3.5e9, [0.0, 0.0, 20.0], 150.0, 300, 2),
}

# scenes also compared with edge diffraction (edges found from the mesh triangles by both tools)
SCENE_DIFFRACTION = ("simple_street_canyon_with_cars", "propagon-city-with-cars")


def _outdoor(scene, xy, z=1.5, top=1000.0):
    from propagon.mesh import intersect
    a = np.c_[xy, np.full(len(xy), z)]
    b = np.c_[xy, np.full(len(xy), top)]
    return a[intersect(scene, a, b, max_hits=1)["los"]]


def _propagon_city():
    import propagon as pg
    sc = pg.city_grid(4, 4, seed=3, material="itu-concrete")
    rng = np.random.default_rng(5)
    kinds = [pg.objects.car, pg.objects.van, pg.objects.bus]
    for k in range(10):
        along = rng.uniform(-110, 110)
        y = [-40.0, 0.0, 40.0][k % 3] + rng.choice([-3.5, 3.5])
        o = kinds[k % 3](name=f"vehicle {k}", position=(along, y, 0.0), orientation=(0.0 if y > 0 else 180.0, 0, 0))
        sc.add_object(o)
    return sc


def export_scenes(out):
    import glob
    import propagon as pg
    base = os.environ.get("SIONNA_SCENES") or (glob.glob("/tmp/srt/lib/python*/site-packages/sionna/rt/scenes") or [""])[0]
    for name, (folder, fc, tx, R, n, depth) in SCENE_FILES.items():
        d = os.path.join(out, "scenes", name)
        os.makedirs(d, exist_ok=True)
        if folder is None:
            xml = os.path.join(d, "scene.xml")
            pg.save_scene(_propagon_city(), xml, fc=fc)
        else:
            xml = os.path.join(base, folder, folder + ".xml")
        sc = pg.load_scene(xml)
        lo, hi = sc.bounds()
        c = 0.5 * (lo[:2] + hi[:2]) if folder else np.zeros(2)
        rng = np.random.default_rng(7)
        xy = c + rng.uniform(-R, R, (6 * n, 2))
        rx = _outdoor(sc, xy)
        rx = rx[np.linalg.norm(rx[:, :2] - np.array(tx[:2]), axis=1) > 2.0][:n]
        np.savez(os.path.join(d, "task.npz"), xml=xml, tx=np.array(tx, float), rx=rx, fc=fc, depth=depth,
                 n_triangles=len(sc.triangles()[0]))
        print(name, len(sc.triangles()[0]), "triangles,", len(rx), "receivers, ground", sc.import_report.get("ground"))


def sionna_scenes(out, samples=10**6, repeats=2):
    import mitsuba as mi
    import sionna.rt as srt
    for name in SCENE_FILES:
        d = os.path.join(out, "scenes", name)
        task = np.load(os.path.join(d, "task.npz"))
        t0 = time.perf_counter()
        scene = srt.load_scene(str(task["xml"]), merge_shapes=False)
        t_load = time.perf_counter() - t0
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
        for r in range(repeats + 1):
            t = time.perf_counter()
            paths = solver(scene, **kw)
            a, tau = paths.cir(normalize_delays=False, out_type="numpy")
            times.append(time.perf_counter() - t)
        a = np.asarray(a)[:, 0, 0, 0, :, 0]
        tau = np.asarray(tau).reshape(a.shape[0], -1)
        np.savez(os.path.join(d, "sionna.npz"), a=a, tau=tau, t=np.median(times[1:]), t_load=t_load,
                 n_shapes=len(scene.objects), variant=mi.variant(), version=getattr(srt, "__version__", "?"))
        print(name, f"{len(scene.objects)} objects, load {t_load:.2f} s, trace {np.median(times[1:]):.2f} s")
        if name in SCENE_DIFFRACTION:
            kw.update(max_depth=2, diffraction=True, diffraction_lit_region=True)
            t = time.perf_counter()
            paths = solver(scene, **kw)
            a, tau = paths.cir(normalize_delays=False, out_type="numpy")
            a = np.asarray(a)[:, 0, 0, 0, :, 0]
            np.savez(os.path.join(d, "sionna_diffraction.npz"), a=a, tau=np.asarray(tau).reshape(a.shape[0], -1),
                     t=time.perf_counter() - t)


def compare_scenes(out):
    import propagon as pg
    res = dict(propagon=pg.__version__, machine=platform.processor() or platform.machine(), scenes={})
    for name, (folder, *_r) in SCENE_FILES.items():
        d = os.path.join(out, "scenes", name)
        task = np.load(os.path.join(d, "task.npz"))
        S = np.load(os.path.join(d, "sionna.npz"))
        t0 = time.perf_counter()
        sc = pg.load_scene(str(task["xml"]))
        t_load = time.perf_counter() - t0
        rt = pg.RayTracer(sc, max_depth=int(task["depth"]), diffraction=False, wall_model="slab")
        t = time.perf_counter()
        paths = rt.trace(task["tx"], task["rx"], float(task["fc"]))
        t_tr = time.perf_counter() - t
        # Sionna's vertically polarised isotropic receiver collects the theta field only
        g_p = np.where(paths.valid, np.abs(paths.a[..., 0, 0]) ** 2, 0.0)
        tot = dict(matched=0, only_propagon=0, only_sionna=0)
        tot_db, worst, diffs = [], 0.0, []
        for i in range(len(task["rx"])):
            v = paths.valid[i]
            ks = (np.abs(S["a"][i]) > 0) & (S["tau"][i] >= 0)
            m, e0, e1, w = _match(paths.delay[i, v], g_p[i, v], S["tau"][i, ks], np.abs(S["a"][i, ks]) ** 2, tol=1e-10)
            tot["matched"] += m
            tot["only_propagon"] += e0
            tot["only_sionna"] += e1
            worst = max(worst, w)
            gp, gs = g_p[i, v].sum(), (np.abs(S["a"][i, ks]) ** 2).sum()
            if gp > 0 and gs > 0:
                tot_db.append(10 * np.log10(gp / gs))
        res["scenes"][name] = dict(
            source="Sionna RT example scene" if folder else "written by propagon.save_scene, read by Sionna RT",
            triangles=int(task["n_triangles"]), receivers=int(len(task["rx"])), max_depth=int(task["depth"]),
            ground=sc.import_report.get("ground"), paths=tot,
            total_gain_diff_db=dict(median=float(np.median(np.abs(tot_db))), p90=float(np.percentile(np.abs(tot_db), 90)),
                                    max_abs=float(np.max(np.abs(tot_db)))),
            max_path_gain_diff_db=float(worst),
            time_s=dict(propagon_load=round(t_load, 2), propagon_trace=round(t_tr, 2),
                        sionna_load=round(float(S["t_load"]), 2), sionna_trace=round(float(S["t"]), 2)),
            sionna=dict(version=str(S["version"]), variant=str(S["variant"])))
        print(name, tot, f"total gain median {np.median(np.abs(tot_db)):.3f} dB, worst path {worst:.3f} dB, "
              f"trace {t_tr:.1f} s vs {float(S['t']):.1f} s")
        fn = os.path.join(d, "sionna_diffraction.npz")
        if os.path.exists(fn):
            SD = np.load(fn)
            rt = pg.RayTracer(sc, max_depth=2, diffraction=True, mixed=True, wall_model="slab")
            t = time.perf_counter()
            paths = rt.trace(task["tx"], task["rx"], float(task["fc"]))
            t_tr = time.perf_counter() - t
            g_p = np.where(paths.valid, np.abs(paths.a[..., 0, 0]) ** 2, 0.0)
            tot = dict(matched=0, only_propagon=0, only_sionna=0)
            dd = []
            for i in range(len(task["rx"])):
                v = paths.valid[i]
                ks = (np.abs(SD["a"][i]) > 0) & (SD["tau"][i] >= 0)
                m, e0, e1, w = _match(paths.delay[i, v], g_p[i, v], SD["tau"][i, ks], np.abs(SD["a"][i, ks]) ** 2)
                tot["matched"] += m
                tot["only_propagon"] += e0
                tot["only_sionna"] += e1
                gp, gs = g_p[i, v].sum(), (np.abs(SD["a"][i, ks]) ** 2).sum()
                if gp > 0 and gs > 0:
                    dd.append(abs(10 * np.log10(gp / gs)))
            dif = paths.kind == 2
            res["scenes"][name]["diffraction"] = dict(
                paths=tot, diffracted_paths_propagon=int((dif & paths.valid).sum()),
                total_gain_diff_db=dict(median=float(np.median(dd)), p90=float(np.percentile(dd, 90))),
                time_s=dict(propagon_trace=round(t_tr, 2), sionna_trace=round(float(SD["t"]), 2)))
            print(name, "with diffraction", tot, f"total gain median {np.median(dd):.2f} dB, p90 {np.percentile(dd, 90):.2f} dB")
    path = os.path.join(os.path.dirname(__file__), "..", "docs", "scene-benchmark.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", os.path.normpath(path))


# --------------------------------------------------------------------------- #
# 2.9: radar echoes of sensing targets
# --------------------------------------------------------------------------- #
RADAR = dict(fc=28e9, tx=[-60.0, -2.0, 10.0], depth=3)
RADAR_TARGETS = {
    # case: (kind, ground position, yaw deg)
    "point-10m2": ("point", [20.0, 3.0, 1.0], 0.0),
    "vehicle-5": ("vehicle-5", [20.0, 3.0, 0.0], 30.0),
}
VEHICLE = (5.0, 2.0, 1.6)


def _radar_rx(out):
    task = np.load(os.path.join(out, "scenes", "propagon-city-with-cars", "task.npz"))
    return str(task["xml"]), np.r_[[RADAR["tx"]], task["rx"][:60]]


def sionna_radar(out, samples=10**6, repeats=2):
    import mitsuba as mi
    import sionna.rt as srt
    from sionna.rt.rcs import RCSSolver, ConstantRCSSensingTarget
    from sionna.rt.rcs.tr38901 import TR38901SensingTarget
    xml, rx = _radar_rx(out)
    for case, (kind, pos, yaw) in RADAR_TARGETS.items():
        scene = srt.load_scene(xml, merge_shapes=False)
        scene.frequency = RADAR["fc"]
        arr = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.tx_array, scene.rx_array = arr, arr
        scene.add(srt.Transmitter("tx", position=mi.Point3f(*RADAR["tx"])))
        for i, p in enumerate(rx):
            scene.add(srt.Receiver(f"rx{i}", position=mi.Point3f(*[float(x) for x in p])))
        if kind == "point":
            scene.add(ConstantRCSSensingTarget("t", sigma=10.0, position=mi.Point3f(*pos)))
        else:
            L, W, H = VEHICLE
            scene.add(TR38901SensingTarget("t", object_type="vehicle-multi-sp", model_type=2, length=L, width=W,
                                           height=H, position=mi.Point3f(pos[0], pos[1], pos[2] + H / 2),
                                           orientation=mi.Point3f(float(np.radians(yaw)), 0.0, 0.0),
                                           random_sigma_s=False, random_phases=False, random_xpr=False))
        solver = RCSSolver()
        times = []
        for r in range(repeats + 1):
            t = time.perf_counter()
            paths = solver(scene, max_depth=RADAR["depth"], los=True, specular_reflection=True, refraction=False,
                           samples_per_sp=samples)
            a, tau = paths.cir(normalize_delays=False, out_type="numpy")
            times.append(time.perf_counter() - t)
        a = np.asarray(a)[:, 0, 0, 0, :, 0]
        tau = np.asarray(tau).reshape(a.shape[0], -1)
        np.savez(os.path.join(out, f"sionna_radar_{case}.npz"), a=a, tau=tau, t=np.median(times[1:]),
                 variant=mi.variant(), version=getattr(srt, "__version__", "?"))
        print(case, int((np.abs(a) > 0).sum()), "echoes", f"{np.median(times[1:]):.2f} s")


def compare_radar(out):
    import propagon as pg
    from propagon import isac
    xml, rx = _radar_rx(out)
    sc = pg.load_scene(xml)
    res = dict(propagon=pg.__version__, fc=RADAR["fc"], receivers=int(len(rx)), cases={})
    for case, (kind, pos, yaw) in RADAR_TARGETS.items():
        S = np.load(os.path.join(out, f"sionna_radar_{case}.npz"))
        rt = pg.RayTracer(sc, max_depth=RADAR["depth"] - 1, diffraction=False, wall_model="slab")
        if kind == "point":
            target = pg.radar.PointTarget(pos, rcs=10.0)
        else:
            target = isac.SensingTarget(position=pos, kind=kind, orientation=(yaw, 0.0, 0.0), size=VEHICLE)
        t = time.perf_counter()
        e = pg.radar.radar_echoes(rt, RADAR["tx"], rx, target, RADAR["fc"], max_depth=RADAR["depth"],
                                  near_field="deterministic")
        t_pg = time.perf_counter() - t
        g = np.where(e.valid, np.abs(e.a[..., 0, 0]) ** 2, 0.0)
        tot = dict(matched=0, only_propagon=0, only_sionna=0)
        worst, dd = 0.0, []
        for i in range(len(rx)):
            v = e.valid[i]
            ks = np.abs(S["a"][i]) > 0
            m, e0, e1, w = _match(e.delay[i, v], g[i, v], S["tau"][i, ks], np.abs(S["a"][i, ks]) ** 2, tol=1e-10)
            tot["matched"] += m
            tot["only_propagon"] += e0
            tot["only_sionna"] += e1
            worst = max(worst, w)
            gs = (np.abs(S["a"][i, ks]) ** 2).sum()
            if g[i].sum() > 0 and gs > 0:
                dd.append(abs(10 * np.log10(g[i].sum() / gs)))
        res["cases"][case] = dict(echoes=tot, max_echo_gain_diff_db=float(worst),
                                  total_gain_diff_db=dict(median=float(np.median(dd)), max=float(np.max(dd))),
                                  time_s=dict(propagon=round(t_pg, 2), sionna=round(float(S["t"]), 2)),
                                  sionna=dict(version=str(S["version"]), variant=str(S["variant"])))
        print(case, tot, f"worst echo {worst:.3f} dB, total median {np.median(dd):.4f} dB, {t_pg:.2f} s vs {float(S['t']):.2f} s")
    path = os.path.join(os.path.dirname(__file__), "..", "docs", "radar-benchmark.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", os.path.normpath(path))


def rotation_matrix_deg(yaw):
    from propagon.geometry import rotation_matrix
    return rotation_matrix(yaw, 0.0, 0.0)


if __name__ == "__main__":
    step, out = sys.argv[1], sys.argv[2]
    if step == "sionna":
        for n in (sys.argv[3:] or ["1000000"]):
            sionna(out, samples=int(float(n)))
    elif step == "sionna-physics":
        sionna_physics(out)
    elif step == "sionna-doppler":
        sionna_doppler(out)
    elif step == "sionna-gradients":
        sionna_gradients(out)
    elif step == "sionna-radar":
        sionna_radar(out)
    elif step == "sionna-scenes":
        sionna_scenes(out)
    elif step == "sionna-radiomap":
        sionna_radiomap(out, *(int(float(v)) for v in sys.argv[3:4]))
    else:
        {"export": export, "compare": compare, "compare-physics": compare_physics,
         "export-doppler": export_doppler, "compare-doppler": compare_doppler,
         "compare-radiomap": compare_radiomap, "compare-gradients": compare_gradients,
         "export-scenes": export_scenes, "compare-scenes": compare_scenes,
         "compare-radar": compare_radar}[step](out)
