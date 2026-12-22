"""2.13.1: the last gaps against NVIDIA Sionna RT, checked in both tools.

    python    tools/compare_sionna_gaps.py export  OUT   # Propagon env: scenes and tasks
    SIONNA_PY tools/compare_sionna_gaps.py sionna  OUT   # env with `pip install sionna-rt`
    python    tools/compare_sionna_gaps.py compare OUT   # Propagon env -> docs/gaps-benchmark.json

Cases:

* ``absorber``: a city with two perfect absorbers (a wall across a street and a
  kiosk), line of sight and specular reflections up to two bounces. Sionna's
  ``absorber-radio-material`` against Propagon's ``"absorber"`` material.
* ``radiomap``: the shared 8 by 8 street-grid map of 2.7 with the fast
  shoot-and-bounce map mode (``radio_map(method="sbr")``) against Sionna's
  ``RadioMapSolver``: cell means and run time, with the same 10 million rays.
  It reads the scene and Sionna's map that ``compare_sionna_rt.py export`` and
  ``sionna-radiomap`` wrote to RT_OUT:

      python tools/compare_sionna_gaps.py compare-radiomap RT_OUT

* ``speed``: the path-tracing timings of 2.4 (three scenes) and the mixed
  diffraction timings of 2.5 again, with the compiled ray queries, against the
  Sionna times recorded in ``docs/raytrace-benchmark.json`` and
  ``docs/interaction-benchmark.json`` on the same machine:

      python tools/compare_sionna_gaps.py compare-speed RT_OUT

Sionna RT is studied and run here, never copied.
"""
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FC = 28e9


def _outdoor(scene, xy, z=1.5, top=1000.0):
    from propagon.mesh import intersect
    a = np.c_[xy, np.full(len(xy), z)]
    b = np.c_[xy, np.full(len(xy), top)]
    return a[intersect(scene, a, b, max_hits=1)["los"]]


def _absorber_scene():
    import propagon as pg
    sc = pg.city_grid(3, 3, seed=2, material="itu-concrete")
    sc.add_object(pg.objects.box(name="absorber wall", position=(20.0, -40.0, 0.0), length=0.5, width=10.0,
                                 height=8.0, material="absorber"))
    sc.add_object(pg.objects.box(name="absorber kiosk", position=(-40.0, 10.0, 0.0), length=3.0, width=3.0,
                                 height=4.0, material="absorber"))
    return sc


def export(out):
    import propagon as pg
    d = os.path.join(out, "absorber")
    os.makedirs(d, exist_ok=True)
    sc = _absorber_scene()
    xml = pg.save_scene(sc, os.path.join(d, "scene.xml"), fc=FC)
    rng = np.random.default_rng(11)
    rx = _outdoor(sc, rng.uniform(-110, 110, (900, 2)))[:300]
    np.savez(os.path.join(d, "task.npz"), xml=str(xml), tx=np.array([-20.0, -40.0, 3.0]), rx=rx, depth=2)
    print("absorber:", len(rx), "receivers")


def _sionna_paths(xml, tx, rx, depth, samples=10**6):
    import mitsuba as mi
    import sionna.rt as srt
    # Sionna RT 2.2.1 calls frequency_update() on every material when the
    # frequency changes, and its AbsorberRadioMaterial has none: give it a no-op
    if not hasattr(srt.AbsorberRadioMaterial, "frequency_update"):
        srt.AbsorberRadioMaterial.frequency_update = lambda self: None
    scene = srt.load_scene(str(xml), merge_shapes=False)
    scene.frequency = FC
    arr = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.tx_array, scene.rx_array = arr, arr
    scene.add(srt.Transmitter("tx", position=mi.Point3f(*[float(x) for x in tx])))
    for i, p in enumerate(rx):
        scene.add(srt.Receiver(f"rx{i}", position=mi.Point3f(*[float(x) for x in p])))
    solver = srt.PathSolver()
    kw = dict(max_depth=int(depth), los=True, specular_reflection=True, diffuse_reflection=False,
              refraction=False, diffraction=False, synthetic_array=True, samples_per_src=samples,
              max_num_paths_per_src=10**7)
    t = time.perf_counter()
    paths = solver(scene, **kw)
    a, tau = paths.cir(normalize_delays=False, out_type="numpy")
    a = np.asarray(a)[:, 0, 0, 0, :, 0]
    return a, np.asarray(tau).reshape(a.shape[0], -1), time.perf_counter() - t, scene


def sionna(out):
    import sionna.rt as srt
    d = os.path.join(out, "absorber")
    task = np.load(os.path.join(d, "task.npz"))
    a, tau, t, scene = _sionna_paths(task["xml"], task["tx"], task["rx"], task["depth"])
    mats = sorted({type(o.radio_material).__name__ for o in scene.objects.values()})
    np.savez(os.path.join(d, "sionna.npz"), a=a, tau=tau, t=t, materials=mats,
             version=getattr(srt, "__version__", "?"))
    print("absorber: Sionna", mats, f"{t:.2f} s")


def _match(d0, g0, d1, g1, tol=1e-9):
    used = np.zeros(len(d1), bool)
    m, worst = 0, 0.0
    for k in np.argsort(-g0):
        j = np.nonzero(~used & (np.abs(d1 - d0[k]) < tol))[0]
        if len(j):
            used[j[0]] = True
            m += 1
            if g0[k] > 0 and g1[j[0]] > 0:
                worst = max(worst, abs(10 * np.log10(g0[k] / g1[j[0]])))
    return m, len(d0) - m, int((~used).sum()), worst


def compare(out):
    import propagon as pg
    res = dict(propagon=pg.__version__, machine=platform.processor() or platform.machine())
    d = os.path.join(out, "absorber")
    task = np.load(os.path.join(d, "task.npz"))
    S = np.load(os.path.join(d, "sionna.npz"))
    sc = pg.load_scene(str(task["xml"]))
    rt = pg.RayTracer(sc, max_depth=int(task["depth"]), diffraction=False, wall_model="slab")
    paths = rt.trace(task["tx"], task["rx"], FC)
    ref = pg.load_scene(str(task["xml"]))                       # the same scene with the absorbers as concrete
    from propagon.materials import MATERIALS
    ref.materials = [MATERIALS["itu-concrete"] if m.absorber else m for m in ref.materials]
    p_ref = pg.RayTracer(ref, max_depth=int(task["depth"]), diffraction=False, wall_model="slab").trace(task["tx"], task["rx"], FC)
    g = np.where(paths.valid, np.abs(paths.a[..., 0, 0]) ** 2, 0.0)
    tot = dict(matched=0, only_propagon=0, only_sionna=0)
    worst, dd = 0.0, []
    for i in range(len(task["rx"])):
        v = paths.valid[i]
        ks = (np.abs(S["a"][i]) > 0) & (S["tau"][i] >= 0)
        m, e0, e1, w = _match(paths.delay[i, v], g[i, v], S["tau"][i, ks], np.abs(S["a"][i, ks]) ** 2)
        tot["matched"] += m
        tot["only_propagon"] += e0
        tot["only_sionna"] += e1
        worst = max(worst, w)
        gp, gs = g[i, v].sum(), (np.abs(S["a"][i, ks]) ** 2).sum()
        if gp > 0 and gs > 0:
            dd.append(abs(10 * np.log10(gp / gs)))
    res["absorber"] = dict(receivers=int(len(task["rx"])), paths=tot, max_path_gain_diff_db=float(worst),
                           total_gain_diff_db=dict(median=float(np.median(dd)), max=float(np.max(dd))),
                           paths_removed_by_absorbers=int(p_ref.valid.sum() - paths.valid.sum()),
                           sionna=dict(version=str(S["version"]), materials=[str(x) for x in S["materials"]]))
    print("absorber", res["absorber"])
    _save(res)


def _save(res):
    path = os.path.join(HERE, "..", "docs", "gaps-benchmark.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(res)
    with open(path, "w") as f:
        json.dump(old, f, indent=1)
    print("wrote", os.path.normpath(path))


def compare_radiomap(rt_out, samples=10**7):
    sys.path.insert(0, HERE)
    import compare_sionna_rt as C

    import propagon as pg
    from propagon import radiomap as rm
    from propagon.coverage import Site
    d = os.path.join(rt_out, C.RM_SCENE)
    task = np.load(os.path.join(d, "task.npz"))
    S = np.load(os.path.join(d, "sionna_radiomap.npz"))
    fc = float(task["fc"])
    sc = C._scene(C.SCENES[C.RM_SCENE][0])
    n = int(round(C.RM_SIZE / C.RM_CELL))
    x = (np.arange(n) - (n - 1) / 2) * C.RM_CELL
    surf = rm.ground(x, x, C.RM_Z, sc)
    cen = S["centers"].reshape(-1, 3)
    order = np.lexsort((np.round(cen[:, 0], 3), np.round(cen[:, 1], 3)))
    mine = np.lexsort((np.round(surf.points[:, 0], 3), np.round(surf.points[:, 1], 3)))
    rt = pg.RayTracer(sc, max_depth=2, ground=False, wall_model="slab", diffraction=False)
    ant = pg.AntennaArray(4, 4, polarization="V", element="3gpp")
    w = rm.steering_precoder(ant, C.rotation_matrix_deg(C.RM_YAW_DEG) @ C._steer_local(*C.RM_STEER_DEG), fc,
                             orientation=(C.RM_YAW_DEG, 0.0, 0.0))
    res = dict(samples=int(samples), sionna_samples=int(S["samples"]), cells=int(n * n), cases={})
    for case, site, prec, key, tkey in (("isotropic", Site(C.RM_TX), None, "g_iso", "t_iso"),
                                       ("precoded 4x4", Site(C.RM_TX, antenna=ant, azimuth_deg=C.RM_YAW_DEG), w,
                                        "g_pre", "t_pre")):
        kw = dict(tracer=rt, precoders=[prec] if prec is not None else None, method="sbr", samples=samples)
        rm.radio_map([site], surf, fc, **kw)                                   # compile once
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            m = rm.radio_map([site], surf, fc, **kw)
            ts.append(time.perf_counter() - t)
        a, b = m.path_gain[0][mine], np.asarray(S[key]).reshape(-1)[order]
        ok = surf.valid[mine] & (a > 0) & (b > 0)
        dd = 10 * np.log10(a[ok]) - 10 * np.log10(b[ok])
        res["cases"][case] = dict(cells_both=int(ok.sum()),
                                  only_propagon=int((surf.valid[mine] & (a > 0) & ~(b > 0)).sum()),
                                  only_sionna=int((surf.valid[mine] & ~(a > 0) & (b > 0)).sum()),
                                  diff_db=dict(median=float(np.median(np.abs(dd))),
                                               p90=float(np.percentile(np.abs(dd), 90)), mean_signed=float(dd.mean())),
                                  time_s=dict(propagon_sbr=round(float(np.median(ts)), 3),
                                              sionna=round(float(S[tkey]), 3)))
        print(case, res["cases"][case])
    old = json.load(open(os.path.join(HERE, "..", "docs", "radiomap-benchmark.json")))
    res["propagon_2_7_paths_s"] = old["cases"]["isotropic"]["time_s"]["propagon"]
    _save(dict(radiomap=res))


def compare_speed(rt_out, repeats=3):
    sys.path.insert(0, HERE)
    import compare_sionna_rt as C

    import propagon as pg
    docs = os.path.join(HERE, "..", "docs")
    rtb = json.load(open(os.path.join(docs, "raytrace-benchmark.json")))["scenes"]
    phb = json.load(open(os.path.join(docs, "interaction-benchmark.json")))["cases"]
    res = dict(numba=__import__("numba").__version__, threads=__import__("numba").get_num_threads(),
               paths={}, mixed_diffraction={})

    def timed(rt_fn, task, fc):
        ts, p = [], None
        for _ in range(repeats):
            rt = rt_fn()
            t = time.perf_counter()
            p = rt.trace(task["tx"], task["rx"], fc)
            ts.append(time.perf_counter() - t)
        return float(np.median(ts)), p

    for name, (builder, fc, *_r) in C.SCENES.items():
        task = np.load(os.path.join(rt_out, name, "task.npz"))
        sc = C._scene(builder)
        kw = dict(max_depth=int(task["depth"]), diffraction=False, ground=False, wall_model="slab", n_rays=100000)
        timed(lambda: pg.RayTracer(sc, **kw), task, fc)                         # compile once
        t, p = timed(lambda: pg.RayTracer(sc, **kw), task, fc)
        old = rtb[name]
        s100k = [s for s in old["sionna"] if s["rays"] == 100000][0]
        res["paths"][name] = dict(triangles=old["triangles"], receivers=old["receivers"], paths=int(p.valid.sum()),
                                  time_s={"propagon 2.13.1 NumPy + compiled": round(t, 3),
                                          **{k: round(v, 3) for k, v in old["time_s"].items()},
                                          "sionna (1e5 rays)": round(s100k["time_s"], 3)})
        print(name, res["paths"][name])
    _, flags, depth = C.PHYSICS["diffraction"]
    for name in C.PHYSICS_SCENES:
        builder, fc = C.SCENES[name][0], C.SCENES[name][1]
        task = np.load(os.path.join(rt_out, name, "task.npz"))
        sc = C._scene(builder)
        mk = lambda: pg.RayTracer(sc, max_depth=depth, ground=False, wall_model="slab", n_rays=100000, **flags)  # noqa: E731
        t, p = timed(mk, task, fc)
        old = phb["diffraction"][name]
        res["mixed_diffraction"][name] = dict(paths=int(p.valid.sum()),
                                              time_s={"propagon 2.13.1": round(t, 3),
                                                      "propagon 2.5": round(old["time_s"]["propagon"], 3),
                                                      "sionna": round(old["time_s"]["sionna"], 3)})
        print(name, res["mixed_diffraction"][name])
    _save(dict(speed=res))


if __name__ == "__main__":
    step, out = sys.argv[1], sys.argv[2]
    {"export": export, "sionna": sionna, "compare": compare, "compare-radiomap": compare_radiomap,
     "compare-speed": compare_speed}[step](out)
