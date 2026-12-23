"""Checks of people in links and of antennas on a body in propagon.bodies and propagon.onbody (7.7).

    python tools/check_people.py spheres      # antennas 1 cm to 1 m from a sphere of skin against the exact series
    python tools/check_people.py person       # a person of metal, and antennas on a chest, a trunk and a person, against the exact solver
    python tools/check_people.py published    # a person between two antennas against a published simulation (downloads 187 MB)
    python tools/check_people.py walks        # people who walk through a link at 73 GHz and from 75 to 215 GHz against published measurements
    python tools/check_people.py speed        # seconds per trace

Each prints a table and, with ``--json FILE``, updates its entry in the file. ``--web FILE`` writes the data of the website's page instead.
``--solve`` computes the exact solutions again with the method of moments (5 minutes) and stores them in tests/data/person_exact.npz.

Published data:

* a person: F. Fieramosca, S. Savazzi, V. Rampa and M. D'Amico, "Full-wave EM simulation for human body blockage", Zenodo,
  doi:10.5281/zenodo.11243471 (CC BY 4.0), 2.4868 GHz, the figure is 1.80 m tall with permittivity 60 and loss tangent 0.242;
  described in arXiv:2405.09346. Its exact shape is not published: ours is an average person of the same height.
* a walk through a link at 73 GHz: G. R. MacCartney, S. Deng, S. Sun and T. S. Rappaport, "Millimeter-wave human blockage at 73 GHz
  with a simple double knife-edge diffraction model and extension for directional antennas", VTC 2016 (arXiv:1607.00226): losses above
  30 dB in all nine walks and above 40 dB close to an antenna, shadows of 200 to 300 ms, 1 to 2 dB more than the free field just before them.
* crossings from 75 to 215 GHz: J. E. Galeote-Cazorla et al., "Experimental assessment of human blockage at sub-THz and mmWave frequency
  bands", IEEE Trans. Veh. Technol. (arXiv:2411.13191): the deepest level after averaging over 160 ms, fitted by
  12.1 d - 5.2 - 30.9 log10(f / GHz) dB with a spread of 6.2 dB, for links of d = 1 to 2.5 m; horns of 20 dBi.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import bodies, movers
from propagon.geometry import SPEED_OF_LIGHT, phi_hat, theta_hat
from propagon.raytrace import RayTracer
from propagon.scene import Scene

CACHE = Path.home() / ".cache" / "propagon" / "people"
EXACT = Path(__file__).resolve().parent.parent / "tests" / "data" / "person_exact.npz"
RECORD = "https://zenodo.org/api/records/11243471/files/{}/content"
TRUNK = ("pelvis", "waist", "chest")


def dB(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-300))


def basis(d):
    """The directions of the two polarizations of waves along ``d (n, 3)``, ``(n, 3, 2)``."""
    th, ph = np.arccos(np.clip(d[:, 2], -1, 1)), np.arctan2(d[:, 1], d[:, 0])
    return np.stack([theta_hat(th, ph), phi_hat(ph)], 2)


def field(paths, moment):
    """Electric field ``(M, 3)`` at every receiver from a small dipole along ``moment``, in the unit of
    :func:`propagon.fullwave.mie.sphere_dipole`: 1 at a distance of 1 m."""
    E, k = np.zeros((paths.n_rx, 3), complex), 2 * np.pi * paths.fc / SPEED_OF_LIGHT
    for i in range(paths.n_rx):
        on = paths.valid[i]
        sent = np.einsum("nji,j->ni", basis(paths.dod[i, on]), moment)
        E[i] = np.einsum("nij,njk,nk,n->i", basis(paths.doa[i, on]), paths.a[i, on], sent, np.exp(-1j * k * SPEED_OF_LIGHT * paths.delay[i, on]))
    return E * 4 * np.pi * paths.fc / SPEED_OF_LIGHT


def empty():
    scene = Scene()
    scene.ground_plane = False
    return scene


def compare(model, exact) -> dict:
    d = np.asarray(model) - np.asarray(exact)
    return dict(points=int(d.size), mean_db=round(float(d.mean()), 2), rms_db=round(float(np.sqrt(np.mean(d ** 2))), 2),
                median_db=round(float(np.median(np.abs(d))), 2))


# --------------------------------------------------------------------------- #
# spheres of skin
# --------------------------------------------------------------------------- #
def _sphere(fc):
    from propagon.fullwave.mie import sphere_dipole
    a, c = 0.15, np.array([0, 0, 5.0])
    scene = empty()
    scene.add_body(movers.mover(movers.Ellipsoid((2 * a,) * 3, material="skin"), position=c))
    rt, eps = RayTracer(scene), movers.skin_permittivity(fc)
    angle, out, curve = np.radians(np.arange(20, 161, 10.0)), [], []
    for h1, h2 in ((0.01, 0.01), (0.02, 0.02), (0.05, 0.05), (0.02, 0.3), (0.01, 1.0)):
        S, P = np.array([0, 0, a + h1]), (a + h2) * np.stack([np.sin(angle), 0 * angle, np.cos(angle)], 1)
        for name, p in (("up from the skin", (0, 0, 1.0)), ("along the skin", (0, 1.0, 0)), ("along the skin", (1.0, 0, 0))):
            exact = dB(np.linalg.norm(sphere_dipole(a, fc, S, P, p, eps), axis=1))
            model = dB(np.linalg.norm(field(rt.trace(S + c, P + c, fc), np.array(p)), axis=1))
            strong = (exact > exact.max() - 60) & (model > -200)
            out.append((name, h1, h2, (model - exact)[strong]))
            if name.startswith("up") and h1 == h2 == 0.01:
                curve = dict(angle=np.degrees(angle).round(0).tolist(), exact=exact.round(2).tolist(),
                             model=[round(float(v), 2) if v > -200 else None for v in model])
    return fc, out, curve


def spheres(args):
    out = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for fc, rows, curve in pool.map(_sphere, (2.45e9, 5.8e9, 28e9, 60e9)):
            row = {}
            for name in ("up from the skin", "along the skin"):
                d = np.concatenate([d for n, _, _, d in rows if n == name])
                row[name] = compare(d, 0 * d)
                print(f"{fc / 1e9:5.2f} GHz, dipole {name:17s} {row[name]}")
            out[f"{fc / 1e9:g} GHz"] = dict(row, curve=curve)
    return out


# --------------------------------------------------------------------------- #
# exact solutions with the method of moments
# --------------------------------------------------------------------------- #
FRONT = dict(front_1200=(1.2e9, 0.0, 0.03), front_2450=(2.45e9, 0.0, 0.0145), side_2450=(2.45e9, 90.0, 0.0145))     # frequency, turn, edges
WORN = dict(chest=(2.45e9, ("chest",), 0.0125), trunk=(2.45e9, TRUNK, 0.0175), person=(1.2e9, None, 0.0235))


def metal_person(position, turn=0.0, names=None):
    m = movers.pedestrian(speed=0, height=1.8, roughness=0, position=position, heading=turn)
    if names:
        m.parts = [p for p in m.parts if p.name in names]
    for p in m.parts:
        p.shape.material = None
    return m


def screen():
    """The observers behind the person: a grid on the plane x = 4 m, relative to an antenna 0.99 m above the feet."""
    y, z = np.meshgrid(np.linspace(-0.6, 0.6, 25), np.linspace(-1.0, 1.0, 21))
    return np.c_[np.full(y.size, 4.0), y.ravel(), z.ravel()]


def _solution(body, fc, waves):
    from propagon import fullwave as fw
    from propagon.fullwave.mom import Solution
    model = fw.Model(body)
    x = model.factor(fc, "cfie", method="fast", tol=1e-3).solve(np.stack([model.tested(w) for w in waves], 1))
    return Solution(model, fc, x, []), model.n_unknowns


def solve(args):
    from propagon import fullwave as fw
    from propagon.fullwave.mom import dipole_wave
    P, out = screen(), {}
    u = P / np.linalg.norm(P, axis=1)[:, None]
    for name, (fc, turn, h) in FRONT.items():
        t = time.time()
        k = 2 * np.pi * fc / SPEED_OF_LIGHT
        waves = [dipole_wave(k, np.zeros(3), p, np.array([1.0, 0, 0])) for p in np.eye(3)[[2, 1]]]
        sol, n = _solution(fw.fuse(metal_person((2.0, 0, -0.99), turn), h), fc, waves)
        E = sol.fields(P, total=False)[0]
        free = [w(P)[0] for w in waves]
        # the part along the free wave, relative to it
        out[name] = np.array([1 + np.sum(E[..., j] * np.conj(w), 1) / np.sum(np.abs(w) ** 2, 1) for j, w in enumerate(free)]).astype(np.complex64)
        print(f"{name}: {n} unknowns, {time.time() - t:.0f} s", flush=True)
    for name, (fc, names, h) in WORN.items():
        t = time.time()
        m = metal_person((0, 0, 0), names=names)
        parts = bodies.Body(m).parts()
        middle = [c for (_, _, c), p in zip(parts, m.parts) if p.name == ("chest" if name == "chest" else "waist")][0]
        from propagon.onbody import _lift
        S, up = _lift(parts, middle + [0.4, 0, 0], 0.02)
        a = np.radians(np.arange(0, 360, 10.0))
        levels = {"chest": (0, 0.1, -0.1), "trunk": (0, 0.2, 0.4), "person": (0, 0.2, 0.4, 0.75, -0.3, -0.6)}[name]
        P, N = zip(*[_lift(parts, middle + [0.45 * np.cos(b), 0.45 * np.sin(b), z], 0.02) for z in levels for b in a])
        P, N = np.array(P), np.array(N)
        across = np.cross(up, [0, 0, 1.0])
        poles = np.array([up, np.cross(across, up), across])                 # out of the skin, up along the body, around it
        k, waves = 2 * np.pi * fc / SPEED_OF_LIGHT, []
        for p in poles:
            r = np.cross(p, [0.3, 0.5, 0.81])
            waves.append(dipole_wave(k, S, p, S + r / np.linalg.norm(r)))
        sol, n = _solution(fw.fuse(m, h), fc, waves)
        E = sol.fields(P, total=False)[0] + np.stack([w(P)[0] for w in waves], -1)
        for key, v in (("S", S), ("P", P), ("N", N), ("poles", poles), ("E", E.astype(np.complex64))):
            out[f"{name}_{key}"] = v if key == "E" else v.astype(np.float32)
        print(f"{name}: {n} unknowns, {time.time() - t:.0f} s", flush=True)
    EXACT.parent.mkdir(exist_ok=True)
    np.savez_compressed(EXACT, **out)
    print(EXACT, EXACT.stat().st_size, "bytes")


def person(args):
    z, P, out = np.load(EXACT), screen(), {}
    for name, (fc, turn, _) in FRONT.items():
        m = metal_person((2.0, 0, -0.99), turn)
        for j, pol in enumerate("VH"):
            r = compare(dB(bodies.factor(m, np.zeros(3), P, fc, pol)), dB(z[name][j]))
            out[f"{name} {pol}"] = r
            print(f"metal person, {name} {pol}: {r}")
    for name, (fc, names, _) in WORN.items():
        scene, up = empty(), np.array([0, 0, 5.0])
        scene.add_body(metal_person(up, names=names))
        S, P, E = z[f"{name}_S"], z[f"{name}_P"], z[f"{name}_E"]
        use = np.isfinite(E).all((1, 2)) & (np.linalg.norm(P - S, axis=1) > 0.04)
        paths = RayTracer(scene).trace(S + up, P[use] + up, fc)
        for j, way in enumerate(("out of the skin", "up the body", "around the body")):
            exact, model = (dB(np.linalg.norm(q, axis=1)) for q in (E[use][..., j], field(paths, z[f"{name}_poles"][j].astype(float))))
            on = exact > exact.max() - 60
            r = compare(model[on], exact[on])
            out[f"antenna on the {name}, dipole {way}"] = r
            print(f"{fc / 1e9:g} GHz, antennas on the {name}, dipole {way}: {r}")
    return out


# --------------------------------------------------------------------------- #
# a published simulation
# --------------------------------------------------------------------------- #
PLACES = {"facing the antenna": ("0", 0.0, 0.0), "side on": ("0", 0.0, 90.0), "0.25 m aside": ("0.25", 0.25, 0.0), "0.5 m aside": ("0.5", 0.5, 0.0),
          "0.5 m aside, side on": ("0.5", 0.5, 90.0)}


def published(args):
    from scipy.io import loadmat
    fc = 2.4868e9
    lam, eps = SPEED_OF_LIGHT / fc, 60 * (1 - 0.242j)
    y, z = -0.5364631 + np.arange(90) * lam / 10, -1.07895388 + np.arange(180) * lam / 10
    Y, Z = np.meshgrid(y[::4], z[::6])
    P = np.c_[np.full(Y.size, 4.0), Y.ravel(), Z.ravel()]
    R = np.linalg.norm(P, axis=1)
    folder, fields = Path(args.data or CACHE), {}
    for place, (tag, _, turn) in PLACES.items():
        name = f"Full-wave_EM_simulation_-_APWC24_x2_y{tag}_dx0_dy0_dtheta{turn:.0f}.mat"
        file = folder / name
        if not file.exists():
            folder.mkdir(parents=True, exist_ok=True)
            print("downloading", name)
            urllib.request.urlretrieve(RECORD.format(name), file)
        E = loadmat(file)["E_xyz_IQ"].reshape(180, 90, 50, 6)[::6, ::4, 0]                       # x runs fastest, then y, then z
        E = (E[..., 4] + 1j * E[..., 5]).ravel()                             # the vertical part
        fields[place] = E * R / (1 - (P[:, 2] / R) ** 2)                      # relative to a small vertical dipole
    # the strength of the antenna is not given: that of the points where a person half a metre aside does not matter
    aside = np.concatenate([fields[q][(P[:, 1] < -0.4)] for q in ("0.5 m aside", "0.5 m aside, side on")])
    scale, out = np.median(np.abs(aside)), {}
    for place, (_, shift, turn) in PLACES.items():
        m = movers.pedestrian(speed=0, height=1.8, roughness=0, position=(2.0, shift, -0.99), heading=turn)
        for p in m.parts:
            p.shape.material = eps
        ours, theirs = dB(bodies.factor(m, np.zeros(3), P, fc, "V")), dB(fields[place] / scale)
        out[place] = compare(ours, theirs)
        middle = np.argmin(np.abs(z[::6] - 0.1))
        out[place]["row"] = dict(y=y[::4].round(3).tolist(), published=theirs.reshape(Y.shape)[middle].round(2).tolist(),
                                 ours=ours.reshape(Y.shape)[middle].round(2).tolist())
        print(place, {k: v for k, v in out[place].items() if k != "row"})
    return out


# --------------------------------------------------------------------------- #
# walks through a link
# --------------------------------------------------------------------------- #
def _horn(cosine, half):
    """Field pattern of a horn with a round beam, ``half`` degrees from the axis to half the power."""
    return 10 ** (-0.15 * (np.degrees(np.arccos(np.clip(cosine, -1, 1))) / half) ** 2)


def _received(rt, d, height, fc, times, half):
    """Power over time in a link of ``d`` metres along x, relative to the free link."""
    out = []
    for p in rt.trace_series((0, 0, height), np.array([[d, 0, height]]), fc, times):
        on = p.valid[0]
        w = _horn(p.dod[0, on, 0], half) * _horn(-p.doa[0, on, 0], half)
        out.append(np.sum(p.a[0, on, 0, 0] * w * np.exp(-2j * np.pi * fc * p.delay[0, on])))
    return np.abs(np.array(out)) ** 2 * (4 * np.pi * d * fc / SPEED_OF_LIGHT) ** 2


def _walk(x):
    scene = Scene()
    scene.add_person("walker", position=(x, -1.0), heading=90, speed=1.0, height=1.8)
    times = np.arange(0.7, 1.3001, 0.005)
    p = 10 * np.log10(_received(RayTracer(scene, max_depth=1), 5.0, 1.4, 73.5e9, times, 7.5))
    return dict(from_the_antenna_m=x, deepest_db=round(float(p.min()), 1), highest_db=round(float(p.max()), 1),
                below_3_db_ms=int(round(5 * np.sum(p < -3))), curve=p.round(1).tolist())


def _crossing(job):
    d, fc, sideways = job
    scene = Scene()
    m = movers.pedestrian(speed=0 if sideways else 0.45, height=1.75, heading=0.0 if sideways else 90.0)
    m.velocity = np.array([0, 0.45, 0])
    m.position = np.array([d / 2, 0, 0]) - 2.0 * m.velocity
    scene.add_body(m, "walker", roughness_m=0.003)
    span = 1.0 if sideways else 0.72
    p = _received(RayTracer(scene, max_depth=0), d, 1.0, fc, 2.0 + np.arange(-span, span, 0.02), 9.0 * (92.5e9 if fc < 110e9 else 162.5e9) / fc)
    return 10 * np.log10(np.convolve(p, np.ones(8) / 8, "valid").min())


def walks(args):
    jobs = [(d, f * 1e9, s) for d in (1.0, 1.75, 2.5) for f in (75, 105, 145, 180, 215) for s in (False, True)]
    with ProcessPoolExecutor(args.jobs) as pool:
        out = {"73 GHz": list(pool.map(_walk, np.arange(0.5, 4.6, 0.5)))}
        levels = dict(zip(jobs, pool.map(_crossing, jobs)))
    for w in out["73 GHz"]:
        print("73 GHz,", {k: v for k, v in w.items() if k != "curve"})
    rows, off = [], {}
    for d in (1.0, 1.75, 2.5):
        for f in (75, 105, 145, 180, 215):
            ahead, side = (float(levels[d, f * 1e9, s]) for s in (False, True))
            fit = 12.1 * d - 5.2 - 30.9 * np.log10(f)
            rows.append(dict(link_m=d, ghz=f, walking_ahead_db=round(ahead, 1), walking_sideways_db=round(side, 1), mean_db=round((ahead + side) / 2, 1),
                             measured_fit_db=round(fit, 1)))
            off.setdefault(d, []).append((ahead + side) / 2 - fit)
            print(rows[-1])
    out["75 to 215 GHz"] = rows
    out["75 to 215 GHz, difference"] = {f"{d:g} m": compare(np.array(v), 0 * np.array(v)) for d, v in off.items()}
    print(out["75 to 215 GHz, difference"])
    return out


# --------------------------------------------------------------------------- #
def speed(args):
    out, scene = {}, Scene()
    for x0, y0, x1, y1 in ((0, -0.2, 8, 0), (0, 6, 8, 6.2), (-0.2, 0, 0, 6), (8, 0, 8.2, 6)):
        scene.add_building([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 3, material="itu-plasterboard")
    rt = RayTracer(scene, max_depth=2)
    rx = np.stack(np.meshgrid(np.linspace(1, 7, 5), np.linspace(1, 5, 4), [1.2]), -1).reshape(-1, 3)
    spots = np.random.default_rng(1).uniform((1, 1), (7, 5), (10, 2))
    for n in (0, 1, 3, 10):
        while len(scene.bodies) < n:
            i = len(scene.bodies)
            scene.add_person(position=spots[i], heading=36.0 * i, speed=1.0)
        rt.trace((0.5, 0.5, 2.5), rx, 28e9)
        t = time.time()
        rt.trace((0.5, 0.5, 2.5), rx, 28e9)
        out[f"room with {n} people, 20 receivers"] = round(time.time() - t, 2)
    scene = Scene()
    anna = scene.add_person("anna", position=(0, 0), speed=1.4)
    rt = RayTracer(scene, max_depth=1)
    watch, belt = anna.wear("left wrist"), anna.wear("lower back")
    rt.trace(watch, belt, 2.45e9)
    t = time.time()
    rt.trace_series(watch, belt, 2.45e9, np.arange(10) * 0.05)
    out["watch to belt while walking, per moment"] = round((time.time() - t) / 10, 2)
    for k, v in out.items():
        print(f"{k}: {v} s")
    return out


def web(args):
    d = json.loads((Path(__file__).resolve().parent.parent / "docs" / "fullwave-people-benchmark.json").read_text())
    out = dict(notice="Published person: F. Fieramosca, S. Savazzi, V. Rampa and M. D'Amico, doi:10.5281/zenodo.11243471, CC BY 4.0, reduced to one row of points "
                      "and scaled to the field without a person.",
               published={k: v["row"] for k, v in d["published"].items()},
               walk=[dict(x=w["from_the_antenna_m"], p=w["curve"]) for w in d["walks"]["73 GHz"]],
               crossings=d["walks"]["75 to 215 GHz"], spheres={k: v["curve"] for k, v in d["spheres"].items()})
    args.web.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(args.web, args.web.stat().st_size, "bytes")


def main():
    parts = dict(spheres=spheres, person=person, published=published, walks=walks, speed=speed)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="*", default=[], help=", ".join(parts))
    p.add_argument("--solve", action="store_true", help="compute the exact solutions again")
    p.add_argument("--json", type=Path)
    p.add_argument("--web", type=Path, help="write the data file of the website")
    p.add_argument("--data", type=Path, help="folder with the .mat files of the published person")
    p.add_argument("--jobs", type=int, default=3, help="processes at the same time")
    args = p.parse_args()
    if args.solve:
        solve(args)
    if args.web:
        return web(args)
    for name in args.part or ([] if args.solve else list(parts)):
        print(f"--- {name}")
        result = parts[name](args)
        if args.json:
            known = json.loads(args.json.read_text()) if args.json.exists() else {}
            known.update({"version": pg.__version__, name: result})
            args.json.write_text(json.dumps(known, indent=1, allow_nan=False, default=float) + "\n")


if __name__ == "__main__":
    main()
