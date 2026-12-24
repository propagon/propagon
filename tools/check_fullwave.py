"""Checks of propagon.fullwave against exact, measured and independent results.

    python tools/check_fullwave.py spheres      # exact Mie series
    python tools/check_fullwave.py almond       # Rye Canyon RCS measurements (downloaded)
    python tools/check_fullwave.py resin        # the same for solid resin almonds
    python tools/check_fullwave.py wires        # NEC-2 (pip install PyNEC)
    python tools/check_fullwave.py scene        # ray tracer + object against one full-wave solution

Each prints a table and, with ``--json FILE``, updates its entry in the file.

The almond data are the Austin RCS Benchmark Suite, problem sets IIIA and IIIB
(github.com/UTAustinCEMGroup/AustinCEMBenchmarks, Copyright 2023 The University
of Texas at Austin; J. T. Kelley et al., "Rye Canyon radar cross-section
measurements of benchmark almond targets", IEEE Antennas Propag. Mag. 62(1),
2020). They are downloaded, not copied into Propagon.
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import fullwave as fw

BASE = "https://raw.githubusercontent.com/UTAustinCEMGroup/AustinCEMBenchmarks/master/Austin-RCS-Benchmarks/"
IIIA = "Problem III-Almonds/Problem Set IIIA-PEC Almonds/IIIA-Reference Data.zip"
IIIB = "Problem III-Almonds/Problem Set IIIB-Solid Resin Almonds/IIIB-Reference Data.zip"
RESIN = {2.58e9: 2.96 - 9.63e-2j, 5.125e9: 2.91 - 8.60e-2j, 7e9: 2.90 - 8.22e-2j, 10.25e9: 2.88 - 7.85e-2j}   # IIIB table
INCH = 0.0254


def fetch(path):
    cache = Path.home() / ".cache" / "propagon" / "austin-rcs" / Path(path).name
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE + urllib.parse.quote(path), timeout=60) as r:
            cache.write_bytes(r.read())
    return zipfile.ZipFile(io.BytesIO(cache.read_bytes()))


def table(z, name):
    rows = np.loadtxt(io.StringIO(z.read(name).decode()))
    return rows[0, 0], np.abs(rows[:, 2]), rows[:, 3]


def spheres(args):
    out = []
    fc = pg.SPEED_OF_LIGHT
    ang = np.radians(np.arange(0, 181, 5.0))
    ks = np.c_[np.sin(ang), 0 * ang, np.cos(ang)]
    kt = np.c_[0 * ang, np.sin(ang), np.cos(ang)]
    for radius, h, eps in ((0.4, 0.12, None), (0.4, 0.12, 4 - 1j), (0.25, 0.05, 20 - 8j)):
        t = time.time()
        m = fw.Model(fw.sphere(radius, h, material=eps))
        s = m.solve(fc, [[0, 0, 1.0]], polarization=[[1.0, 0, 0]])
        x = s._far_cartesian(ks, s.x)
        y = s._far_cartesian(kt, s.x)
        mine = 4 * np.pi * np.array([np.sum(np.abs(q[..., 0]) ** 2, 1) for q in (x, y)])
        ref = np.array([fw.mie.sphere_rcs(radius, fc, ang, eps, p) for p in "EH"])
        d = 10 * np.log10(mine / ref)
        out.append(dict(radius_wavelengths=radius, eps=str(eps), unknowns=m.n_unknowns, seconds=round(time.time() - t, 1),
                        mean_abs_db=round(float(np.abs(d).mean()), 3), max_abs_db=round(float(np.abs(d).max()), 3)))
        print(out[-1])
    return out


def _almond_case(f, div, eps=None):
    """Monostatic RCS (dBsm) of the 9.936 in almond around the horizon."""
    lam = pg.SPEED_OF_LIGHT / f
    t = time.time()
    body = fw.almond(9.936 * INCH, lam / div / (1.0 if eps is None else abs(np.sqrt(eps))))
    body.material = eps
    m = fw.Model(body)
    phi = np.arange(0, 180.1, 1.0)
    away = np.c_[np.cos(np.radians(phi)), np.sin(np.radians(phi)), 0 * phi]
    S = m.solve(f, -away, max_unknowns=14000).monostatic()
    return dict(phi=phi, V=20 * np.log10(np.abs(S[:, 0, 0])), H=20 * np.log10(np.abs(S[:, 1, 1])),
                unknowns=m.n_unknowns, seconds=time.time() - t)


def _compare(args, z, stem, sets, freqs, eps):
    out = []
    for i, f in enumerate(freqs, 1):
        if args.f and abs(args.f * 1e9 - f) > 1e6:
            continue
        r = _almond_case(f, args.div, eps.get(f))
        row = dict(ghz=f / 1e9, unknowns=r["unknowns"], seconds=round(r["seconds"], 1))
        for pol in "VH":
            c = {}
            for M in sets + ["ref"]:
                f0, p, v = table(z, f"{M}_rcs.{stem}.s1.fx{i}.{pol}.txt")
                if M != "meas.m2" and abs(f0 - f) > 1e7:
                    raise ValueError(f"{M} fx{i} is at {f0 / 1e9} GHz")
                o = np.argsort(p)
                c[M] = np.interp(r["phi"], p[o], v[o])
            mad = lambda x, y: round(float(np.abs(x - y).mean()), 2)        # noqa: E731
            row[pol] = dict(to_measured=[mad(r[pol], c[M]) for M in sets], to_reference_solver=mad(r[pol], c["ref"]),
                            reference_solver_to_measured=[mad(c["ref"], c[M]) for M in sets])
            if len(sets) > 1:
                row[pol]["between_measurements"] = mad(c[sets[0]], c[sets[1]])
            if args.curves:
                row[pol]["curves"] = {k: np.round(v[::2], 2).tolist() for k, v in dict(c, propagon=r[pol]).items()}
        out.append(row)
        print({k: ({a: b for a, b in v.items() if a != "curves"} if isinstance(v, dict) else v)
               for k, v in row.items()}, flush=True)
    return out


def almond(args):
    """Metal almond: mean absolute difference in dB over 181 directions."""
    return _compare(args, fetch(IIIA), "III.A", ["meas.m1", "meas.m2"], (3.5e9, 5.125e9, 7e9, 10.25e9), {})


def resin(args):
    """Solid resin almond."""
    return _compare(args, fetch(IIIB), "III.B", ["meas"], tuple(RESIN), RESIN)


def wires(args):
    """Input impedance and gain of wire antennas against NEC-2."""
    from PyNEC import nec_context
    f = pg.SPEED_OF_LIGHT

    def nec(wire, ex, ground=False):
        c = nec_context()
        g = c.get_geometry()
        for t, (n, p, q, a) in enumerate(wire, 1):
            g.wire(t, n, *p, *q, a, 1, 1)
        c.geometry_complete(1 if ground else 0)
        if ground:
            c.gn_card(1, 0, 0, 0, 0, 0, 0, 0)
        c.fr_card(0, 1, f / 1e6, 0)
        c.ex_card(0, ex[0], ex[1], 0, 1.0, 0, 0, 0, 0, 0)
        c.rp_card(0, 91, 1 if ground else 2, 0, 5, 0, 0, 0, 0, 2, 90, 0, 0)
        z = complex(np.ravel(c.get_input_parameters(0).get_impedance())[0])
        return z, float(np.max(c.get_radiation_pattern(0).get_gain()))

    a, cases = 0.002, []
    for L in (0.44, 0.47, 0.5):
        cases.append((f"dipole {L} wavelengths", fw.dipole(L, a, segments=40), False,
                      nec([(41, (0, 0, -L / 2), (0, 0, L / 2), a)], (1, 21))))
    cases.append(("monopole on a ground plane", fw.monopole(0.235, a, segments=20), True,
                  nec([(21, (0, 0, 0), (0, 0, 0.235), a)], (1, 1), True)))
    el, sp = [0.482, 0.442, 0.428, 0.424, 0.428], [0.2, 0.2, 0.25, 0.25]
    x = np.r_[0, np.cumsum(sp)]
    cases.append(("five-element Yagi", fw.yagi(el, sp, 0.00425, segments=20), False,
                  nec([(21, (xi, 0, -L / 2), (xi, 0, L / 2), 0.00425) for xi, L in zip(x, el)], (2, 11))))
    n, R = 48, 1.05 / (2 * np.pi)
    t = 2 * np.pi * np.arange(n + 1) / n - np.pi / n
    cases.append(("loop of 1.05 wavelengths", fw.loop(R, a, segments=n), False,
                  nec([(1, (R * np.cos(p), R * np.sin(p), 0), (R * np.cos(q), R * np.sin(q), 0), a)
                       for p, q in zip(t[:-1], t[1:])], (1, 1))))
    out = []
    for name, (b, p), ground, (zn, gn) in cases:
        s = fw.Model(b, p, ground=ground).solve(f)
        z = s.impedance()
        out.append(dict(antenna=name, ohm=[round(z.real, 1), round(z.imag, 1)], nec2_ohm=[round(zn.real, 1), round(zn.imag, 1)],
                        gain_dbi=round(float(s.pattern_array("gain", res_deg=3).gain_dbi()[0]), 2), nec2_gain_dbi=round(gn, 2),
                        radiated_over_input_power=round(float(s.efficiency()[0]), 5)))
        print(out[-1])
    return out


def scene(args):
    """A dipole, an object and 41 receivers over a metal ground: the ray
    tracer with a FullWaveObject against one solution of everything at once."""
    from propagon.geometry import angles_of, theta_hat
    fc = 3e9
    lam = pg.SPEED_OF_LIGHT / fc
    k = 2 * np.pi / lam
    out = []
    metal, resin_ = fw.box((0.1, 0.15, 0.2), 0.014), fw.cylinder(0.04, 0.15, 0.012, material=5 - 1j)
    for name, obj, h, d, ground in (("metal box", metal, 0.0, 0.5, False), ("metal box", metal, 0.0, 1.5, False),
                                    ("metal box over ground", metal, 0.3, 0.5, True),
                                    ("dielectric cylinder", resin_, 0.0, 0.3, False)):
        y = np.linspace(-0.6, 0.6, 41)
        rx, tx = np.c_[np.full(41, d), y, np.full(41, h)], np.array([-d, 0, h])
        b, p = fw.dipole(0.47 * lam, 0.002 * lam, segments=16)
        exact = fw.Model([b.moved(tx), obj.moved((0, 0, h))], p.moved(tx), ground=ground).solve(fc).fields(rx)[0][:, 2, 0]
        alone = fw.Model(b.moved(tx), p.moved(tx), ground=ground).solve(fc).fields(rx)[0][:, 2, 0]
        s = pg.Scene(ground_material=pg.get_material("metal"))
        s.ground_plane = ground
        rt = pg.RayTracer(s, max_depth=1)
        ant = fw.Model(b, p).solve(fc).pattern_array("gain")

        def ez(paths):
            e = np.zeros(len(rx), complex)
            for i in range(len(rx)):
                v = paths.valid[i]
                ft, fp = ant.field_gcs(paths.dod[i, v], (0, 0, 0))
                th = paths.a[i, v, 0, 0] * ft[:, 0] + paths.a[i, v, 0, 1] * fp[:, 0]
                t, q = angles_of(paths.doa[i, v])
                e[i] = np.sum(th * theta_hat(t, q)[:, 2] * np.exp(-1j * k * pg.SPEED_OF_LIGHT * paths.delay[i, v]))
            return e
        free = ez(rt.trace(tx, rx, fc))
        mine = ez(fw.trace_with_objects(rt, tx, rx, fw.FullWaveObject(obj, fc, position=(0, 0, h)), fc))
        c = np.vdot(free, alone) / np.vdot(free, free)
        rms = lambda q: float(np.sqrt(np.mean(np.abs(q) ** 2)))             # noqa: E731
        err = rms(exact - c * mine) / rms(exact)
        out.append(dict(case=name, distance_wavelengths=round(d / lam, 1), without_object_percent=round(100 * rms(exact - alone) / rms(exact), 1),
                        error_percent=round(100 * err, 1)))
        print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["spheres", "almond", "resin", "wires", "scene"])
    ap.add_argument("--f", type=float, help="only this frequency (GHz)")
    ap.add_argument("--div", type=float, default=12.0, help="mesh edges per wavelength")
    ap.add_argument("--curves", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = globals()[a.what](a)
    if a.json:
        p = Path(a.json)
        d = json.loads(p.read_text()) if p.exists() else {}
        d[a.what] = res
        p.write_text(json.dumps(d, indent=1) + "\n")
