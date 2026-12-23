"""Checks of the large-body tools of propagon.fullwave (7.3).

    python tools/check_platforms.py aircraft    # model aircraft, measured and reference RCS (10 min per frequency)
    python tools/check_platforms.py plates      # physical optics with edge corrections against measured metal plates
    python tools/check_platforms.py roof        # antenna on a metal roof against the exact solution
    python tools/check_platforms.py pillar      # waves around round pillars against the exact series

Each prints a table and, with ``--json FILE``, updates its entry in the file.

The aircraft and plate data are the Austin RCS Benchmark Suite, problem sets
IVA and IIB (github.com/UTAustinCEMGroup/AustinCEMBenchmarks, Copyright 2023
The University of Texas at Austin). They are downloaded, not copied into
Propagon.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from check_fullwave import INCH, fetch, table

import propagon as pg
from propagon import fullwave as fw

IV = "Problem IV-PRIME Aircrafts/"
IVA = IV + "Problem Set IVA-PEC Closed-Duct PRIME Aircrafts/IVA-Reference Data.zip"
IIB = "Problem II-Plates/Problem Set IIB-Thin PEC Plates/IIB-Reference Data.zip"
MESH = IV + "INP_Meshes/Closed-Duct_PRIME_model_meshAA.zip"


def mad(x, y):
    """Mean absolute difference in dB."""
    return round(float(np.abs(x - y).mean()), 2)


def curves(z, stem, tag, pol, sets, at):
    """The published curves of one polarization at the angles ``at`` (degrees)."""
    out = {}
    for s in sets:
        try:
            _, p, v = table(z, f"{s}_rcs.{stem}.{tag}.{pol}.txt")
        except KeyError:
            continue
        o = np.argsort(p)
        out[s] = np.interp(at, p[o], v[o])
    return out


def _compare(row, mine, z, stem, tag, at, args):
    """Adds the differences from the published curves to ``row``."""
    sets = ("meas.m1", "meas.m2", "ref")
    for pol in "VH":
        c = curves(z, stem, tag, pol, sets, at)
        meas = [s for s in sets[:2] if s in c]
        row[pol] = {name: dict(to_measured=[mad(r[pol], c[s]) for s in meas], to_reference_solver=mad(r[pol], c["ref"]))
                    for name, r in mine.items()}
        row[pol]["reference_solver_to_measured"] = [mad(c["ref"], c[s]) for s in meas]
        if len(meas) > 1:
            row[pol]["between_measurements"] = mad(c[meas[0]], c[meas[1]])
        if args.curves:
            row[pol]["curves"] = {k: np.round(v, 2).tolist() for k, v in dict(c, **{n: r[pol] for n, r in mine.items()}).items()}
    print({k: ({a: b for a, b in v.items() if a != "curves"} if isinstance(v, dict) else v) for k, v in row.items()}, flush=True)
    return row


def aircraft(args):
    """Metal model aircraft of 9.19 inches: the fast solver on the suite's own mesh."""
    z, m = fetch(IVA), fetch(MESH)
    text = m.read(next(n for n in m.namelist() if n.endswith(".inp"))).decode().split("\n")
    nv, nt = (int(x) for x in text[0].split()[:2])
    v = np.array([[float(x) for x in line.split()[-3:]] for line in text[1:1 + nv]])
    f = np.array([[int(x) for x in line.split()[-3:]] for line in text[1 + nv:1 + nv + nt]]) - 1
    v = v * (-1, -1, 1) * 9.1875 * INCH / np.ptp(v[:, 0])                       # the file has the nose at -x, the data at +x
    model = fw.Model(fw.Body(v, f))
    phi = np.arange(0, 180.1, 1.0)
    away = np.c_[np.cos(np.radians(phi)), np.sin(np.radians(phi)), 0 * phi]
    out = []
    for tag, ghz in (("s1.fx1", 2.58), ("s1.f10", 5.12), ("s1.fx2", 7.0), ("s1.fx3", 10.25)):
        if args.f and abs(args.f - ghz) > 1e-6:
            continue
        t = time.time()
        factor = model.factor(ghz * 1e9, method="fast")
        S = model.solve(ghz * 1e9, -away, factor=factor).monostatic()
        mine = dict(V=20 * np.log10(np.abs(S[:, 0, 0])), H=20 * np.log10(np.abs(S[:, 1, 1])))
        row = dict(ghz=ghz, length_wavelengths=round(9.1875 * INCH / pg.wavelength(ghz * 1e9), 1), unknowns=model.n_unknowns,
                   megabytes=round(factor.A.nbytes / 1e6), steps=factor.steps, seconds=round(time.time() - t))
        out.append(_compare(row, dict(propagon=mine), z, "IV.A", tag, phi, args))
    return out


def plates(args):
    """Metal plate of 6 x 10.5 inches, 64 mil thick, turned about its long axis."""
    z = fetch(IIB)
    b = fw.box((0.064 * INCH, 10.5 * INCH, 6 * INCH), 10.0)
    phi = np.arange(0, 90.1, 0.5)
    ki = -np.c_[np.cos(np.radians(phi)), np.sin(np.radians(phi)), 0 * phi]
    out = []
    for tag, ghz in (("sx1.f9", 2.56), ("sx1.f10", 5.12), ("sx1.fx1", 7.0), ("sx1.f11", 10.24)):
        mine = {}
        for name, e in (("physical_optics", False), ("with_edges", True)):
            S = pg.radar.rcs((b.vertices, b.faces), ghz * 1e9, ki, two_sided=False, reference=(0, 0, 0), edges=e)
            mine[name] = dict(V=20 * np.log10(np.abs(S[:, 0, 0]) + 1e-5), H=20 * np.log10(np.abs(S[:, 1, 1]) + 1e-5))
        out.append(_compare(dict(ghz=ghz), mine, z, "II.B", tag, phi, args))
    return out


def roof(args):
    """Quarter-wave antenna on a metal box: pattern in three cuts against the exact solution."""
    fc = 3e9
    lam = pg.wavelength(fc)
    rod = dict(height=0.24 * lam, width=0.02 * lam, segments=8)
    alone = fw.Model(*fw.monopole(**rod), ground=True).solve(fc)
    t = np.radians(np.arange(0, 360, 3.0))
    d = np.concatenate([np.c_[np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)] for a in np.radians([0, 45, 90])])
    up = d[:, 2] > -0.01
    out = []
    for size, x0 in (((3, 2, 0.6), 0.0), ((3, 2, 0.6), 1.0), ((6, 3, 1), 1.5)):
        at = np.array([x0, 0, size[2] / 2]) * lam
        t0 = time.time()
        body, foot = fw.mount(fw.box(np.array(size) * lam, lam / 8), at, rod["width"])
        b, p = fw.monopole(base=foot.base, axis=foot.normal, across=foot.across, **rod)
        s = fw.Model([body, b], p).solve(fc, tol=1e-3)
        V = s.z_matrix()
        X = s._far_cartesian(d, s._combined(V))[..., 0] * (-1j * np.sqrt(4 * np.pi / (2 * fw.ETA0) / s.input_power(V)))
        t1 = time.time()
        inst = fw.Installed(alone, fw.box(np.array(size) * lam, 9.0), position=at, gain="gain")
        parts = inst.field(d, parts=True)[..., 0]
        gain = lambda F: 10 * np.log10(np.sum(np.abs(F) ** 2, 1) + 1e-3)     # noqa: E731
        row = dict(roof_wavelengths=size, antenna_at=x0, unknowns=int(s.model.n_unknowns), seconds_exact=round(t1 - t0, 1),
                   seconds_optics=round(time.time() - t1, 1))
        for name, F in (("antenna_alone", parts[0]), ("physical_optics", parts[:2].sum(0)), ("with_edges", parts.sum(0))):
            e = np.abs(gain(F) - gain(X))
            row[name] = dict(mean_db=round(float(e.mean()), 2), above_db=round(float(e[up].mean()), 2),
                             field_error_percent=round(100 * float(np.linalg.norm(F - X) / np.linalg.norm(X)), 1))
        if args.curves:
            row["curves"] = dict(angle=np.degrees(t).tolist(), exact=np.round(gain(X)[:len(t)], 2).tolist(),
                                 optics=np.round(gain(parts[:2].sum(0))[:len(t)], 2).tolist(),
                                 with_edges=np.round(gain(parts.sum(0))[:len(t)], 2).tolist())
        out.append(row)
        print({k: v for k, v in row.items() if k != "curves"}, flush=True)
    return out


def pillar(args):
    """A pillar between a source at 20 wavelengths and a circle of 10 radii: total
    field on the axis plane against the series of the cylinder."""
    fc = pg.SPEED_OF_LIGHT                                                   # one metre is one wavelength
    phi = np.radians(np.arange(2, 180.1, 1.0))
    out = []
    for name, eps in (("metal", None), ("permittivity 40-15j", 40 - 15j), ("concrete 5.3-0.5j", 5.3 - 0.5j)):
        mat = "itu-metal" if eps is None else pg.materials.Material(name, eps.real, 0, -eps.imag * 2 * np.pi * fc * 8.8541878128e-12, 0)
        for a in (0.5, 1.0, 3.0, 10.0):
            p = fw.Pillar((0, 0), a, 3.0, material=mat)
            src, rho = np.array([-20.0 - a, 0, 1.5]), 5.0 * a
            obs = np.c_[rho * np.cos(np.pi - phi), rho * np.sin(np.pi - phi), np.full(len(phi), 1.5)]
            waves, lit = fw.pillar_field(p, src, obs, fc)
            R = np.linalg.norm(obs - src, axis=1)
            row = dict(material=name, radius_wavelengths=a)
            for j, pol in enumerate(("soft", "hard")):
                u = lit + sum(np.where(w["ok"], w["f"][:, j] * np.sqrt(R / w["length"]) * np.exp(-2j * np.pi * (w["length"] - R)), 0)
                              for w in waves)
                x = fw.cylinder_field(a, src[:2], obs[:, :2], 1.0, pol, eps)
                seen = np.abs(x) > 1e-3                                        # 60 dB below the free field
                e = np.abs(20 * np.log10(np.abs(u[seen] / x[seen])))
                row[pol] = dict(mean_db=round(float(e.mean()), 2), max_db=round(float(e.max()), 2),
                                shadow_mean_db=round(float(e[~lit[seen]].mean()), 2),
                                deepest_db=round(float(20 * np.log10(np.abs(x).min())), 1))
            out.append(row)
            print(row, flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["aircraft", "plates", "roof", "pillar"])
    ap.add_argument("--f", type=float, help="only this frequency (GHz)")
    ap.add_argument("--curves", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = globals()[a.what](a)
    if a.json:
        p = Path(a.json)
        d = json.loads(p.read_text()) if p.exists() else {}
        d[a.what] = res
        p.write_text(json.dumps(d, indent=1) + "\n")
