"""Checks of propagon.fullwave.cell (finite elements for periodic structures).

    python tools/check_walls.py slabs      # exact: layers without inner structure
    python tools/check_walls.py bricks     # a second method: Fourier modal method
    python tools/check_walls.py metal      # exact: Babinet's principle; thin-wire grids
    python tools/check_walls.py array      # a finite array solved by the method of moments
    python tools/check_walls.py blindness  # exact: the surface wave that blinds an array
    python tools/check_walls.py scene      # the ray tracer against one solution of a whole metal fence
    python tools/check_walls.py losses     # no check: loss of the ready-made walls from 0.6 to 6 GHz
    python tools/check_walls.py steering   # no check: gain of a panel element over the steering angle

Each prints a table and, with ``--json FILE``, updates its entry in the file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import fullwave as fw


def fourier_modal(period, layers, fc, theta, phi, harmonics=30):
    """Reflection and transmission (TE, TM; same conventions as
    :class:`CellSolution`) of a stack of lamellar layers, periodic in x, by the
    Fourier modal method (Moharam and Gaylord, J. Opt. Soc. Am. 71, 1981) with
    the factorisation rules of Li (J. Opt. Soc. Am. A 13, 1996).
    ``layers``: from the top, ``(thickness, [(x0, x1, eps), ...])``."""
    k0 = 2 * np.pi * fc / pg.SPEED_OF_LIGHT
    th, ph = np.radians(max(theta, 1e-3)), np.radians(phi)
    m = np.arange(-harmonics, harmonics + 1)
    M = len(m)
    kx = np.sin(th) * np.cos(ph) + 2 * np.pi * m / period / k0
    ky = np.full(M, np.sin(th) * np.sin(ph))
    Kx, Ky, one, nul = np.diag(kx), np.diag(ky), np.eye(M), np.zeros((M, M))
    kz = np.sqrt(1 - kx ** 2 - ky ** 2 + 0j)
    kz = np.where(kz.imag > 0, -kz, kz)

    def toeplitz(seg, f):
        d = np.arange(-2 * harmonics, 2 * harmonics + 1)
        c = np.zeros(len(d), complex)
        for a, b, e in seg:
            q = 2 * np.pi * d / period
            with np.errstate(divide="ignore", invalid="ignore"):
                part = np.where(d == 0, b - a, (np.exp(1j * q * b) - np.exp(1j * q * a)) / np.where(d == 0, 1, 1j * q))
            c += f(e) * part / period
        return c[(m[:, None] - m[None]) + 2 * harmonics]
    # free-space modes: E = [Ex, Ey] unit vectors, H = V E for a wave along -z
    def free():
        Q = np.block([[1j * Kx * ky, 1j * (one - Kx @ Kx)], [1j * (Ky @ Ky - one), -1j * Kx * ky]])
        lam = np.tile(1j * kz, 2)
        return np.eye(2 * M, dtype=complex), Q / lam, lam
    W0, V0, _ = free()
    I2 = np.eye(2 * M)
    S = [0 * I2, I2.astype(complex), I2.astype(complex), 0 * I2]              # S11 S12 S21 S22, port 1 on top
    for t, seg in layers:
        E, X = toeplitz(seg, lambda e: e), np.linalg.inv(toeplitz(seg, lambda e: 1 / e))
        Ei = np.linalg.inv(E)
        P = np.block([[-1j * Kx @ Ei @ Ky, 1j * (Kx @ Ei @ Kx - one)], [1j * (one - Ky @ Ei @ Ky), 1j * Ky @ Ei @ Kx]])
        Q = np.block([[1j * Kx @ Ky, 1j * (E - Kx @ Kx)], [1j * (Ky @ Ky - X), -1j * Ky @ Kx]])
        l2, W = np.linalg.eig(P @ Q)
        lam = np.sqrt(l2)
        lam = np.where(lam.real < 0, -lam, lam)
        lam = np.where((np.abs(lam.real) < 1e-9 * np.abs(lam)) & (lam.imag < 0), -lam, lam)
        V = Q @ W / lam
        A = np.linalg.solve(W, W0) + np.linalg.solve(V, V0)
        B = np.linalg.solve(W, W0) - np.linalg.solve(V, V0)
        D = np.exp(-lam * k0 * t)
        Ai = np.linalg.inv(A)
        DB, DA = D[:, None] * (B @ Ai) * D, D[:, None] * A
        F = np.linalg.inv(A - DB @ B)
        s11 = F @ (DB @ A - B)
        s12 = F @ (D[:, None] * (A - B @ Ai @ B))
        a, b, c, d = S                                                       # star product, the slab is symmetric
        G1, G2 = np.linalg.inv(I2 - s11 @ d), np.linalg.inv(I2 - d @ s11)
        S = [a + b @ G1 @ s11 @ c, b @ G1 @ s12, s12 @ G2 @ c, s11 + s12 @ G2 @ d @ s12]
    i0 = harmonics
    kr = np.hypot(kx[i0], ky[i0])
    c, s = kx[i0] / kr, ky[i0] / kr
    te, tm = np.zeros((2, 2 * M))
    te[i0], te[M + i0], tm[i0], tm[M + i0] = -s, c, c, s
    U = np.array([te, tm])
    R, T = U @ S[0] @ U.T, U @ S[2] @ U.T
    ci = kz[i0].real
    scale = np.array([[1, -ci], [1 / ci, 1]])
    return R * scale * np.array([[1, 1], [1, -1]]), T * scale * np.array([[1, 1], [-1, 1]])


def slabs(args):
    out = []
    for name, lay in (("concrete, 20 cm", [("itu-concrete", 0.2)]), ("double glazing", [("itu-glass", 0.006), ("vacuum", 0.012), ("itu-glass", 0.006)])):
        for fc in (3.5e9, 28e9):
            c = fw.Cell((None, None), sum(t for _, t in lay))
            z = c.thickness
            for m, t in lay:
                c.box(None, None, (max(z - t, 0), z), "itu-glass" if m == "itu-glass" else 1.0 if m == "vacuum" else m)
                z -= t
            err = []
            for th in (0, 30, 60, 80):
                s = c.solve(fc, th, 25)
                r = pg.materials.slab_coefficients(lay, fc, np.cos(np.radians(th)))
                R, T = s.reflection(), s.transmission()
                err += [abs(R[0, 0] - r[0]), abs(R[1, 1] - r[1]), abs(T[0, 0] - r[2]), abs(T[1, 1] - r[3])]
            out.append(dict(wall=name, ghz=fc / 1e9, max_error=float("%.1e" % max(err))))
            print(out[-1])
    err = []                                                                  # a sheet with resistance is a shunt on the line
    for ohm in (3.0, 50.0):
        for th in (0, 50):
            s = fw.Cell((0.03, None), 0.01).sheet(None, None, 0.004, ohm).solve(3.5e9, th, 40)
            c = np.cos(np.radians(th))
            air = np.exp(-1j * 2 * np.pi * 3.5e9 / pg.SPEED_OF_LIGHT * 0.01 * c)
            ref = [1 / (1 + fw.ETA0 / (2 * ohm * c)) * air, 1 / (1 + fw.ETA0 * c / (2 * ohm)) * air]
            err.append(np.abs(np.diag(s.transmission()) - ref).max())
    out.append(dict(wall="resistive sheet", ghz=3.5, max_error=float("%.1e" % max(err))))
    print(out[-1])
    return out


def hollow(period=0.125, t=0.11, web=0.012, eps=3.9 - 0.12j):
    """A hollow brick with two rows of holes, one web apart: cell and layers."""
    c = fw.Cell((period, None), t, eps)
    h = (t - 3 * web) / 2
    x = (web, period - web)
    c.box(x, None, (web, web + h), 1.0).box(x, None, (2 * web + h, 2 * web + 2 * h), 1.0)
    solid, open_ = [(0, period, eps)], [(0, web, eps), (web, period - web, 1.0), (period - web, period, eps)]
    return c, [(web, solid), (h, open_), (web, solid), (h, open_), (web, solid)]


def bricks(args):
    out = []
    cell, lay = hollow()
    for fc in (1.8e9, 3.5e9, 5.8e9):
        for th, ph in ((0, 0), (40, 0), (55, 90), (40, 35)):
            s = cell.solve(fc, th, ph)
            R, T = fourier_modal(cell.period[0], lay, fc, th, ph, 24)
            R2, T2 = fourier_modal(cell.period[0], lay, fc, th, ph, 30)
            out.append(dict(ghz=fc / 1e9, theta=th, phi=ph, unknowns=s.n_unknowns, orders=len(s.orders()),
                            error=round(float(max(np.abs(s.reflection() - R2).max(), np.abs(s.transmission() - T2).max())), 5),
                            modal_method_change=round(float(max(np.abs(R - R2).max(), np.abs(T - T2).max())), 5),
                            transmission_db=np.round(20 * np.log10(np.abs(np.diag(s.transmission()))), 2).tolist()))
            print(out[-1], flush=True)
    return out


def metal(args):
    out = []
    P, fc = 0.05, 3e9
    lam = pg.wavelength(fc)
    for w in (0.3, 0.5, 0.7):                                                # Babinet: strips and their complement
        a = fw.Cell((P, None), 0.02).sheet((0, w * P), None, 0.01).solve(fc, 0, 0, grade=args.grade)
        b = fw.Cell((P, None), 0.02).sheet((w * P, P), None, 0.01).solve(fc, 0, 0, grade=args.grade)
        air = np.exp(-2j * np.pi / lam * 0.02)
        ta, tb = a.transmission() / air, b.transmission() / air               # TE: along y at phi = 0
        out.append(dict(check="Babinet, strip width %g periods" % w, error=round(float(max(abs(ta[0, 0] + tb[1, 1] - 1), abs(ta[1, 1] + tb[0, 0] - 1))), 5)))
        print(out[-1])
    q = np.arange(1, 4000)
    for r in (0.001, 0.0025):                                                # thin round wires along y, E along the wires
        X = P / lam * (np.log(P / (2 * np.pi * r)) + np.sum(1 / np.sqrt(q ** 2 - (P / lam) ** 2) - 1 / q))
        ref = -1 / (1 + 2j * X)
        s = fw.Cell((P, None), 0.02).bar((P / 2, 0.01), r).solve(fc, 0, 0)
        R = s.reflection()[0, 0] / np.exp(-2j * np.pi / lam * 0.02)
        out.append(dict(check="round wires, radius %g mm" % (1e3 * r), reflection_db=round(float(20 * np.log10(abs(R))), 2),
                        thin_wire_formula_db=round(float(20 * np.log10(abs(ref))), 2), error=round(float(abs(R - ref)), 4)))
        print(out[-1])
    return out


def patch_cell(fc, a, h, eps, size, feed, probe=None):
    """Probe-fed patch ``size`` (square) on a grounded slab in an ``a`` by ``a`` lattice."""
    c = fw.Cell((a, a), h, eps, backing="metal", name="patch")
    m = a / 2
    c.sheet((m - size / 2, m + size / 2), (m - size / 2, m + size / 2), h)
    return c.port((m + feed, m), (0, h), probe or 0.02 * a)


def array(args):
    """The middle element of a finite array of patches in air over a metal
    ground, by the method of moments, against the infinite array."""
    fc = 3.5e9
    lam = pg.wavelength(fc)
    a, h, size, feed, probe = 0.5 * lam, 0.05 * lam, 0.42 * lam, 0.12 * lam, 0.01 * lam
    cell = patch_cell(fc, a, h, 1.0, size, feed, probe)
    ang = np.arange(-60, 61, 15.0)
    inf = {}
    for plane, ph in (("E", 0.0), ("H", 90.0)):
        g, z = [], []
        for t in ang:
            s = cell.solve(fc, abs(t), ph + (180 if t < 0 else 0), order=args.order, grade=args.grade)
            e = s.element_field(0, 50.0)
            g.append(10 * np.log10(np.sum(np.abs(e) ** 2)))
            z.append(s.impedance())
        inf[plane] = np.array(g)
        print(plane, "infinite", np.round(g, 2), np.round(z[len(z) // 2], 1), s.n_unknowns, flush=True)
    n = args.elements
    bodies, ports = [], []
    for i in range(n):
        for j in range(n):
            b, p = fw.patch(size, size, h, feed, size / 7, probe_width=2.36 * probe, center=((i - n // 2) * a, (j - n // 2) * a, 0))
            bodies.append(b)
            ports.append(p)
    s = fw.Model(bodies, ports, ground=True).solve(fc, max_unknowns=14000)
    mid = (n * n) // 2
    drive = s.port_drive(50.0)[:, mid]
    out = dict(elements=n * n, unknowns=s.model.n_unknowns)
    for plane, ph in (("E", 0.0), ("H", 90.0)):
        F = s.far_field(np.radians(np.abs(ang)), np.radians(ph + np.where(ang < 0, 180.0, 0.0)), drive)[..., 0]
        g = 10 * np.log10(4 * np.pi * np.sum(np.abs(F) ** 2, -1) / (2 * fw.ETA0))
        out[plane] = dict(angle=ang.tolist(), infinite=np.round(inf[plane], 2).tolist(), finite=np.round(g, 2).tolist())
        print(plane, "finite  ", np.round(g, 2), flush=True)
    return out


def surface_wave(eps, height):
    """Wave number of the first surface wave (TM0) of a grounded slab ``height``
    wavelengths thick, over that of free space: the exact dispersion relation."""
    b = np.linspace(1 + 1e-9, np.sqrt(eps) - 1e-9, 400001)                   # eps sqrt(b^2 - 1) = q tan(q k h), q = sqrt(eps - b^2)
    q = np.sqrt(eps - b ** 2)
    f = eps * np.sqrt(b ** 2 - 1) - q * np.tan(q * 2 * np.pi * height)
    return float(b[np.nonzero((f[1:] * f[:-1] < 0) & (np.abs(f[1:]) < 1))[0][0]])


def blindness(args):
    """The scan angle at which an array on a grounded slab goes blind, against
    the surface wave of the slab (exact dispersion relation): there the
    reactance of a short vertical feed goes through infinity."""
    fc, out = 3e9, []
    lam = pg.wavelength(fc)
    a = 0.5 * lam
    for eps, height in ((2.55, 0.19), (2.55, 0.12), (6.0, 0.10), (12.8, 0.06)):
        b = surface_wave(eps, height)
        exact = float(np.degrees(np.arcsin(lam / a - b)))
        cell = fw.Cell((a, a), height * lam, eps, backing="metal").port((a / 2, a / 2), (0, height * lam), 0.2 * a)
        lo, hi = exact - 1, exact + 1                                    # narrow: the reactance also crosses zero
        y = lambda t: 1 / cell.solve(fc, t, 0, order=3).impedance().imag     # noqa: E731
        ylo = y(lo)
        for _ in range(9):
            m = 0.5 * (lo + hi)
            ym = y(m)
            lo, hi, ylo = (m, hi, ym) if ym * ylo > 0 else (lo, m, ylo)
        out.append(dict(eps=eps, height_wavelengths=height, surface_wave=round(b, 4), exact_angle=round(exact, 2),
                        found_angle=round(0.5 * (lo + hi), 2)))
        print(out[-1], flush=True)
    return out


def scene(args):
    """A fence of metal strips between two antennas and beside them: the ray
    tracer with the solved period, against the method of moments on the whole
    (finite) fence."""
    fc, P, w, n, high = 3e9, 0.12, 0.05, 11, 0.8
    lam = pg.wavelength(fc)
    tx = np.array([0.1, -0.6, 0.0])
    x = np.linspace(-0.3, 0.3, 41)
    rx = np.r_[np.c_[x, np.full(41, -0.45), np.zeros(41)], np.c_[x, np.full(41, 0.55), np.zeros(41)]]
    empty = pg.Scene()
    empty.ground_plane = False
    rt0 = pg.RayTracer(empty, max_depth=1)
    turn = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])                    # plates of the x-y plane stood up in the x-z plane
    strips = [fw.plate(w, high, lam / 8, center=((k - n // 2) * P, 0)).moved(rotation=turn) for k in range(n)]
    body = fw.FullWaveObject(fw.Model(strips), fc, reference=(0, 0, 0))
    exact = fw.trace_with_objects(rt0, tx, rx, body, fc)
    fence = pg.Scene()
    fence.ground_plane = False
    L, H = n * P / 2, high / 2
    cell = fw.Cell((P, None), 0.0004).sheet((0, w), None, 0.0002)
    m = fw.wall_material("fence", cell, base="itu-metal", register=False, per_wave=4, grade=2)
    x0 = -(n // 2) * P - w / 2                                               # the wall starts at the first strip
    fence.add_mesh(np.array([[x0, 0, -H], [x0 + 2 * L, 0, -H], [x0 + 2 * L, 0, H], [x0, 0, H]]), np.array([[0, 1, 2], [0, 2, 3]]), material=m)
    rt = pg.RayTracer(fence, wall_model="slab", refraction=True, max_transmissions=1, max_depth=1, diffraction=False)
    rays = rt.trace(tx, rx, fc)
    total = lambda p, keep: np.sum(np.where((p.valid & keep(p))[..., None, None], p.a * np.exp(-2j * np.pi * fc * p.delay)[..., None, None], 0), 1)   # noqa: E731
    a = total(exact, lambda p: p.valid)
    b, c = total(rays, lambda p: p.valid), total(rays, lambda p: p.kind != 8)
    free = lam / (4 * np.pi) / np.linalg.norm(rx - tx, axis=1)
    rms = lambda d, s: round(float(100 * np.sqrt(np.mean(np.abs(d[s][:, [0, 1], [0, 1]]) ** 2 / free[s, None] ** 2))), 1)      # noqa: E731
    out = []
    for name, s in (("same side", slice(0, 41)), ("behind", slice(41, 82))):
        out.append(dict(receivers=name, unknowns=body.model.n_unknowns, error_percent=rms(a - b, s), without_extra_directions_percent=rms(a - c, s)))
        print(out[-1])
    np.savez("/tmp/w/fence.npz", a=a, b=b, c=c, free=free) if args.dump else None
    return out


WALLS = {                                                                    # the ready-made walls, and the same without their inside
    "blocks": (fw.hollow_blocks, [("itu-concrete", 0.19)], 0.1),
    "studs": (fw.stud_wall, [("itu-plasterboard", 0.0125), (1.0, 0.075), ("itu-plasterboard", 0.0125)], 0.1),
    "bars": (fw.reinforced_wall, [("itu-concrete", 0.2)], 0.1),
    "coating": (fw.coated_window, [("itu-glass", 0.006), (1.0, 0.012), ("itu-glass", 0.006)], 0.1),
    "lines-10mm": (lambda: fw.coated_window(pitch=0.01), None, 0.6),
    "lines-3mm": (lambda: fw.coated_window(pitch=0.003), None, 0.6),
}


def losses(args):
    """Loss straight through the ready-made walls from 0.6 to 6 GHz, square to
    the wall: the numbers of the documentation page."""
    out = []
    for name in args.walls:
        make, plain, step = WALLS[name]
        cell, f = make(), np.round(np.arange(0.6, 6.001, step), 2)
        kw = dict(order=3, per_wave=2.5) if None in cell.period else dict(order=2, per_wave=4.0)
        s = [cell.solve(g * 1e9, **kw) for g in f]
        r = dict(wall=name, ghz=f.tolist())
        for c, pol in enumerate("VH"):
            r[pol] = [round(-20 * float(np.log10(abs(q.transmission()[c, c]))), 2) for q in s]
            r[pol + "_all"] = [round(-10 * float(np.log10(sum(o["power"][c] for o in q.orders() if o["side"] == "transmitted"))), 2) for q in s]
        if plain:
            r["simple"] = [round(-20 * float(np.log10(abs(pg.materials.slab_coefficients(plain, g * 1e9, np.array([1.0]))[2][0]))), 2) for g in f]
        out.append(r)
        print(name, {g: (v, h) for g, v, h in zip(r["ghz"], r["V"], r["H"]) if g in (0.6, 0.9, 1.8, 3.6, 6.0)}, flush=True)
    return out


def steering(args):
    """Gain of one element of an endless panel of square patches, half a
    wavelength apart, over the steering angle in the E plane: on a thin plastic
    board and on a thick ceramic one, which goes blind at one angle."""
    fc, out = 3.5e9, []
    lam = pg.wavelength(fc)
    for name, eps, h, size in (("plastic", 2.55, 0.06, 0.285), ("ceramic", 12.8, 0.06, 0.118)):
        if name not in args.boards:
            continue
        blind = np.degrees(np.arcsin(min(2.0 - surface_wave(eps, h), 1.0)))
        cell = patch_cell(fc, 0.5 * lam, h * lam, eps - 0.001j, size * lam, 0.3 * size * lam, 0.02 * lam)
        ang = sorted({*range(0, 86, 5), *range(41, 50)})
        s = [cell.solve(fc, t, 0, order=2, per_wave=6.0 if eps < 6 else 3.0) for t in ang]
        z0 = float(s[0].impedance().real)
        gain = [10 * np.log10(max(np.sum(np.abs(q.element_field(z0=z0)) ** 2), 1e-9)) for q in s]
        out.append(dict(board=name, eps=eps, height_wavelengths=h, blind_angle=round(float(blind), 2), z0=round(z0, 1),
                        angle=ang, gain_dbi=[round(float(g), 2) for g in gain]))
        print(out[-1], flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("slabs", "bricks", "metal", "array", "blindness", "scene", "losses", "steering"))
    ap.add_argument("--grade", type=int, default=2, help="levels of smaller elements at metal edges")
    ap.add_argument("--order", type=int, default=2, help="element order for array")
    ap.add_argument("--elements", type=int, default=5, help="elements per side of the finite array")
    ap.add_argument("--walls", nargs="+", choices=list(WALLS), default=list(WALLS), help="walls for losses")
    ap.add_argument("--boards", nargs="+", default=["plastic", "ceramic"], help="boards for steering")
    ap.add_argument("--dump", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--json")
    a = ap.parse_args()
    res = globals()[a.what](a)
    if a.json:
        p = Path(a.json)
        d = json.loads(p.read_text()) if p.exists() else {}
        d[a.what] = res
        p.write_text(json.dumps(d, indent=1) + "\n")
