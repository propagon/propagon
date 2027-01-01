"""Exact field of an antenna over smooth hilly ground: waves in all directions, no approximation but the constant surface impedance.

    python tools/exact_ground.py "450 MHz/apollo17_210_322"     # solve a slice of tests/data/exact_hills.npz again and compare (20 to 40 s, 2 GB)

The unknown is the field psi on the ground (magnetic for vertical, electric for horizontal polarization):
1/2 psi(s) + integral of K(s, s') psi(s') ds' = psi0(s),  K = (k/4) [Z(s') H0(kr) + j H1(kr) n'.(r - r')/r],
over the whole ground, ahead and behind, time factor exp(+jwt), Hankel functions of the second kind, Z the surface impedance
(vertical) or admittance (horizontal). Solved as a full matrix with Kress' quadrature for the logarithm of H0 (spectral accuracy);
the ground fades smoothly at both ends (windowed Green function method, Bruno, Lyon, Perez-Arancibia and Turc 2016). Fields in
two dimensions, as in TerrainWave, where the spreading to the sides is a factor of its own.

Seven points for a wavelength are right to 0.001 dB where the field is 68 dB below free space, and to 0.06 dB at 91 dB.
"""
import numpy as np
from propagon.fullwave.overland import _hankel, smooth_profile


def _step(u):
    """Smooth step from 0 (u <= 0) to 1 (u >= 1)."""
    u = np.clip(u, 0, 1)
    a, b = np.zeros_like(u), np.ones_like(u)
    i = (u > 0) & (u < 1)
    a[i], b[i] = np.exp(-1 / u[i]), np.exp(-1 / (1 - u[i]))
    a[u >= 1], b[u >= 1] = 1, 0
    return a / (a + b)


def _curve(shape, q, R):
    """Ground in flat coordinates with its first two derivatives; ``R``: radius of the level surface, heights are above it."""
    z, m, c = shape(q)
    if not R:
        return q, z, np.ones_like(q), m, np.zeros_like(q), c
    r, s, k = R + z, np.sin(q / R), np.cos(q / R)
    return (r * s, z * k - 2 * R * np.sin(q / R / 2) ** 2, m * s + r / R * k, m * k - r / R * s,
            c * s + 2 * m / R * k - r / R ** 2 * s, c * k - 2 * m / R * s - r / R ** 2 * k)


def _place(shape, q, h, R):
    z = shape(q)[0] + h
    return (q, z) if not R else ((R + z) * np.sin(q / R), z * np.cos(q / R) - 2 * R * np.sin(q / R / 2) ** 2)


def solve(shape, a, b, fade, fc, mast, imp, per_wave=7, radius=None):
    """``shape(x)`` -> height, slope, second derivative; ground from ``a`` to ``b`` (m), fading over ``fade`` at both ends; the antenna
    stands at x = 0, ``mast`` above the ground. ``imp``: surface impedances. Returns ``field(x, height)`` over free space and the number of points."""
    k = 2 * np.pi * fc / 299792458.0
    steep = np.sqrt(1 + shape(np.linspace(a, b, 20001))[1] ** 2).max()
    N = int(np.ceil((b - a) * steep * k / (2 * np.pi) * per_wave / 2)) * 2
    n, t, J, q = N // 2, np.arange(N) * 2 * np.pi / N, (b - a) / (2 * np.pi), np.arange(N)
    at = a + J * t
    x, z, x1, z1, x2, z2 = _curve(shape, at, radius)
    w = np.hypot(x1, z1)
    nx, nz, sp, bend = -z1 / w, x1 / w, w * J, (x1 * z2 - z1 * x2) / w ** 3
    W = _step((at - a) / fade) * _step((b - at) / fade)
    waves = np.cos(np.outer(q[:n + 1], np.arange(1, n)) * 2 * np.pi / N)
    R = np.zeros(N)
    R[:n + 1] = -(2 * np.pi / n) * (waves / np.arange(1, n)).sum(1) - np.pi / n ** 2 * np.cos(np.pi * q[:n + 1])
    R[n + 1:] = R[1:n][::-1]
    S, D, h = np.empty((N, N), complex), np.empty((N, N), complex), 2 * np.pi / N
    for i0 in range(0, N, 500):
        i = np.arange(i0, min(i0 + 500, N))
        dx, dz = x[i, None] - x, z[i, None] - z
        r, own = np.hypot(dx, dz), (np.arange(len(i)), i)
        r[own] = 1.0
        h0, h1 = _hankel(k * r)
        e = np.exp(-1j * k * r)
        h0, h1, side, d = h0 * e, h1 * e, (nx * dx + nz * dz) / r, np.abs(i[:, None] - q)
        lg, rr = np.log(4 * np.sin(np.where(d, d, 1) * np.pi / N) ** 2), R[d]
        s1, d1 = -0.25j * k / np.pi * h0.real * sp, 0.25 * k / np.pi * h1.real * side * sp
        s2, d2 = 0.25 * k * h0 * sp - s1 * lg, 0.25j * k * h1 * side * sp - d1 * lg
        s1[own], d1[own] = -0.25j * k / np.pi * sp[i], 0
        s2[own], d2[own] = 0.25 * k * sp[i] * (1 - 2j / np.pi * (np.log(k * sp[i] / 2) + 0.5772156649015329)), -bend[i] / (4 * np.pi) * sp[i]
        S[i], D[i] = (rr * s1 + h * s2) * W, (rr * d1 + h * d2) * W
    src = [float(v[0]) for v in _place(shape, np.zeros(1), mast, radius)]

    def wave(px, pz):
        r = np.hypot(px - src[0], pz - src[1])
        return _hankel(k * r)[0] * np.exp(-1j * k * r)
    sol = [np.linalg.solve(v * S + D + 0.5 * np.eye(N), wave(x, z)) for v in imp]

    def field(px, height):
        px, pz = _place(shape, np.atleast_1d(np.asarray(px, float)), height, radius)
        out = np.empty((len(imp), len(px)), complex)
        for i0 in range(0, len(px), 200):
            i = slice(i0, i0 + 200)
            dx, dz = px[i, None] - x, pz[i, None] - z
            r = np.hypot(dx, dz)
            h0, h1 = _hankel(k * r)
            e = np.exp(-1j * k * r)
            for p, v in enumerate(imp):
                out[p, i] = 1 - ((0.25 * k * h * sp * W * e * (v * h0 + 1j * h1 * (nx * dx + nz * dz) / r)) @ sol[p]) / wave(px[i], pz[i])
        return out
    return field, N


def ground(x, z):
    """The smooth curve of TerrainWave through a profile, straight on beyond its ends."""
    f = smooth_profile(x, z)

    def shape(q):
        q = np.asarray(q, float)
        at = np.clip(q, x[0], x[-1])
        a, m, c = f(at)
        return a + m * (q - at), m, np.where(at == q, c, 0.0)
    return shape


SOIL = 3.0 - 0.01j
IMPEDANCE = np.sqrt(SOIL - 1) / SOIL, np.sqrt(SOIL - 1)                          # vertical, horizontal


def again(name, data):
    """Solve the slice ``name`` of the file ``data`` once more: number of points and largest difference in dB."""
    x, z, r, want = (data[f"{name}/{v}"] for v in ("x", "z", "r", "loss_db"))
    fc, mast, height, radius, a, b, fade = data[f"{name}/setup"]
    field, n = solve(ground(x, z), a, b, fade, fc, mast, IMPEDANCE, radius=radius or None)
    return n, float(np.abs(-20 * np.log10(np.abs(field(r, height))) - want).max())


if __name__ == "__main__":
    import sys
    from pathlib import Path
    slices = np.load(Path(__file__).parents[1] / "tests/data/exact_hills.npz")
    for one in sys.argv[1:] or sorted({k.rsplit("/", 1)[0] for k in slices.files}):
        print("%s: %d points, largest difference to the file %.3f dB" % (one, *again(one, slices)))
