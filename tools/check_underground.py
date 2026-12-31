"""propagon.underground against measurements and separate calculations. Writes docs/underground-benchmark.json.

    python tools/check_underground.py          # about a minute, needs scipy

The measured values are in docs/underground-measurements.json with their sources."""
import json
import math
import pathlib

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from propagon import underground as ug

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"
C = 299792458.0
db = lambda p: float(10 * np.log10(np.mean(np.abs(p) ** 2)))  # noqa: E731


def road(data):
    """2.5 km of a road tunnel. Only one constant is free: the power and the gains, which are not published."""
    out = {}
    place = ug.place("massif-central")
    for fc in (900e6, 2.1e9):
        m = data[f"{fc / 1e6:.0f} MHz"]
        at, level = np.array(m["m"], float), np.array(m["dB"])
        walls = lambda f: 5 - 1j * 0.01 / (2 * np.pi * f * 8.8541878128e-12)  # noqa: E731
        x = np.arange(5.0, 2501.0)
        ours = -ug.Line([ug.circle(8.6, floor=2.5)], walls=walls).solve(fc, tx=(1.95, 2.0)).loss(x, 1.95, 2.0)
        same = np.interp(at, x, ours)
        bins = [(at >= a) & (at < a + 100) for a in range(100, 2500, 100)]
        diff = np.array([10 * np.log10(np.mean(10 ** (level[b] / 10)) / np.mean(10 ** (same[b] / 10))) for b in bins])
        diff -= np.median(diff)
        far = at > 300
        r = dict(rms_100m_dB=round(float(np.sqrt(np.mean(diff ** 2))), 1), half_within_dB=round(float(np.median(np.abs(diff))), 1),
                 slope_dB_per_km=[round(1000 * float(np.polyfit(at[far], v[far], 1)[0]), 1) for v in (level, same)])
        if fc < 1e9:                                                   # places of the deepest fades, measured and computed
            r["fades_m"] = [[round(float(p[(p > a) & (p < b)][np.argmin(v[(p > a) & (p < b)])])) for p, v in ((at, level), (x, ours))]
                            for a, b in ((650, 850), (1100, 1300), (1600, 1800), (2050, 2300))]
        out[f"{fc / 1e6:.0f} MHz"] = r
    out["place"] = place.name
    return out


def delays(data):
    """RMS delay spreads (ns)."""
    m, out = data["mine in Slovenia"], {}
    rock = ug.place("sitarjevec").rock
    for fc in (3.9936e9, 6.4896e9):
        for name, rough in (("uneven as scanned", ug.Rough(0.2, 1.0)), ("smooth", None)):
            f = ug.Line([ug.rectangle(2.4, 2.4)], walls=rock, rough=rough).solve(fc, tx=(0, 1.4), near=3.0)
            t = [float(f.delay_spread(x, 0.0, 1.4, bandwidth=499.2e6, floor=20.0)) * 1e9 for x in m["m"]]
            out[f"Slovenia {fc / 1e9:.1f} GHz, {name}"] = [round(v, 1) for v in t]
        out[f"Slovenia {fc / 1e9:.1f} GHz, measured"] = m[f"{fc / 1e9} GHz"]
    span = lambda v: [round(float(min(v)) * 1e9, 1), round(float(max(v)) * 1e9, 1)]  # noqa: E731
    f = ug.Line([ug.arch(7.1, 4.67)]).solve(2.45e9, tx=(0.5, 1.5))
    out["Kiruna, smooth"] = span([f.delay_spread(x, 0.5, 1.5, bandwidth=500e6, longest=2e-7, floor=25.0) for x in (3, 5, 8, 12, 16, 20, 25)])
    out["Kiruna, measured"] = data["iron mine in Sweden"]["ns"]
    f = ug.Line([ug.rectangle(2.9, 2.8)]).solve(3.5e9, tx=(0.45, 1.3))
    out["Linkoping, without pipes and doors"] = span([f.delay_spread(x, 0.4, 1.3, bandwidth=2e9, longest=2e-7, floor=25.0) for x in (1, 2, 4, 9, 16, 25)])
    out["Linkoping, measured"] = data["basement tunnel in Sweden"]["ns"]
    return out


def coal(data):
    """1 to 20 m in a gate road, one free constant."""
    x, level = np.arange(1.0, 21.0), np.array(data["dBm"])
    f = ug.Line([ug.rectangle(4.2, 3.6)], walls=10 - 0.5j, rough=ug.Rough(0.1, 1.0)).solve(2.4e9, tx=(-0.6, 1.0))
    d = level + f.mean_loss(x, -0.6, 1.0, window=0.5)
    return dict(rms_dB=round(float(np.std(d)), 1), free_space_rms_dB=round(float(np.std(level + 20 * np.log10(x))), 1))


def round_tunnel():
    """Rays and modes describe the same round tunnel in two ways that share nothing but the walls."""
    rng, out = np.random.default_rng(1), {}
    s = ug.circle(5.6, floor=0.9)
    y, z = rng.uniform(-2.8, 2.8, 600), rng.uniform(0, 4.7, 600)
    inside = s.contains(y, z)
    y, z = y[inside], z[inside]
    f = ug.Line([s], modes=300).solve(900e6, tx=(1.1, 1.9))
    for x in (45.0, 70.0, 100.0, 150.0):
        at = np.full(len(y), x)
        a, b = f._rays(at, y, z), f._read(f.parts[0], at, y, z)
        out[f"{x:.0f} m"] = dict(upright_dB=round(db(a[:, 1]) - db(b[:, 1]), 2), turned_dB=round(db(a[:, 0]) - db(b[:, 0]), 2))
    return out


def train(h=0.05, count=110, few=7):
    """A metal train in a tunnel without wall losses, against finite differences on a grid of ``h`` metres."""
    from propagon.underground import line as ul
    w, t, bw, bt, fc = 5.6, 4.6, 2.8, 3.6, 450e6
    k, src, out = 2 * np.pi * fc / C, (1.5, 2.0), {}
    ny, nz = round(w / h) - 1, round(t / h) - 1
    Y, Z = -w / 2 + h * np.arange(1, ny + 1), h * np.arange(1, nz + 1)
    y, z = np.meshgrid(Y, Z, indexing="ij")

    def modes(box, pol):
        """Modes on the grid: the field is zero on the walls; it may stand upright on the metal box."""
        inside = (abs(y) <= bw / 2 + 1e-9) & (z <= bt + 1e-9) & box
        face = inside & ((abs(z - bt) < 1e-9) & (abs(y) < bw / 2 - 1e-9) if pol == "v" else (abs(abs(y) - bw / 2) < 1e-9) & (z < bt - 1e-9))
        use = ~inside | face
        name = np.where(use, np.cumsum(use.ravel()).reshape(use.shape) - 1, -1)
        mass = np.where(face, 0.5, 1.0)
        rows, cols, vals, diag = [], [], [], np.zeros(use.shape)
        for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            link = np.where(face & ((b == 0) if pol == "v" else (a == 0)), 0.5, 1.0)      # half cells along the face
            into = face & ((b == -1) if pol == "v" else (np.sign(y) * a < 0))              # none into the box
            link = np.where(into, 0.0, link)
            diag += link
            i, j = np.indices(use.shape)
            ok = use & (i + a >= 0) & (i + a < ny) & (j + b >= 0) & (j + b < nz)
            i, j = i[ok], j[ok]
            good = name[i + a, j + b] >= 0
            i, j = i[good], j[good]
            # a link along the face is a half cell only if both ends are on it
            v = np.where(face[i, j] & face[i + a, j + b], 0.5, 1.0) * (link[i, j] > 0)
            rows.append(name[i, j])
            cols.append(name[i + a, j + b])
            vals.append(-v)
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))) + sp.diags(diag[use])
        s = sp.diags(1 / np.sqrt(mass[use]))
        lam, V = sl.eigsh((s @ A @ s).tocsc() / h ** 2, k=count, sigma=0)
        U = np.zeros((ny * nz, count))
        U[use.ravel()] = s @ V / h
        return lam, U, np.where(use, mass, 0.0).ravel() * h * h

    keep = ul._factors, ul._Wide.operator
    try:                                                               # walls that reflect everything
        ul._factors = lambda m, f: (1e-9 + 0j, 1e-9 + 0j)
        ul._Wide.operator = lambda self, k, piece, line, f, pol: (ul._Rail(k, self.a, None, self.size[0]), ul._Rail(k, self.b, None, self.size[1]))
        empty, busy = ug.rectangle(w, t), ug.rectangle(w, t).with_boxes(ug.Box(0.0, bw, bt))
        line = ug.Line([ug.Piece(50, empty), ug.Piece(20, busy), ug.Piece(60, empty)], walls=5.0)
        for pol in "vh":
            f = ul.Field(line, fc, 0.0, k)
            b = line._basis(line.pieces[0], fc, 0.001)
            a, u = f._op(b, line.pieces[0], pol)
            start = C / fc * np.outer(a.amplitudes(None, src[0] + w / 2), u.amplitudes(None, src[1])) / (2j * ul._beta(k, a, u))
            start[few:] = 0                                            # both calculations start with the same few modes
            start[:, few - 2:] = 0
            f._run(0, 0.0, {pol: start}, 0.001)
            beta = lambda lam: np.where(k * k > lam, np.sqrt(np.maximum(k * k - lam, 0)), -1j * np.sqrt(np.maximum(lam - k * k, 0)))  # noqa: E731
            (l0, U0, w0), (l1, U1, w1) = modes(False, "v"), modes(True, pol)
            m, n = np.arange(1, few + 1) * np.pi / w, np.arange(1, few - 1) * np.pi / t
            sy, sz = math.sqrt(2 / w) * np.sin(np.outer(Y + w / 2, m)), math.sqrt(2 / t) * np.sin(np.outer(Z, n))
            c = np.outer(np.sin((src[0] + w / 2) * m), np.sin(src[1] * n)) * 2 / math.sqrt(w * t)
            q = beta(m[:, None] ** 2 + n[None] ** 2)
            e0 = (C / fc * (sy @ (c / (2j * q) * np.exp(-50j * q)) @ sz.T)).ravel()
            c1 = U1.T @ (w1 * e0)
            beside, end = (U1 @ (c1 * np.exp(-1j * beta(l1) * d)) for d in (10, 20))
            behind = U0 @ ((U0.T @ (w0 * np.where(w1 > 0, end, 0))) * np.exp(-20j * beta(l0)))
            for name, x, e, weight in (("beside", 60.0, beside, w1), ("behind", 90.0, behind, w0)):
                g = np.nonzero(((np.indices((ny, nz)) % 6 == 4).all(0)).ravel() & (weight > 0))[0]
                ours = f.at(np.full(len(g), x), y.ravel()[g], z.ravel()[g])[:, "hv".index(pol)]
                out[f"{name}, {'upright' if pol == 'v' else 'level'} field"] = dict(
                    level_dB=round(db(ours) - db(e[g]), 2), field_error=round(float(np.linalg.norm(ours - e[g]) / np.linalg.norm(e[g])), 3))
    finally:
        ul._factors, ul._Wide.operator = keep
    return out


if __name__ == "__main__":
    data = json.loads((DOCS / "underground-measurements.json").read_text())
    out = {"road tunnel": road(data["road tunnel"]), "delay spread (ns)": delays(data), "coal mine": coal(data["coal mine in India"]),
           "round tunnel, rays against modes": round_tunnel(), "train, against finite differences": train()}
    for name, r in out.items():
        print(name)
        for key, v in r.items():
            print("  ", key, v)
    (DOCS / "underground-benchmark.json").write_text(json.dumps(out, indent=1) + "\n")
