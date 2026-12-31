"""propagon.underground against measurements and separate calculations. Needs scipy.

    python tools/check_underground.py road       # 2.5 km of a road tunnel in France at 900 and 2100 MHz
    python tools/check_underground.py delays     # echoes in two mines and a basement
    python tools/check_underground.py sensors    # radios 15 and 30 cm deep in four fields in Tasmania
    python tools/check_underground.py soil       # soils measured in laboratories; downloads 250 kB from Zenodo
    python tools/check_underground.py rays       # rays against modes in a round tunnel
    python tools/check_underground.py train      # a train, against finite differences
    python tools/check_underground.py coal coils --data papers.json    # a coal mine in India, coils in a tank of sand

Each prints its results and, with ``--json FILE``, updates its entry in the file. The measured values of the first three are
in docs/underground-measurements.json with their sources. The soils come from doi:10.5281/zenodo.25375861 (Jin, 2026, CC BY
4.0), a collection from Curtis (1995), Hallikainen (1985), Lundien (1971), Bobrov (2022) and their co-authors. The values for
the last two are not part of the package, because the papers that print them do not allow copies. ``papers.json``: ``{"coal":
[dBm at 1, 2, ... 20 m], "coils": [dBm at 0.2, 0.4, ... 2.2 m]}``, from table 4 of arXiv:1501.05802 and from figure 11 of
arXiv:1503.02519."""
import argparse
import csv
import io
import json
import math
import pathlib
import urllib.request

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from propagon import underground as ug

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"
C = 299792458.0
db = lambda p: float(10 * np.log10(np.mean(np.abs(p) ** 2)))  # noqa: E731


def measured():
    return json.loads((DOCS / "underground-measurements.json").read_text(encoding="utf-8"))


def road():
    """2.5 km of a road tunnel. Only one constant is free: the power and the gains, which are not published."""
    data, out = measured()["road tunnel"], {}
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
        r = dict(rms_100m_dB=round(float(np.sqrt(np.mean(diff ** 2))), 2), half_within_dB=round(float(np.median(np.abs(diff))), 2),
                 slope_dB_per_km=[round(1000 * float(np.polyfit(at[far], v[far], 1)[0]), 3) for v in (level, same)])
        if fc < 1e9:                                                   # places of the deepest fades, measured and computed
            r["fades_m"] = [[round(float(p[(p > a) & (p < b)][np.argmin(v[(p > a) & (p < b)])])) for p, v in ((at, level), (x, ours))]
                            for a, b in ((650, 850), (1100, 1300), (1600, 1800), (2050, 2300))]
        out[f"{fc / 1e6:.0f} MHz"] = r
    out["place"] = place.name
    return out


def delays():
    """RMS delay spreads (ns)."""
    data, out = measured(), {}
    m = data["mine in Slovenia"]
    rock = ug.place("sitarjevec").rock
    for fc in (3.9936e9, 6.4896e9):
        for name, rough in (("uneven as scanned", ug.Rough(0.2, 1.0)), ("smooth", None)):
            f = ug.Line([ug.rectangle(2.4, 2.4)], walls=rock, rough=rough).solve(fc, tx=(0, 1.4), near=3.0)
            t = [float(f.delay_spread(x, 0.0, 1.4, bandwidth=499.2e6, floor=20.0)) * 1e9 for x in m["m"]]
            out[f"Slovenia {fc / 1e9:.1f} GHz, {name}"] = [round(v, 2) for v in t]
        out[f"Slovenia {fc / 1e9:.1f} GHz, measured"] = m[f"{fc / 1e9} GHz"]
    span = lambda v: [round(float(min(v)) * 1e9, 2), round(float(max(v)) * 1e9, 2)]  # noqa: E731
    f = ug.Line([ug.arch(7.1, 4.67)]).solve(2.45e9, tx=(0.5, 1.5))
    out["Kiruna, smooth"] = span([f.delay_spread(x, 0.5, 1.5, bandwidth=500e6, longest=2e-7, floor=25.0) for x in (3, 5, 8, 12, 16, 20, 25)])
    out["Kiruna, measured"] = data["iron mine in Sweden"]["ns"]
    f = ug.Line([ug.rectangle(2.9, 2.8)]).solve(3.5e9, tx=(0.45, 1.3))
    out["Linkoping, without pipes and doors"] = span([f.delay_spread(x, 0.4, 1.3, bandwidth=2e9, longest=2e-7, floor=25.0) for x in (1, 2, 4, 9, 16, 25)])
    out["Linkoping, measured"] = data["basement tunnel in Sweden"]["ns"]
    return out


def soil():
    """Permittivity of soils from 0.3 to 19 GHz, measured in laboratories. Left out: values that the collection itself marks as
    unclear (sample, band or scale), repeated ones, and soils with less than 3 % of water."""
    url = "https://zenodo.org/records/25375861/files/Soil_Dielectric_Dataset.csv?download=1"
    ask = urllib.request.Request(url, headers={"User-Agent": "python"})
    with urllib.request.urlopen(ask, timeout=60) as r:
        table = list(csv.DictReader(io.StringIO(r.read().decode("utf-8-sig"))))
    doubt = {"check_scale", "check_38_4", "sample_id_conflict", "verify_extended_band", "verify_series", "single_component"}
    rows = set()
    for q in table:
        need = [q[k] for k in ("clay_pct", "frequency_GHz", "vwc_m3_m3", "epsilon_real", "epsilon_imag")]
        if all(need) and not doubt & set(q["qc_flags"].split("|")):
            clay, f, water, re, im = map(float, need)
            if water >= 0.03 and im > 0:
                new = not q["citation"].startswith(("Curtis", "Hallikainen"))      # soils that the model was made from
                rows.add((q["soil_id"], clay, round(f, 2), round(water, 3), round(re, 2), round(im, 2), new))
    out = {}
    for name, some in (("", rows), (", soils not used for the model", {r for r in rows if r[6]})):
        for lo, hi in ((0.3, 0.35), (1.0, 1.55), (5.0, 5.8), (8.0, 11.0), (18.0, 19.0)):
            d = sorted(r for r in some if lo <= r[2] <= hi)
            if not d:
                continue
            e = np.array([complex(ug.soil(r[3], (0, r[1]), density=1.0)(r[2] * 1e9)) for r in d])
            re, im = np.array([r[4] for r in d]), np.array([r[5] for r in d])
            ratio = np.log(-e.imag / im)
            out[f"{lo:g} to {hi:g} GHz{name}"] = dict(
                values=len(d), soils=len({r[0] for r in d}), real_part_rms_percent=round(100 * float(np.sqrt(np.mean((e.real / re - 1) ** 2))), 1),
                loss_factor_over_measured=round(float(np.exp(np.median(ratio))), 2),
                two_thirds_within_a_factor=round(float(np.exp((np.percentile(ratio, 84) - np.percentile(ratio, 16)) / 2)), 2))
    return out


def sensors():
    """Radios in the soil of four fields. The gain of the antennas in soil is not known: the fall with distance is compared with
    one free constant per field and depth, the levels of the fields with one for all."""
    fields, out, rest, level = measured()["sensors in four soils"]["fields"], {}, [], {}
    for name, d in fields.items():
        top, under = (ug.soil(w, (sand, clay), density=rho) for sand, clay, w, rho in d["soil"])
        ground, off = ug.Earth([(top, d["border"]), (under, None)]), {}
        for deep in ("15 cm", "30 cm"):
            at, dbm = (np.array(d[deep][k], float) for k in ("m", "dBm"))
            loss = ground.loss(433e6, (0, 0, -int(deep[:2]) / 100), np.c_[at, 0 * at, 0 * at + 1.6])
            off[deep] = dbm + loss
            rest.append(off[deep] - off[deep].mean())
            level[name, deep] = float(off[deep].mean())
        both, i, j = np.intersect1d(d["15 cm"]["m"], d["30 cm"]["m"], return_indices=True)
        more = float(np.mean(np.array(d["15 cm"]["dBm"])[i] - np.array(d["30 cm"]["dBm"])[j]))
        out[name] = dict(from_15_to_30_cm_dB=[round(more, 1), round(more - float(np.mean(off["15 cm"][i] - off["30 cm"][j])), 1)],
                         loss_of_the_soils_dB_per_m=[round(ug.loss_per_metre(m, 433e6), 1) for m in (top, under)])
    rest = np.concatenate(rest)
    v = np.array(list(level.values()))
    for name in out:
        out[name]["above_the_mean_dB"] = [round(level[name, k] - float(v.mean()), 1) for k in ("15 cm", "30 cm")]
    out["over distance"] = dict(rms_dB=round(float(np.sqrt(np.mean(rest ** 2))), 2), places=len(rest))
    out["from field to field"] = dict(rms_dB=round(float(v.std()), 2))
    return out


def coal(level):
    """2.4 GHz, 1 to 20 m beside the belt of a gate road 4.2 m wide and 3.6 m high, antennas 1 m high. One free constant."""
    x, level = np.arange(1.0, 21.0), np.array(level)
    f = ug.Line([ug.rectangle(4.2, 3.6)], walls=10 - 0.5j, rough=ug.Rough(0.1, 1.0)).solve(2.4e9, tx=(-0.6, 1.0))
    d = level + f.mean_loss(x, -0.6, 1.0, window=0.5)
    return dict(rms_dB=round(float(np.std(d)), 2), free_space_rms_dB=round(float(np.std(level + 20 * np.log10(x))), 2))


def coils(level):
    """8 MHz between two coils of 8 turns on frames of 10 cm in dry sand, 0.4 to 2.2 m. One free constant. Which way the coils
    face is not said: both cases."""
    x, level, out = np.arange(0.2, 2.3, 0.2), np.array(level), {}
    sand, r = ug.Earth([(ug.ohmic(2.6, 1e-4), None)]), 0.1 / math.sqrt(math.pi)
    for name, axis in (("face to face", (1, 0, 0)), ("side by side", (0, 0, 1))):
        loss = [sand.coil_loss(8e6, *(ug.Loop((d, 0, -0.4), r, 8, axis=axis) for d in (0.0, float(at)))) for at in x]
        out[name + ", rms_dB"] = round(float(np.std((level + loss)[1:])), 2)
    return out


def rays():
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


PARTS = dict(road=("road tunnel", road), delays=("delay spread (ns)", delays), sensors=("sensors in soil", sensors),
             soil=("soils in laboratories", soil), rays=("round tunnel, rays against modes", rays),
             train=("train, against finite differences", train), coal=("coal mine", coal), coils=("coils in sand", coils))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="*", help=", ".join(PARTS))
    p.add_argument("--data", type=pathlib.Path, help="the file with the measurements for coal and coils")
    p.add_argument("--json", type=pathlib.Path)
    a = p.parse_args()
    for part in a.part or [k for k in PARTS if k != "soil" and (a.data or k not in ("coal", "coils"))]:
        name, f = PARTS[part]
        got = f(json.loads(a.data.read_text())[part]) if part in ("coal", "coils") else f()
        print(name)
        for key, v in got.items():
            print("  ", key, v)
        if a.json:
            old = json.loads(a.json.read_text()) if a.json.exists() else {}
            a.json.write_text(json.dumps(old | {name: got}, indent=1) + "\n")
