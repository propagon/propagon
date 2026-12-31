"""propagon.underground against measurements and separate calculations. Needs scipy.

    python tools/check_underground.py road       # 2.5 km of a road tunnel in France at 900 and 2100 MHz
    python tools/check_underground.py delays     # echoes in two mines and a basement
    python tools/check_underground.py sensors    # radios 15 and 30 cm deep in four fields in Tasmania
    python tools/check_underground.py soil       # soils measured in laboratories; downloads 250 kB from Zenodo
    python tools/check_underground.py rays       # rays against modes in a round tunnel
    python tools/check_underground.py train      # a train, against finite differences
    python tools/check_underground.py scatter    # what uneven walls scatter, against the theory of coupled waves
    python tools/check_underground.py plates     # the same for high bumps, against exact solutions in two dimensions
    python tools/check_underground.py corners    # around corners in a dam and two coal mines; downloads the text of the paper
    python tools/check_underground.py coal coils --data papers.json    # a coal mine in India, coils in a tank of sand

Each prints its results and, with ``--json FILE``, updates its entry in the file. The measured values of the first three are
in docs/underground-measurements.json with their sources. The soils come from doi:10.5281/zenodo.25375861 (Jin, 2026, CC BY
4.0), a collection from Curtis (1995), Hallikainen (1985), Lundien (1971), Bobrov (2022) and their co-authors. The corners were
measured by Jacksha and Zhou (2016), doi:10.19150/trans.7324; PubMed Central offers the text for reading by programs. The values for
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
    line = ug.place("sitarjevec").line()
    for fc in (3.9936e9, 6.4896e9):
        for name, rough in (("uneven as scanned", line.rough), ("smooth", None)):
            f = ug.Line([ug.rectangle(2.4, 2.4)], walls=line.walls, rough=rough, rays=400000).solve(fc, tx=(0, 1.4), near=3.0)
            t = f.delay_spread(np.array(m["m"], float), 0.0, 1.4, bandwidth=499.2e6, longest=3e-7, floor=20.0) * 1e9
            out[f"Slovenia {fc / 1e9:.1f} GHz, {name}"] = [round(float(v), 2) for v in t]
        out[f"Slovenia {fc / 1e9:.1f} GHz, measured"] = m[f"{fc / 1e9} GHz"]
    span = lambda v: [round(float(min(v)) * 1e9, 2), round(float(max(v)) * 1e9, 2)]  # noqa: E731
    for name, rough in (("smooth", None), ("as uneven as the mine in Slovenia", line.rough)):
        f = ug.Line([ug.arch(7.1, 4.67)], rough=rough, rays=400000).solve(2.45e9, tx=(0.5, 1.5))
        out[f"Kiruna, {name}"] = span(f.delay_spread(np.array([3.0, 5, 8, 12, 16, 20, 25]), 0.5, 1.5, bandwidth=500e6, longest=2e-7, floor=25.0))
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
    f = ug.Line([ug.rectangle(4.2, 3.6)], walls=10 - 0.5j, rough=ug.Rough(0.1, 1.0), rays=100000).solve(2.4e9, tx=(-0.6, 1.0))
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


def curve():
    """Level behind the start of a curve in an arched tunnel: its guided waves, against rays that share nothing with them but the
    walls. Means over 8 m and most of the cross-section."""
    from propagon.underground.scatter import Scatter
    s, out = ug.arch(7.0, 5.0), {}
    y, z = (v.ravel() for v in np.meshgrid(np.linspace(-2.45, 2.45, 8), np.linspace(0.75, 4.25, 8)))
    y, z = y[s.contains(y, z)], z[s.contains(y, z)]
    at = np.array([20.0, 50.0, 80.0, 115.0])[:, None, None] + np.linspace(-4, 4, 33)[:, None]
    for radius in (80.0, 250.0):
        f = ug.Line([ug.Piece(30, s), ug.Piece(120, s, radius=radius)], walls=5 - 0.2j).solve(1.5e9, tx=(0.6, 1.7))
        waves = (np.abs(f.at(30 + at, y, z)) ** 2).sum(-1).mean((1, 2))
        rays = sum(Scatter(f, 100000).gain(30 + at[:, ::4], y, z, p, which=0) for p in ((0, 1, 0), (0, 0, 1))).mean((1, 2))
        out[f"radius {radius:.0f} m"] = {f"{x:.0f} m into it": round(float(10 * np.log10(v)), 2) for x, v in zip(at.mean((1, 2)), waves / rays)}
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


def corners():
    """From the main tunnel into a side tunnel, 455 to 5800 MHz: loss (dB) between the mean levels over the last 3 m before the corner
    and over 2 m around the place in the side tunnel. Nothing is fitted. The unevenness of the coal mine is not published: that of the
    scanned mine in Slovenia, and two others."""
    url = "https://pmc-oa-opendata.s3.amazonaws.com/PMC5472338.1/PMC5472338.1.txt"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=60) as r:
        text = r.read().decode("utf-8")
    tables, out = [], {}
    for t in range(1, 5):                                              # 1, 2: loss with the antenna far and near; 3, 4: the places
        part, rows = text.split(f"\nTable {t} ")[1].split("\nTable ")[0].split("\nDisclaimer")[0], {}
        for line in part.split("\n"):
            cells = [c.strip() for c in line.split("\t")]
            if cells[0] in ("Coulee Dam", "SRCM", "Coal mine"):
                name = cells[0]
            elif len([c for c in cells if c]) == 13:
                rows[name] = [None if c == "No data" else float(c) for c in cells[1:13]]
        tables.append(rows)
    coal, scan = ug.ohmic(10, 0.01), ug.place("sitarjevec").line().rough
    cases = [("Coulee Dam", 0, 70.0, 1.8, 1.5, 2.1, "concrete", None), ("Coulee Dam", 1, 10.0, 1.8, 1.5, 2.1, "concrete", None)]
    cases += [("Coal mine", 0, 90.0, 5.75, 5.25, 2.8, coal, r) for r in (None, scan, ug.Rough(0.1, 1.0), ug.Rough(0.05, 1.0))]
    cases += [("SRCM", 0, 70.0, 2.7, 2.7, 1.8, "concrete", ug.Rough(0.05, 1.0))]
    for name, near, far, wide, side, high, walls, rough in cases:
        error, along = [], []
        for i, fc in enumerate((455e6, 915e6, 2450e6, 5800e6)):
            r = ug.rectangle(wide, high)
            line = ug.Line([ug.Piece(far - side / 2, r), ug.Crossing(side), ug.Piece(60, r)], walls=walls, rough=rough, rays=100000)
            for j, pol in enumerate("vh"):
                f = line.solve(fc, tx=(0.0, 1.2), pol=pol)
                b = f.branch(0, "left")

                def level(field, a, z, w, q=pol):
                    x, y, up = np.meshgrid(np.linspace(a, z, 13), np.linspace(-0.42, 0.42, 11) * w, np.linspace(0.12, high - 0.12, 8), indexing="ij")
                    wave = 0.0 if q == "x" else np.mean(np.abs(field.gain(x, y, up, q)) ** 2)
                    return 10 * np.log10(wave + np.mean(field.scattered(x, y, up, q)) + 1e-30)
                start = level(f, far - side / 2 - 3, far - side / 2, wide)
                for k, q, into in ((3 * i + j, pol, error), (3 * i + 2, "x", along)):
                    loss, at = tables[near][name][k], tables[near + 2][name][k]
                    if loss is not None and (q != "x" or (pol == "h" and rough)):
                        u = at - wide / 2
                        into.append(start - level(b, max(u - 1, 0.2), u + 1, side, q) - loss)
        what = "smooth" if rough is None else f"walls uneven by {rough.height:g} m over {rough.length:g} m"
        for more, e in (("", error), (", antenna along the side tunnel", along)):
            if e:
                out[f"{name}, {far:g} m to the corner, {what}{more}"] = dict(
                    mean_dB=round(float(np.mean(e)), 1), rms_dB=round(float(np.sqrt(np.mean(np.square(e)))), 1), values=len(e))
    return out


def scatter():
    """What low bumps scatter in a straight rectangular tunnel: rays against the equations for the power that the waves of the
    tunnel exchange (first order, forwards only). Level over the cross-section (dB)."""
    W, H, fc, h, tx, eps, out = 2.7, 2.0, 900e6, 0.02, (0.4, 1.2), 5 - 0.3j, {}
    k = 2 * np.pi * fc / C
    m, n = (v.ravel() for v in np.meshgrid(np.arange(1, 40), np.arange(1, 40), indexing="ij"))
    ok = (m * np.pi / W) ** 2 + (n * np.pi / H) ** 2 < 0.98 * k * k
    m, n = m[ok], n[ok]
    ky, kz = m * np.pi / W, n * np.pi / H
    b = np.sqrt(k * k - ky ** 2 - kz ** 2)
    q = np.linspace(-1.6 * k, 1.6 * k, 1601)

    def walls(up, size, along, wide, length):
        """Two walls, ``size`` apart and ``wide`` across, whose bumps have an exponential correlation."""
        out = np.zeros((len(m), len(m)))
        for a in range(1, along.max() + 1):
            for c in range(a, along.max() + 1):
                overlap = 0                                            # integral of sin(a pi z / wide) sin(c pi z / wide) exp(j q z)
                for sign, d in ((0.25, a - c), (0.25, c - a), (-0.25, a + c), (-0.25, -a - c)):
                    p = d * np.pi / wide + q
                    p = np.where(np.abs(p) < 1e-9, 1e-9, p)
                    overlap = overlap + sign * (np.exp(1j * p * wide) - 1) / (1j * p)
                i, j = np.nonzero(((along[:, None] == a) & (along == c)) | ((along[:, None] == c) & (along == a)))
                S = 2 * np.pi * (h * length) ** 2 / (1 + length ** 2 * ((b[i] - b[j])[:, None] ** 2 + q ** 2)) ** 1.5
                out[i, j] = (S * np.abs(overlap) ** 2).sum(1) * (q[1] - q[0]) / (2 * np.pi)
        return out * 8 / (size * wide) ** 2 * np.outer(up ** 2 / b, up ** 2 / b)
    sy, sz, sx = ky / k, kz / k, b / k
    wall = sum(-2 * np.log(np.abs((1 - w) / (1 + w))) * s / size for s, size, w in (
        (sy, W, sy / np.sqrt(eps - 1 + sy ** 2)), (sz, H, eps * sz / np.sqrt(eps - 1 + sz ** 2)))) / sx
    start = (2 / math.sqrt(W * H) * np.sin(ky * (tx[0] + W / 2)) * np.sin(kz * tx[1])) ** 2 * np.pi / k / b
    for length in (0.25, 0.5, 2.0):
        P = walls(ky, W, n, H, length) + walls(kz, H, m, W, length)
        lam, V = np.linalg.eig(P - np.diag(P.sum(0) + wall))
        first = np.linalg.solve(V, start)
        s = ug.Line([ug.Piece(400, ug.rectangle(W, H))], walls=eps, rough=ug.Rough(h, length), rays=100000).solve(fc, tx=tx).scatter
        rows = []
        for x in (6, 12, 25, 50, 100, 150):
            i = np.searchsorted(s.edges, x) - 1
            x = (s.edges[i] + s.edges[i + 1]) / 2
            theory = (((V @ (np.exp(lam * x) * first)).real - np.exp(-(P.sum(0) + wall) * x) * start) / sx).sum() * np.pi / k ** 2 / (W * H)
            rows.append([round(10 * math.log10(v), 1) for v in (float(theory), float(s.power[1, :, i].sum()))])
        out[f"bumps of 2 cm over {length:g} m, at 6, 12, 25, 50, 100, 150 m"] = dict(theory_dB=[r[0] for r in rows], rays_dB=[r[1] for r in rows])
    return out


def _staircase(k, H, h, length, ends, runs, damp, seed=1):
    """Waves between two uneven plates on which the field is zero, solved exactly for a staircase: at every step the waves on both
    sides are joined, with all that go back and forth. Returns their steepness and the power ``(ends, waves out, waves in)`` that
    goes ahead, the mean over ``runs`` drawn walls. ``damp``: exponent of the power lost per bounce over the sine."""
    N, rng = int(k * H / np.pi), np.random.default_rng(seed)
    m, dx = np.arange(1, int(1.35 * k * H / np.pi) + 7), np.pi / k / 8
    rho, eye, odd = math.exp(-2 * dx / length), np.eye(len(m)), np.where((m[:, None] + m) % 2, -1, 1)
    low, high = h * rng.normal(size=(2, runs))

    def along(L):
        q = k * k - (np.pi * m / L[:, None]) ** 2
        return np.where(q > 0, 1, -1j) * np.sqrt(np.abs(q))
    L = np.maximum(H + high - low, 0.2 * H)
    b = first = along(L)
    T, back = np.repeat(np.eye(len(m), N, dtype=complex)[None], runs, 0), np.zeros((runs, len(m), len(m)), complex)
    out, x, upper = [], 0.0, False
    while len(out) < len(ends):
        s = np.minimum(np.pi * m / k / L[:, None], 0.999)
        go = np.exp(-1j * b * dx - damp * dx / 2 * s * s / np.sqrt(1 - s * s) / L[:, None])
        T, back, x, upper = go[:, :, None] * T, go[:, :, None] * back * go[:, None], x + dx, not upper
        if x >= ends[len(out)]:
            there = first.real[:, None, :N] > 0
            out.append((b.real[:, :, None] * np.abs(T) ** 2 * there / np.where(there, first.real[:, None, :N], 1)).mean(0)[:N])
        if upper:
            high = rho * high + math.sqrt(1 - rho * rho) * h * rng.normal(size=runs)
        else:
            low = rho * low + math.sqrt(1 - rho * rho) * h * rng.normal(size=runs)
        new = np.maximum(H + high - low, 0.2 * H)
        wider = new >= L
        small, large = np.minimum(L, new), np.maximum(L, new)
        p, q, w = np.pi * m[:, None] / large[:, None, None], np.pi * m / small[:, None, None], small[:, None, None]
        O = (np.sinc((p - q) * w / np.pi) - np.sinc((p + q) * w / np.pi)) * np.sqrt(w / large[:, None, None]) * (odd if upper else 1)
        c = along(new)
        bs, bl = np.where(wider[:, None], b, c), np.where(wider[:, None], c, b)
        turn = 2 * np.linalg.inv(np.swapaxes(O, 1, 2) @ (bl[:, :, None] * O) + bs[:, :, None] * eye)
        rs, to = turn * bs[:, None] - eye, turn @ (np.swapaxes(O, 1, 2) * bl[:, None])
        ts, rl, w = O @ (rs + eye), O @ to - eye, wider[:, None, None]
        r1, t1, t2, r2 = np.where(w, rs, rl), np.where(w, ts, to), np.where(w, to, ts), np.where(w, rl, rs)
        X = t1 @ np.linalg.solve(eye - back @ r1, np.concatenate([T, back @ t2], 2))
        T, back, b, L = X[:, :, :N], r2 + X[:, :, N:], c, new
    return np.arange(1, N + 1) * np.pi / k / H, np.array(out)


def plates():
    """High bumps: the power that goes ahead between two uneven plates 2.4 m apart, all waves together, after one wave came in (dB). An
    exact solution against rays with the law of scattering of propagon.underground, written for two dimensions."""
    from propagon.underground.scatter import _shares
    H, damp, out = 2.4, 4.0, {}
    for fc, h, length, runs, ends in ((900e6, 0.05, 0.5, 8, (5, 10, 20, 40)), (900e6, 0.25, 2.0, 40, (5, 10, 20, 40)), (2.4e9, 0.25, 2.0, 12, (5, 10, 20))):
        k = 2 * np.pi * fc / C
        kh, wide = k * h, 1 / (k * length)
        a, exact = _staircase(k, H, h, length, ends, runs, damp)
        N, K = len(a), np.sqrt(1 - a * a)
        size = np.r_[a / K, a / K] * a[0]                              # wavenumbers along the plates that belong to each wave, ahead and back
        b, change = np.r_[a, a][:, None], np.r_[K, -K][:, None] - K
        line = lambda n: n * wide / np.pi / ((n * wide) ** 2 + change ** 2)      # noqa: E731
        lost = (4 * a * b * kh ** 2 * line(1) * size[:, None]).sum(0)
        g, term = (kh * (a + b)) ** 2, 0.0
        one, many = _shares(a, b, change)
        S, w = one * g * np.exp(-g) * line(1), g * np.exp(-g)
        for n in range(2, int(g.max() + 10 * math.sqrt(g.max())) + 20):
            w = w * g / n
            term = term + w * line(n)
        S, A = (S + many * term) * size[:, None], np.ones(N)
        for _ in range(500):
            A = np.sqrt(A * -np.expm1(-lost) / (S * np.r_[A, A][:, None]).sum(0))
        chance = np.cumsum(S * np.r_[A, A][:, None] * A, 0)
        for start in (0, 3, 7):
            rows = []
            for i, end in enumerate(ends):                             # rays between plates that end there
                rng, n = np.random.default_rng(1), 20000
                m, z, x, way, w, got = np.full(n, start), rng.random(n) * H, np.zeros(n), np.where(rng.random(n) < 0.5, 1, -1), np.ones(n), 0.0
                ahead = np.ones(n)
                while len(m):
                    t = np.where(way > 0, H - z, z) * K[m] / a[m]
                    x, z = x + ahead * t, np.where(way > 0, H, 0.0)
                    got += w[x >= end].sum()
                    r, old = rng.random(len(m)), a[m]
                    j = np.nonzero(r < chance[-1, m])[0]
                    to = np.minimum((chance[:, m[j]] < r[j]).sum(0), 2 * N - 1)
                    here = (x > 0) & (x < end)
                    ahead[j], m[j] = np.where(to < N, ahead[j], -ahead[j]), to % N
                    w = w * np.exp(-damp * (old + a[m]) / 2)
                    weak = w < 1e-3
                    here &= ~weak | (rng.random(len(m)) < 0.1)
                    m, z, x, way, w, ahead = m[here], z[here], x[here], -way[here], np.where(weak, 10 * w, w)[here], ahead[here]
                rows.append([round(10 * math.log10(v), 1) for v in (float(exact[i][:, start].sum()), got / n)])
            out[f"{fc / 1e9:g} GHz, bumps of {100 * h:g} cm over {length:g} m, wave {start + 1}, after {', '.join(map(str, ends))} m"] = dict(
                exact_dB=[r[0] for r in rows], rays_dB=[r[1] for r in rows])
    e = np.concatenate([np.subtract(v["rays_dB"], v["exact_dB"]) for v in out.values()])
    out["all"] = dict(mean_dB=round(float(e.mean()), 1), rms_dB=round(float(np.sqrt((e ** 2).mean())), 1), worst_dB=round(float(np.abs(e).max()), 1))
    return out


PARTS = dict(road=("road tunnel", road), delays=("delay spread (ns)", delays), sensors=("sensors in soil", sensors),
             soil=("soils in laboratories", soil), rays=("round tunnel, rays against modes", rays),
             curve=("curves of an arched tunnel, waves over rays (dB)", curve),
             train=("train, against finite differences", train), scatter=("scattered waves against coupled waves", scatter),
             plates=("scattered waves between two plates, against exact solutions", plates),
             corners=("corners in a dam and two coal mines", corners), coal=("coal mine", coal), coils=("coils in sand", coils))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="*", help=", ".join(PARTS))
    p.add_argument("--data", type=pathlib.Path, help="the file with the measurements for coal and coils")
    p.add_argument("--json", type=pathlib.Path)
    a = p.parse_args()
    for part in a.part or [k for k in PARTS if k not in ("soil", "corners") and (a.data or k not in ("coal", "coils"))]:
        name, f = PARTS[part]
        got = f(json.loads(a.data.read_text())[part]) if part in ("coal", "coils") else f()
        print(name)
        for key, v in got.items():
            print("  ", key, v)
        if a.json:
            old = json.loads(a.json.read_text()) if a.json.exists() else {}
            a.json.write_text(json.dumps(old | {name: got}, indent=1) + "\n")
