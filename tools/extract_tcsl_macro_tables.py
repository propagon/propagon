"""Add the UMa, RMa and InF parameter sets to ``propagon/data/tcsl_params.json``.

    curl -o a.pdf https://arxiv.org/pdf/2305.01828; pdftotext -layout a.pdf
    curl -o b.pdf https://arxiv.org/pdf/1603.04404; pdftotext -layout b.pdf
    curl -o c.pdf https://arxiv.org/pdf/1703.10300; pdftotext -layout c.pdf
    python tools/extract_tcsl_macro_tables.py a.txt b.txt c.txt propagon/data/tcsl_params.json

Tables 1 (28 GHz) and 2 (140 GHz) of arXiv:2305.01828 give the time clusters and
spatial lobes; Table III of arXiv:1603.04404 the UMa path loss measured from 2 to
38 GHz; eqs. (15)-(16) of arXiv:1703.10300 the rural path loss with the height of
the base station."""
import json
import re
import sys

NUM = r"(?<![\w.])-?\d+(?:\.\d+)?"


def nums(s):
    return [float(x) for x in re.findall(NUM, s)]


def region(text, start, stop):
    a = text.index(start)
    return [s for s in text[a:text.index(stop, a)].splitlines() if s.strip()][2:]


class Reader:
    """Rows in printed order; ``take`` returns the numbers of the next line whose
    numbers start with a full set of outdoor columns."""

    def __init__(self, lines):
        self.lines, self.i = lines, 0

    def take(self, label, n):
        while not re.search(label, self.lines[self.i]):
            self.i += 1
        k = self.i
        out = nums(self.lines[k])            # the labels are printed in mathematical letters
        if len(out) < n:
            raise ValueError(f"{label}: {len(out)} numbers in {self.lines[k]!r}")
        self.i += 1
        return out


def outdoor(lines, high):
    r = Reader(lines)
    pl = r.take(r"𝑛 .*NA", 4)
    sf = r.take("𝜒𝜎𝐶𝐼", 6)
    nc = r.take("𝑁𝑐 = ", 6)
    m = r.take("𝑀𝑠 = 2", 6)
    tau = r.take(r"𝜇𝜏.*(123|80)", 6)
    rho = r.take(r"𝑋 = 0.2|𝜇 𝜌 = 30", 6)
    Gz = r.take("25.9, 1 |40, 5.34", 12)
    gu = r.take("16.9, 6 |20, 3.48", 12)
    lob = r.take("1.9, 1.8|1.4, 1.2", 12)

    def pair(label, wrapped):
        if not wrapped:
            return r.take(label, 12)
        while not re.search(label, r.lines[r.i]):
            r.i += 1
        up, mid, down = (nums(r.lines[r.i + k]) for k in (-1, 0, 1))
        # line of sight in the lines above (mean) and below (deviation), the rest in the middle
        r.i += 1
        up, down = up[:3], down[:3]
        if len(set(up)) != 1 or len(set(down)) != 1 or mid[:2] != mid[2:4]:
            raise ValueError(f"{label}: {up} {mid} {down}")
        return [up[0], down[0], *mid[:2]] * 3
    zod = pair(r"-4\.9, 4\.5|-3\.2, 1\.2", not high)
    zoa = r.take(r"10\.8, 5\.3|2, 2\.9", 12)
    aod = r.take(r"8\.5, 2\.5|4\.3, 0\.1", 12)
    aoa = pair(r"7\.5, 6|7\.3, 3\.2", not high)
    out = {}
    for c, name in ((0, "UMi"), (2, "UMa"), (4, "RMa")):
        for k, st in enumerate(("LOS", "NLOS")):
            j = c + k
            p = {"form": "outdoor", "f_ghz": 140 if high else 28, "N_max": int(nc[j]), "lobes": "poisson+1",
                 "mu_aod_lobes": lob[2 * j], "mu_aoa_lobes": lob[2 * j + 1], "mu_tau": tau[j],
                 "Gamma": Gz[2 * j], "sigma_Z": Gz[2 * j + 1], "gamma": gu[2 * j], "sigma_U": gu[2 * j + 1],
                 "mu_el_aod": zod[2 * j], "sigma_el_aod": zod[2 * j + 1], "mu_el_aoa": zoa[2 * j],
                 "sigma_el_aoa": zoa[2 * j + 1], "s_az_aod": aod[2 * j], "s_el_aod": aod[2 * j + 1],
                 "s_az_aoa": aoa[2 * j], "s_el_aoa": aoa[2 * j + 1], "mti_ns": 25, "max_pl_db": 180}
            p["mu_rho" if high else "X_max"] = rho[j]
            p["mu_s" if high and name != "RMa" else "M_max"] = m[j] if name != "RMa" and high else int(m[j])
            out[name, st] = p
    if {k: v for k, v in out["UMi", "NLOS"].items()} != out["UMa", "NLOS"]:
        raise ValueError("UMi and UMa columns are printed equal")
    return out, pl, sf


def factory(lines):
    """The last two columns of Table 2."""
    last = []
    for s in lines:
        n = nums(re.sub(r"^.{100}", "", s))
        last.append((s, n))

    def two(pat, width=1, off=0):
        k = next(i for i, (s, _) in enumerate(last) if re.search(pat, s)) + off
        v = nums(last[k][0])[-2 * width:]
        return v[:width], v[width:]
    a_tau, b_tau = two("𝛼𝜏 = 0"), two("𝛽𝜏 = +𝛽𝜏 =", off=1)
    a_rho = two("𝜇 𝜌 = 30")
    k = next(i for i, (s, _) in enumerate(last) if re.search("𝛽𝜌 = 9", s))
    b_rho = [nums(last[k + 1][0])[-1:], nums(last[k][0])[-1:]]
    rows = dict(lam=two("𝜆𝑐 = 2.4"), beta=two("𝛽𝑠 = 1 .*𝛽𝑠 = 1"), mu_s=two("𝜇𝑠 = 7"), Gz=two("40, 5.34", 2),
                gu=two("20, 3.48", 2), lob=two("1.4, 1.2", 2), zod=two("-3.2, 1.2", 2), zoa=two("2, 2.9", 2),
                aod=two("4.3, 0.1", 2), aoa=two("7.3, 3.2", 2), pl=two(r"𝑛 .*NA"), sf=two("𝜒𝜎𝐶𝐼"))
    out = {}
    for j, st in enumerate(("LOS", "NLOS")):
        g = {k: v[j] for k, v in rows.items()}
        out[st] = {"form": "indoor", "f_ghz": 140, "lambda_c": g["lam"][0], "beta_s": g["beta"][0], "mu_s": g["mu_s"][0],
                   "tau_dist": "gamma", "tau_shape": a_tau[j][0], "tau_scale": b_tau[j][0], "rho_shape": a_rho[j][0],
                   "rho_scale": b_rho[j][0], "Gamma": g["Gz"][0], "sigma_Z": g["Gz"][1], "gamma": g["gu"][0],
                   "sigma_U": g["gu"][1], "lobes": "poisson+1", "mu_aod_lobes": g["lob"][0], "mu_aoa_lobes": g["lob"][1],
                   "mu_el_aod": g["zod"][0], "sigma_el_aod": g["zod"][1], "mu_el_aoa": g["zoa"][0],
                   "sigma_el_aoa": g["zoa"][1], "s_az_aod": g["aod"][0], "s_el_aod": g["aod"][1],
                   "s_az_aoa": g["aoa"][0], "s_el_aoa": g["aoa"][1], "mti_ns": 8, "max_pl_db": 145}
    return out, rows["pl"], rows["sf"]


def main(a, b, c, dst):
    ta, tb, tc = (open(f, encoding="utf-8").read() for f in (a, b, c))
    lo = region(ta, "Table 1: Channel Parameters", "at time 𝑡 is computed using")
    hi = region(ta, "Table 2: Channel Parameters", "channel coefficients in (8)")
    low, pl28, sf28 = outdoor(lo, False)
    high, pl140, sf140 = outdoor(hi, True)
    inf, pl_f, sf_f = factory(hi)
    d = json.load(open(dst))
    src = "arXiv:2305.01828"
    for sc in ("UMa", "RMa"):
        d["tcsl"][sc] = {"_note": f"{src} Tables 1-3 (28 and 140 GHz)",
                         "28": {s: low[sc, s] for s in ("LOS", "NLOS")}, "140": {s: high[sc, s] for s in ("LOS", "NLOS")}}
    d["tcsl"]["InF"] = {"_note": f"{src} Tables 2-3 (142 GHz measurements)", "140": inf}
    t3 = "\n" + tb[tb.rindex("\n", 0, re.search(r"2-38\s+1032", tb).start()):]
    rows = [re.search(r"\sCI\s+(.*)", s).group(1) for s in t3.splitlines() if re.search(r"\sCI\s+\d", s)][:2]
    los, nlos = ([float(x) for x in re.findall(r"\d+\.\d+", s)] for s in rows)
    d["pathloss"]["UMa"] = {"f_ghz": [2, 28, 142],
                            "LOS": {"n": [los[0], pl28[2], pl140[2]], "sigma": [los[1], sf28[2], sf140[2]]},
                            "NLOS": {"n": [nlos[0], pl28[3], pl140[3]], "sigma": [nlos[1], sf28[3], sf140[3]]}}
    d["pathloss"]["InF"] = {"f_ghz": [142], "LOS": {"n": pl_f[0], "sigma": sf_f[0]}, "NLOS": {"n": pl_f[1], "sigma": sf_f[1]}}
    s15 = [float(x) for x in re.findall(r"revert|(\d+\.\d) 1 − (?:0\.\d+)", tc) if x]
    slope = [float(x) for x in re.findall(r"\d+\.\d 1 − (0\.\d+)", tc)]
    sig = [float(x) for x in re.findall(r"σN?LOS = (\d\.\d) dB", tc[tc.index("PLCIH-RMa"):])]
    d["pathloss"]["RMa"] = {"form": "CIH", "f_ghz": [73], "h_ref": 35.0,
                            "LOS": {"n": s15[-2] / 10, "slope": slope[-2], "sigma": sig[-2]},
                            "NLOS": {"n": s15[-1] / 10, "slope": slope[-1], "sigma": sig[-1]}}
    d["_sources"].update({
        "UMa-TCSL": f"H. Poddar et al., {src}, Tables 1-3 (UMa, RMa and InF sets)",
        "UMa-PL": "S. Sun et al., arXiv:1603.04404, Table III (2-38 GHz), and arXiv:2305.01828 Tables 1-2",
        "RMa-PL": "G. R. MacCartney and T. S. Rappaport, arXiv:1703.10300, eqs. (15)-(16)"})
    json.dump(d, open(dst, "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: d["pathloss"][k] for k in ("UMa", "RMa", "InF")}), json.dumps(d["tcsl"]["RMa"]),
          json.dumps(d["tcsl"]["UMa"]), json.dumps(inf), sep="\n")


if __name__ == "__main__":
    main(*sys.argv[1:5])
