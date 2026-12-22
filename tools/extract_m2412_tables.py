"""Extract the channel parameter tables of Report ITU-R M.2412-0 (10/2017).

    curl -O https://www.itu.int/dms_pub/itu-r/opb/rep/R-REP-M.2412-2017-PDF-E.pdf
    pdftotext -layout R-REP-M.2412-2017-PDF-E.pdf m2412.txt
    python tools/extract_m2412_tables.py m2412.txt propagon/data/m2412_tables.json

Reads Tables A1-16 (InH), A1-18 (UMa) and A1-20 (UMi): the columns of model A
below and above 6 GHz and of model B. The spreads above 6 GHz are formulas and
left out (``null``): they are those of TR 38.901 and were checked by hand. RMa
(Table A1-22) has one column set for both models. Also Tables A1-13 and A1-14,
the scaling constants of the zenith angles."""
import json
import re
import sys

NUM = re.compile(r"[‒–-]?\d+(?:\.\d+)?(?![\w(.])|N/?A\b")
# rows in printed order: key and what the line must contain; pdftotext drops the Greek letters, so a
# mean and its deviation carry the same label and the order tells them apart
SPREADS = [(f"{s}.{n}", rf"\blg{n}\s") for n in ("DS", "ASD", "ASA", "ZSA") for s in ("mu", "sigma")]
CORR = ["ASD-DS", "ASA-DS", "ASA-SF", "ASD-SF", "DS-SF", "ASD-ASA", "ASD-K", "ASA-K", "DS-K", "SF-K"]
CORR2 = ["ZSD-SF", "ZSA-SF", "ZSD-K", "ZSA-K", "ZSD-DS", "ZSA-DS", "ZSD-ASD", "ZSA-ASD", "ZSD-ASA", "ZSA-ASA", "ZSD-ZSA"]
ROWS = (SPREADS + [("sigma.SF", r"\bSF\s"), ("mu.K", r"\sK\s"), ("sigma.K", r"\sK\s")]
        + [(f"corr.{k}", rf"\b{k.split('-')[0]}\s+vs") for k in CORR + CORR2]
        + [("r_tau", r"Delay scaling"), ("xpr_mu", r"\bXPR\s"), ("xpr_sigma", r"\bXPR\s"),
           ("n_clusters", r"Number of clusters"), ("n_rays", r"Number of rays"), ("c_ds", r"Cluster DS"),
           ("c_asd", r"Cluster ASD"), ("c_asa", r"Cluster ASA"), ("c_zsa", r"Cluster ZSA"),
           ("zeta", r"Per cluster shadowing")]
        + [(f"corr_dist.{k}", rf"\b{k}\s") for k in ("DS", "ASD", "ASA", "SF", "K", "ZSA", "ZSD")])


def number(s):
    return None if s.startswith("N") else float(s.replace("‒", "-").replace("–", "-"))


def table(lines, name, n_cols):
    """{row key: [cells]} of one table that may span pages."""
    start = next(i for i, s in enumerate(lines) if s.strip() == f"TABLE {name}")
    stop = next(i for i in range(start + 1, len(lines)) if re.match(r"\s*TABLE A1-\d+\s*$", lines[i])
                and lines[i].strip() != f"TABLE {name}")
    out, i, centres = {}, start, None
    for key, pat in ROWS:
        while True:
            i += 1
            if i >= stop:
                raise ValueError(f"{name}: row {key} not found")
            heads = [m.start() + len(m.group()) / 2 for m in re.finditer(r"N?LOS|O-to-I", lines[i])]
            if len(heads) >= n_cols and not re.search(r"\d", lines[i]):
                centres = heads
                continue
            m = re.search(pat, lines[i] + " ")
            if m and centres and "=log10" not in lines[i][:m.start() + 8]:
                break
        cells = [None] * len(centres)
        seen = [False] * len(centres)
        # cells of a wrapped row lie on the line above or below its label
        near = [i]
        if key.startswith("corr.") or not NUM.search(lines[i], m.end()):
            near += [i + 1, i - 1]
        for j in near:
            s = lines[j]
            a = m.end() if j == i else 0
            if j != i and re.search(r"\bvs\b", s) and not (key == "corr.ASD-ASA" and j < i):
                continue
            for t in NUM.finditer(s, a):
                x = (t.start() + t.end()) / 2
                c = min(range(len(centres)), key=lambda q: abs(centres[q] - x))
                if abs(centres[c] - x) < 7 and not seen[c]:
                    seen[c], cells[c] = True, number(t.group())
        if key in dict(SPREADS):                       # formulas of fc above 6 GHz
            cells[n_cols // 3:] = [None] * len(cells[n_cols // 3:])
        if key == "c_ds" and name == "A1-18":          # max(0.25, 6.5622 - 3.4084 log10 fc)
            cells = [None] * len(cells)
        if key == "sigma.SF":                          # "See Table A1-..." outside O-to-I
            cells = [v if (k % (n_cols // 3)) == 2 else None for k, v in enumerate(cells)]
        out[key] = cells[:n_cols]
    return out


def column(t, c):
    d = {"mu": {}, "sigma": {}, "corr": {}, "corr_dist": {}}
    for key, cells in t.items():
        a, _, b = key.partition(".")
        if b:
            d[a][b] = cells[c]
        else:
            d[a] = cells[c]
    return d


def main(src, dst):
    text = re.sub("[\ue000-\uf8ff]", " ", open(src, encoding="utf-8").read())       # symbol font glyphs
    lines = text.replace("\f", "\n").split("\n")
    out = {"source": "Report ITU-R M.2412-0 (10/2017), Annex 1, Tables A1-13, A1-14, A1-16, A1-18 and A1-20", "states": {}}
    for name, key, states in (("A1-16", "InH", ["LOS", "NLOS"]), ("A1-18", "UMa", ["LOS", "NLOS", "O2I"]),
                              ("A1-20", "UMi", ["LOS", "NLOS", "O2I"])):
        n = len(states)
        t = table(lines, name, 3 * n)
        for b, band in enumerate(("A-low", "A-high", "B")):
            for k, s in enumerate(states):
                out["states"][f"{key}-{band}-{s}"] = column(t, b * n + k)
    for name, key in (("A1-13", "c_theta_A"), ("A1-14", "c_theta_B")):
        i = next(i for i, s in enumerate(lines) if s.strip() == f"TABLE {name}")
        n = next(s for s in lines[i:] if "# clusters" in s)
        c = next(s for s in lines[i:] if re.search(r"C\s?NLOS\s+[\d.]", s))
        out[key] = dict(zip(re.findall(r"\d+", n), map(float, re.findall(r"\d+\.\d+", c))))
    json.dump(out, open(dst, "w"), indent=1)
    print(len(out["states"]), "columns written")


if __name__ == "__main__":
    main(*sys.argv[1:3])
