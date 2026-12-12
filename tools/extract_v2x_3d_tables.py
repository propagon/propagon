"""Extract the TR 36.873 (3D-UMa / 3D-UMi) and TR 37.885 (V2X sidelink)
fast-fading parameter tables into Propagon's JSON data files.

Sources:
  https://www.3gpp.org/ftp/Specs/archive/36_series/36.873/36873-c70.zip  (V12.7.0, .doc;
      convert with ``soffice --headless --convert-to docx``)
  https://www.3gpp.org/ftp/Specs/archive/37_series/37.885/37885-f30.zip  (V15.3.0)

Usage: python tools/extract_v2x_3d_tables.py 36873-c70.docx 37885-f30.docx propagon/data
"""
import json
import re
import sys
from pathlib import Path

import docx
from extract_38901_sc_tables import table_after

LSP = {"DS": "DS", "ASD": "ASD", "ASA": "ASA", "ZSA": "ZSA", "ZSD": "ZSD", "SF": "SF", "K": "K"}


def value(s):
    """A number, 'N/A' (None) or 'a log10(1+ fc) + b' -> [a, b] (fc in GHz)."""
    s = s.replace("–", "-").replace("−", "-").replace(" ", "")
    if s in ("N/A", ""):
        return None
    m = re.fullmatch(r"([-+]?\d*\.?\d*)log10\(1\+fc\)([-+]\d+\.?\d*)?", s)
    if m:
        a = m.group(1)
        a = 1.0 if a in ("", "+") else -1.0 if a == "-" else float(a)
        return [a, float(m.group(2) or 0.0)]
    return float(s)


def lsp_name(label):
    for k in ("DS", "ASD", "ASA", "ZSA", "ZSD"):
        if f"({k})" in label:
            return k
    if label.startswith("Shadow"):
        return "SF"
    if label.startswith("K-factor"):
        return "K"
    return None


def parse(t, states):
    """Parse a 38.901-style parameter table whose columns are ``states``."""
    out = {s: {"mu": {}, "sigma": {}, "corr": {}, "corr_dist": {}} for s in states}
    n = len(states)
    cur, sec = None, None
    for r in t[2:]:
        if len(r) == 1:
            continue
        label, sub = r[0], r[1]
        vals = r[-n:]
        if label:
            sec = label
            cur = lsp_name(label)
        if cur and not label.startswith(("Cross", "Correlation")) and sec == label or (
                cur and not label and not sec.startswith(("Cross", "Correlation", "XPR"))):
            if cur == "SF":
                for s, v in zip(states, vals):
                    out[s]["sigma"]["SF"] = value(v)
                continue
            which = "mu" if ("μ" in sub or "" in sub or (sec == label and cur != "SF")) \
                and not ("σ" in sub or "" in sub) else "sigma"
            if cur == "K" and not label:
                which = "sigma"
            for s, v in zip(states, vals):
                out[s][which][cur] = value(v)
            continue
        if sec.startswith("Cross"):
            a, b = [x.strip().replace("", "K") for x in sub.split("vs")]
            for s, v in zip(states, vals):
                out[s]["corr"][f"{a.lower()}_{b.lower()}"] = value(v)
            continue
        if sec.startswith("Correlation distance"):
            k = sub.replace("", "K").strip() or "LOS"
            for s, v in zip(states, vals):
                out[s]["corr_dist"][k] = value(v)
            continue
        key = {"Delay scaling parameter r": "r_tau", "Number of clusters": "n_clusters",
               "Number of rays per cluster": "n_rays"}.get(label)
        if label.startswith("XPR") or (not label and sec.startswith("XPR")):
            key = "xpr_mu" if label else "xpr_sigma"
        elif label.startswith("Cluster DS"):
            key = "c_ds_ns"
        elif label.startswith("Cluster ASD"):
            key = "c_asd"
        elif label.startswith("Cluster ASA"):
            key = "c_asa"
        elif label.startswith("Cluster ZSA"):
            key = "c_zsa"
        elif label.startswith("Cluster ZSD"):
            key = "c_zsd"
        elif label.startswith("Per cluster shadowing"):
            key = "zeta"
        if key:
            for s, v in zip(states, vals):
                out[s][key] = value(v)
    return out


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _nested_numbers(tc):
    """Rows of numbers from the tables nested in a cell (skipping header rows)."""
    out = []
    for tbl in tc.iter(W + "tbl"):
        rows = []
        for tr in tbl.findall(W + "tr"):
            cells = ["".join(t.text or "" for t in c.iter(W + "t")).strip() for c in tr.findall(W + "tc")]
            if cells and cells[0].isdigit():
                rows.append([None if x in ("-", "") else float(x) for x in cells[1:]])
        out.append(rows)
    return out


def vehicle_patterns(doc):
    """TR 37.885 Tables 6.1.4-10A..D (6 GHz) and 6.1.4-11A..D (30/63 GHz):
    vertical cuts G_phi1/G_phi2 = sum a_k sin(b_k (pi/2 - theta) + c_k) and the
    horizontal cut G_theta2 = a_0 + sum a_k cos(k phi) + b_k sin(k phi)."""
    from extract_38901_sc_tables import text
    body = list(doc.element.body)
    locs = {"A": "front-bumper", "B": "front-rooftop", "C": "rear-rooftop", "D": "rear-bumper"}
    out = {}
    for band, tab in (("6GHz", "10"), ("30-63GHz", "11")):
        for letter, loc in locs.items():
            cap = f"Table 6.1.4-{tab}{letter}"
            i = next(k for k, el in enumerate(body) if el.tag == W + "p" and text(el).startswith(cap))
            tbl = next(el for el in body[i + 1:] if el.tag == W + "tbl")
            entry = {}
            for tr in tbl.findall(W + "tr"):
                tcs = tr.findall(W + "tc")
                lab = text(tcs[0])
                if lab.startswith("Antenna element gain vertical"):
                    v1, v2 = _nested_numbers(tcs[-1])
                    entry["vertical_phi1"], entry["vertical_phi2"] = v1, v2
                elif lab.startswith("Antenna element gain horizontal"):
                    (h,) = _nested_numbers(tcs[-1])
                    entry["horizontal_a0"] = h[0][0]
                    entry["horizontal_ab"] = h[1:]
                elif lab.startswith("Max direct"):
                    entry["max_gain_dbi"] = float(text(tcs[-1]).split()[0])
            out.setdefault(band, {})[loc] = entry
    return out


def main(src873, src885, dst):
    dst = Path(dst)
    d = docx.Document(src873)
    t = table_after(d, "Table 7.3-6:")
    st = parse(t, ["UMi-LOS", "UMi-NLOS", "UMi-O2I", "UMa-LOS", "UMa-NLOS", "UMa-O2I"])
    zsd = {}
    for name, cap in (("UMa", "Table 7.3-7"), ("UMi", "Table 7.3-8")):
        z = table_after(d, cap)
        zsd[name] = {"mu_expr": {"LOS": z[2][2], "NLOS": z[2][3]},
                     "sigma": {"LOS": value(z[3][2]), "NLOS": value(z[3][3])},
                     "zod_offset_expr": {"LOS": z[4][2], "NLOS": z[4][3]}}
    c_phi = table_after(d, "Table 7.3-2")
    c_th = table_after(d, "Table 7.3-4")
    out = {"source": "3GPP TR 36.873 V12.7.0 (36873-c70), Tables 7.3-2, 7.3-4, 7.3-6, 7.3-7, 7.3-8",
           "states": st, "zsd": zsd,
           "c_phi": dict(zip(c_phi[1][1:12], (float(x) for x in c_phi[2][1:12]))),
           "c_theta": dict(zip(c_th[1][1:], (float(x) for x in c_th[2][1:])))}
    (dst / "tr36873_tables.json").write_text(json.dumps(out, indent=1))
    d = docx.Document(src885)
    t = table_after(d, "Table 6.2.3-1")
    st = parse(t, ["Urban-LOS", "Urban-NLOS", "Urban-NLOSv", "Highway-LOS", "Highway-NLOSv"])
    out = {"source": "3GPP TR 37.885 V15.3.0 (37885-f30), Tables 6.2.3-1, 6.1.4-10A..D, "
                     "6.1.4-11A..D", "states": st, "vehicle_patterns": vehicle_patterns(d)}
    (dst / "tr37885_tables.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
