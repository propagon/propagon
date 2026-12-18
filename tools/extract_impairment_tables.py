"""Extract the hardware-impairment models and RF requirements of 3GPP into
propagon/link/data/impairments.json.

Sources (Word files from https://www.3gpp.org/ftp/Specs/archive/38_series/):

* TR 38.803 V14.5.0 (38803-e50.docx)
  - Tables 6.1.10-1, 6.1.10.1-2, 6.1.10.1-3: phase noise model "Example 1" (multi-pole/zero
    model, 29.55, 45 and 70 GHz) and Table 6.1.10.1-1 (its degradation with frequency)
  - Table 6.1.11.2-1: phase noise model "Example 2" (PLL model: reference, PLL and two VCO
    parts, UE = model 1, BS = model 2) with its loop bandwidths
  - Annex A.1: the memoryless polynomial and generalized memory polynomial (GMP) PA models
    (2.1 GHz GaAs, 2.1 GHz GaN, 28 GHz CMOS, 28 GHz GaN) with their NMSE, sample rates and
    signal bandwidths
* TR 38.808 V17.0.0 (38808-h00.docx): phase noise model set 1 (Table 4.2.3.1-1, expressions in
  the carrier frequency and design margin), set 2 (Table 4.2.3.2-1, 70 GHz UE) and the BS fit of
  Table 4.2.3.3-1 (70 GHz)
* TS 38.104 V20.1.0 (38104-k10.docx): frequency error (Table 6.5.1.2-1), EVM (Tables 6.5.2.2-1
  and 9.6.2.3-1), time alignment error (6.5.3.2), ACLR (Tables 6.6.3.2-1 and 9.7.3.3-1), the EVM
  window lengths of Annexes B and C (Tables B.5.2-1..-4, C.5.2-1, -2, -2a, -2b) and the
  equalizer's moving-average window (B.6)
* TS 38.101-1 V20.1.0 (38101-1-k10_s06-06.docx): UE frequency error (6.4.1), EVM (Table
  6.4.2.1-1), carrier leakage (Table 6.4.2.2-1), IQ image (Table 6.4.2.3-1) and NR ACLR
  (Tables 6.5.2.4.1-1 and -2)

    python tools/extract_impairment_tables.py 38803-e50.docx 38808-h00.docx 38104-k10.docx \
        38101-1-k10_s06-06.docx propagon/link/data/impairments.json
"""
import json
import re
import sys

import docx
from docx.oxml.ns import qn

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def _txt(el):
    parts = [" " if t.tag == qn("w:tab") else (t.text or "") for t in el.iter()
             if t.tag in (qn("w:t"), M + "t", qn("w:tab"))]
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _tex(el):
    """OMML -> a small LaTeX-like string (fractions, powers, subscripts)."""
    tag = el.tag.split("}")[1]

    def kids(e):
        return "".join(_tex(c) for c in e) if e is not None else ""
    if tag == "t":
        return el.text or ""
    if tag == "f":
        return "(" + kids(el.find(M + "num")) + ")/(" + kids(el.find(M + "den")) + ")"
    if tag == "sSup":
        return "(" + kids(el.find(M + "e")) + ")^(" + kids(el.find(M + "sup")) + ")"
    if tag == "sSub":
        return kids(el.find(M + "e")) + "_" + kids(el.find(M + "sub"))
    if tag == "d":
        return "(" + ",".join(kids(e) for e in el.findall(M + "e")) + ")"
    if tag.endswith("Pr"):
        return ""
    return kids(el)


def _cell(tc):
    ms = tc.findall(".//" + M + "oMath")
    return " ".join(_tex(m) for m in ms) if ms else _txt(tc)


def _span(tc):
    g = tc.find(qn("w:tcPr") + "/" + qn("w:gridSpan"))
    return int(g.get(qn("w:val"))) if g is not None else 1


def _body(path, math=False):
    """Paragraph texts and tables in document order: [("p", text) | ("t", rows)].

    A cell merged across columns (gridSpan) is repeated in each column it covers."""
    out = []
    for el in docx.Document(path).element.body.iterchildren():
        if el.tag == qn("w:p"):
            out.append(("p", _txt(el)))
        elif el.tag == qn("w:tbl"):
            rows = []
            for tr in el.iter(qn("w:tr")):
                row = []
                for tc in tr.findall(qn("w:tc")):
                    row += [_cell(tc) if math else _txt(tc)] * _span(tc)
                rows.append(row)
            out.append(("t", rows))
    return out


def _tables(body, wanted):
    """The first table after each caption 'Table <id>:' (or 'Table <id>.')."""
    out, last = {}, None
    for kind, x in body:
        if kind == "p":
            m = re.match(r"Table\s*((?:[A-Z]\.)?\d[\d.]*-\d+[a-z]*)\s*[:.]", x)
            last = m.group(1) if m else (last if not x else None)
        elif last:
            if last in wanted and last not in out:
                out[last] = x
            last = None
    missing = set(wanted) - set(out)
    if missing:
        raise SystemExit(f"tables not found: {sorted(missing)}")
    return out


def _num(s):
    s = s.strip().replace("−", "-").replace(" ", "")
    if s.lower() in ("inf", "infinity"):
        return None                                    # infinite zero: no zero term
    return float(s)


# ---------------------------------------------------------------- TR 38.803 phase noise
def _pole_zero(rows):
    psd0 = float(re.match(r"\s*([\d.]+)", rows[0][1]).group(1))
    psd0_db = float(re.search(r"\(([\d.]+)\s*dB\)", rows[0][1]).group(1))
    assert abs(10 * __import__("math").log10(psd0) - psd0_db) < 0.02, rows[0]
    assert rows[1][1:] == ["fz,n", "αz,n", "fp,m", "αp,m"], rows[1]
    zeros, poles = [], []
    for r in rows[2:]:
        if not re.fullmatch(r"\d+", r[0].strip()):
            continue
        zeros.append([_num(r[1]), _num(r[2])])
        poles.append([_num(r[3]), _num(r[4])])
    return {"psd0": psd0, "psd0_db": psd0_db, "zeros": zeros, "poles": poles}


def tr38803(path):
    body = _body(path)
    t = _tables(body, ["6.1.10-1", "6.1.10.1-1", "6.1.10.1-2", "6.1.10.1-3", "6.1.11.2-1"])
    ex1 = {}
    for fc, tid in ((29.55e9, "6.1.10-1"), (45e9, "6.1.10.1-2"), (70e9, "6.1.10.1-3")):
        d = _pole_zero(t[tid])
        d.update(fc_hz=fc, table=tid, valid_from_hz=100.0)
        ex1[f"{fc / 1e9:g}"] = d
    deg = []
    for r in t["6.1.10.1-1"][1:]:
        deg.append({"fc_ghz": float(r[0].split()[0]), "db": float(r[1].split()[0]), "fom_db": float(r[2].split()[0])})
    rows = t["6.1.11.2-1"]
    head = rows[0]
    parts_row = rows[1]
    assert parts_row[1:] == ["REF clk", "PLL", "VCO V2", "VCO V3"] * 2, parts_row
    keys = {"REF clk": "ref", "PLL": "pll", "VCO V2": "vco_v2", "VCO V3": "vco_v3"}
    vals = {r[0].strip(): r[1:] for r in rows[2:]}
    ex2 = {}
    for side, off, label in (("ue", 0, "Model 1, UE"), ("bs", 4, "Model 2, BS")):
        assert head[1 + off].startswith(label), head
        bw = re.search(r"Loop BW = ([\d.]+)\s*kHz", head[1 + off]).group(1)
        d = {"model": label, "loop_bw_hz": float(bw) * 1e3, "parts": {}}
        for j in range(4):
            name = keys[parts_row[1 + off + j]]
            d["parts"][name] = {"fom_db": float(vals["FOM"][off + j]), "fz_hz": _num(vals["fz"][off + j]),
                                "p_mw": float(vals["P (mW)"][off + j]), "k": float(vals["k"][off + j])}
        ex2[side] = d
    # the equations (6.1.11.2-1..3) are OMML in the text: check the form we implement
    text = " ".join(x for k, x in body if k == "p")
    assert "when f≤loop BW" in text and "when f>loop BW" in text
    ex2["equation"] = ("S_total(f) = S_ref + S_pll for f <= loop BW, S_vco_v2 + S_vco_v3 above; "
                       "S_x(f) = PSD0 (1 + (f/fz)^k) / (1 + f^k); PSD0 = FOM + 20 log10(fc) - 10 log10(P / 1 mW) dB")
    return {"ex1": ex1, "ex1_degradation": deg, "ex2": ex2}, body


# ---------------------------------------------------------------- TR 38.803 PA models
_CPLX = re.compile(r"([+-]?\d+(?:\.\d*)?(?:e[+-]?\d+)?)\s*([+-])\s*(\d+(?:\.\d*)?(?:e[+-]?\d+)?)i", re.IGNORECASE)


def _cvec(s):
    """The complex vector "[a+bi; c-di; ...]" in a paragraph (None if there is none)."""
    groups = [g for g in re.findall(r"\[([^\]]*)\]", s) if ";" in g]
    if not groups:
        return None
    inner = groups[-1]
    out = []
    for item in inner.split(";"):
        item = item.strip().replace(" ", "")
        m = _CPLX.fullmatch(item)
        if not m:
            raise ValueError(f"not a complex number: {item!r}")
        re_, sg, im = m.groups()
        out.append([float(re_), float(sg + im)])
    return out


def pa_models(body):
    names = {"~2 GHz commercially available GaAs": "2.1GHz-GaAs", "~2 GHz, GaN": "2.1GHz-GaN",
             "~28 GHz, CMOS": "28GHz-CMOS", "~28GHz, GaN": "28GHz-GaN"}
    paras = [x for k, x in body if k == "p"]
    i0 = next(i for i, p in enumerate(paras) if p.startswith("A.1") and "Generalized Memory Polynomial" in p)
    i1 = next(i for i, p in enumerate(paras) if i > i0 and p.startswith("B) Memory Polynomial"))
    models, cur, block, key = {}, None, None, None
    for p in paras[i0:i1]:
        m = re.match(r"PA model for (.+?)( with 40MHz signal bandwidth)?$", p)
        if m and m.group(1) in names:
            cur = {"memoryless": {}, "gmp": {"a": {}, "b": {}}}
            models[names[m.group(1)]] = cur
            block = None
            continue
        if cur is None:
            continue
        m = re.search(r"sample rate of ([\d.]+)\s*(MHz|GHz).*?bandwidth of (\d+)\s*MHz", p)
        if m:
            cur["sample_rate_hz"] = float(m.group(1)) * (1e6 if m.group(2) == "MHz" else 1e9)
            cur["bandwidth_hz"] = float(m.group(3)) * 1e6
        m = re.search(r"memoryless model has (-?[\d.]+)\s*dB NMSE", p)
        if m:
            cur["memoryless"]["nmse_db"] = float(m.group(1))
            block = "ml"
        m = re.search(r"GMP model has (-?[\d.]+)\s*dB NMSE", p)
        if m:
            cur["gmp"]["nmse_db"] = float(m.group(1))
            block = None
        if re.match(r"akl\s*;", p):
            block = "a"
        elif re.match(r"bklm\s*;", p):
            block = "b"
        m = re.match(r"l\s*=\s*(-?\d+)\s*(?:,\s*m\s*=\s*(-?\d+))?\s*:", p)
        if m:
            key = m.group(1) if m.group(2) is None else f"{m.group(1)},{m.group(2)}"
        v = _cvec(p)
        if v is not None:
            if block == "ml":
                cur["memoryless"]["a"] = v
                block = None
            elif block == "a":
                cur["gmp"]["a"][key] = v
            elif block == "b":
                cur["gmp"]["b"][key] = v
            else:
                raise ValueError(f"coefficients outside a block: {p[:60]}")
    assert set(models) == set(names.values()), models.keys()
    for n, d in models.items():
        a = d["memoryless"]["a"]
        assert abs(abs(complex(*a[0])) - 1) < 2e-3, (n, a[0])      # unit small-signal gain
        K = len(a)
        assert all(len(v) == K for v in d["gmp"]["a"].values()) and all(len(v) == K for v in d["gmp"]["b"].values())
        assert d["gmp"]["a"] and d["gmp"]["b"] and "sample_rate_hz" in d
    return models


# ---------------------------------------------------------------- TR 38.808 phase noise
def tr38808(path):
    body = _body(path, math=True)
    t = _tables(body, ["4.2.3.1-1", "4.2.3.2-1", "4.2.3.3-1"])
    s1 = {r[0]: r[1:] for r in t["4.2.3.1-1"][1:]}
    def flat(x):
        return re.sub(r"[()\s]", "", x)
    assert flat(s1["PSD0"][0]) == "f_c/3.55e9^2∙10^DM/10", s1["PSD0"]      # (fc / 3.55e9)^2 10^(DM/10)
    assert flat(s1["fz,3"][0]) == "f_c/44.8", s1["fz,3"]
    text = " ".join(x for k, x in body if k == "p")
    assert "For BS, DM=0 while for UE, DM=5 dB" in text
    set1 = {"table": "4.2.3.1-1", "psd0_ref_hz": 3.55e9, "psd0_exponent": 2.0,
            "design_margin_db": {"bs": 0.0, "ue": 5.0},
            "zeros": [[float(s1["fz,1"][0]), float(s1["fz,1"][2])], [float(s1["fz,2"][0]), float(s1["fz,2"][2])],
                      ["fc/44.8", float(s1["fz,3"][2])]],
            "fz3_divisor": 44.8,
            "poles": [[float(s1["fp,1"][0]), float(s1["fp,1"][2])], [float(s1["fp,2"][0]), float(s1["fp,2"][2])]]}
    rows = t["4.2.3.2-1"]
    set2 = _pole_zero(rows)
    assert "1000Hz" in " ".join(rows[-1]), rows[-1]
    set2.update(table="4.2.3.2-1", fc_hz=70e9, valid_from_hz=1000.0, side="ue")
    b = {r[0]: r[1:] for r in t["4.2.3.3-1"][1:]}
    bsfit = {"table": "4.2.3.3-1", "fc_hz": 70e9, "psd0": float(b["PSD0"][0]),
             "zeros": [[float(b[f"fz,{i}"][0]), float(b[f"fz,{i}"][2])] for i in (1, 2, 3)],
             "poles": [[float(b[f"fp,{i}"][0]), float(b[f"fp,{i}"][2])] for i in (1, 2)], "side": "bs"}
    assert "all models are scaled to operate at 70 GHz" in text
    return {"set1": set1, "set2": set2, "bs_fit": bsfit}


# ---------------------------------------------------------------- TS 38.104
def _evm_rows(rows):
    out = []
    for r in rows[1:]:
        if not re.fullmatch(r"\d+", r[0].strip()):
            continue
        cells = [c.strip() for c in r[1:4]]
        out.append({"bw_mhz": float(r[0]), "nfft": int(cells[0].strip("[]")), "cp": int(cells[1].strip("[]")),
                    "w": int(cells[2].strip("[]")), "bracketed": any(c.startswith("[") for c in cells)})
    return out


def ts38104(path):
    body = _body(path)
    wanted = ["6.5.1.2-1", "6.5.2.2-1", "9.6.2.3-1", "6.6.3.2-1", "9.7.3.3-1",
              "B.5.2-1", "B.5.2-2", "B.5.2-3", "B.5.2-4", "C.5.2-1", "C.5.2-2", "C.5.2-2a", "C.5.2-2b"]
    t = _tables(body, wanted)
    fe = {r[0].replace(" BS", "").strip().lower().replace(" ", "_"): float(re.search(r"([\d.]+)\s*ppm", r[1]).group(1))
          for r in t["6.5.1.2-1"][1:]}
    evm = {}
    for r in t["6.5.2.2-1"][1:]:
        if r[0].startswith("Note"):
            continue
        if r[0] == "1024QAM":
            m = re.match(r"([\d.]+)\s*%\s*1\s*([\d.]+)\s*%\s*2", r[1])
            evm["1024qam"] = {"fc_le_4.2ghz": float(m.group(1)), "fc_gt_4.2ghz": float(m.group(2))}
        else:
            evm[r[0].lower()] = float(r[1].replace("%", ""))
    notes = " ".join(t["6.5.2.2-1"][-1])
    assert "equal to or below 4.2 GHz" in notes and "above 4.2 GHz" in notes
    evm2 = {}
    for r in t["9.6.2.3-1"][1:]:
        evm2[r[1].lower()] = {"evm": float(r[2]), "range": r[0]}
    aclr = [r for r in t["6.6.3.2-1"] if r[2].startswith("NR of same BW")]
    assert len(aclr) == 2 and all("45 dB" in r[4] for r in aclr), aclr
    assert [r[1] for r in aclr] == ["BWChannel", "2 x BWChannel"]
    aclr2 = t["9.7.3.3-1"][1]
    m = re.search(r"(\d+)\s*\(Note 3\)\s*(\d+)\s*\(Note 4\)\s*(\d+)\s*\(Note 5\)", aclr2[4])
    notes2 = " ".join(t["9.7.3.3-1"][2])
    assert "24.25 – 33.4 GHz" in notes2 and "37 – 52.6 GHz" in notes2 and "52.6 – 71 GHz" in notes2, notes2
    text = " ".join(x for k, x in body if k == "p")
    tae = re.search(r"For MIMO transmission, at each carrier frequency, TAE shall not exceed (\d+) ns", text)
    ma = re.search(r"The moving average window size is (\d+)", text)
    win = {}
    for tid, key in (("B.5.2-1", "fr1_15"), ("B.5.2-2", "fr1_30"), ("B.5.2-3", "fr1_60"), ("B.5.2-4", "fr1_60_ecp"),
                     ("C.5.2-1", "fr2_60"), ("C.5.2-2", "fr2_120"), ("C.5.2-2a", "fr2_480"), ("C.5.2-2b", "fr2_960")):
        win[key] = {"table": tid, "rows": _evm_rows(t[tid])}
    return {"frequency_error_ppm": fe, "evm_percent": evm, "evm_percent_fr2": evm2,
            "aclr_db": {"adjacent_offsets": ["BWChannel", "2 x BWChannel"], "limit": 45.0, "band_n104": 38.0,
                        "filter": "square, BWConfig, centred on the adjacent NR carrier of the same bandwidth"},
            "aclr_db_fr2": {"24.25-33.4GHz": float(m.group(1)), "37-52.6GHz": float(m.group(2)),
                            "52.6-71GHz": float(m.group(3))},
            "tae_mimo_ns": float(tae.group(1)), "evm_equalizer_moving_average": int(ma.group(1)),
            "evm_window": win}


# ---------------------------------------------------------------- TS 38.101-1
def ts38101_1(path):
    body = _body(path)
    t = _tables(body, ["6.4.2.1-1", "6.4.2.2-1", "6.4.2.3-1", "6.5.2.4.1-1", "6.5.2.4.1-2"])
    evm = {r[0].lower().replace(" ", ""): float(r[2]) for r in t["6.4.2.1-1"][1:]}
    leak = []
    for r in t["6.4.2.2-1"][1:]:
        leak.append({"condition": r[0], "dbc": float(r[1])})
    image = []
    for r in t["6.4.2.3-1"]:
        if r[0].startswith("IQ Image") or (r[0] == "" and image and len(image) < 2 and r[2].startswith("-2")):
            image.append({"db": float(r[2]), "condition": r[3]})
    assert [x["db"] for x in image] == [-28.0, -25.0], image
    pc = t["6.5.2.4.1-2"]
    aclr = {h.replace("Power class ", "pc"): float(v.replace("dB", "")) for h, v in zip(pc[0][1:], pc[1][1:])}
    mbw = t["6.5.2.4.1-1"]
    assert "MBW=REF_SCS*(12*NRB+1)/1000" in " ".join(mbw[2]) and mbw[1][2:] == ["15", "30"], mbw
    text = " ".join(x for k, x in body if k == "p")
    fe = re.search(r"accurate to within ± ([\d.]+) PPM observed over a period of 1 ms", text)
    return {"frequency_error_ppm": float(fe.group(1)), "evm_percent": evm, "carrier_leakage": leak,
            "iq_image": image, "aclr_db": aclr,
            "aclr_measurement_bw": "REF_SCS * (12 * N_RB + 1); REF_SCS 15 kHz up to 50 MHz, 30 kHz above"}


def main(p803, p808, p104, p101, out):
    pn803, body803 = tr38803(p803)
    data = {
        "source": {
            "tr38803": "3GPP TR 38.803 V14.5.0 (38803-e50.docx): 6.1.10, 6.1.11, Annex A.1",
            "tr38808": "3GPP TR 38.808 V17.0.0 (38808-h00.docx): 4.2.3",
            "ts38104": "3GPP TS 38.104 V20.1.0 (38104-k10.docx): 6.5, 6.6.3, 9.6, 9.7.3, Annexes B and C",
            "ts38101_1": "3GPP TS 38.101-1 V20.1.0 (38101-1-k10_s06-06.docx): 6.4.1, 6.4.2, 6.5.2.4.1",
        },
        "phase_noise": {"tr38803": pn803, "tr38808": tr38808(p808)},
        "pa": {"tr38803": pa_models(body803)},
        "requirements": {"ts38104": ts38104(p104), "ts38101_1": ts38101_1(p101)},
    }
    with open(out, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:6])
