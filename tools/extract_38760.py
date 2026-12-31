"""Build propagon/data/study_38760.json from the draft 3GPP TR 38.760-1
(study on 6G radio, RAN1 aspects).

Source: 3GPP TR 38.760-1 V1.0.0 (2026-12), 38760-1-100.docx from
https://www.3gpp.org/ftp/Specs/archive/38_series/38.760-1/38760-1-100.zip.
Version 1.0.0 was sent to 3GPP RAN for information (RP-262619). It is a
draft: the values can still change before the study ends.

The JSON holds

* ``bs_antennas``: Tables A.1-1 to A.1-6, the base station arrays per
  carrier: elements (M, N, P), panels (Mg, Ng), TXRUs per panel and
  polarization (Mp, Np) and the spacing in wavelengths;
* ``power_model``: Tables A.6-1 to A.6-4, the base station power model with
  Set 4 (around 7 GHz) and Category 2.1, in the form of nes_38864.json;
* ``xr``: Tables A.1-14 to A.1-16, the values for immersive gaming and for
  uplink video. The report prints the paragraph and some of its numbers in
  square brackets, which marks them as not settled.

Usage:  python tools/extract_38760.py <38760-1-100.docx> [out.json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import docx
from docx.oxml.ns import qn

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
OUT = Path(__file__).resolve().parent.parent / "propagon" / "data" / "study_38760.json"


def text(el) -> str:
    return "".join(t.text or "" for t in el.iter() if t.tag in (qn("w:t"), M + "t"))


def tables(path) -> dict:
    """{caption number: rows of cell texts}; merged cells appear once."""
    out, caption = {}, None
    for el in docx.Document(path).element.body:
        if el.tag == qn("w:p"):
            m = re.match(r"\s*Table (A\.[0-9.]+-[0-9]+):", text(el))
            if m:
                caption = m.group(1)
        elif el.tag == qn("w:tbl") and caption:
            out[caption] = [[" ".join(text(p).strip() for p in tc.iter(qn("w:p"))).strip() for tc in tr.iter(qn("w:tc"))]
                            for tr in el.iter(qn("w:tr"))]
            caption = None
    return out


def num(s: str) -> float:
    return float(re.search(r"[0-9]+(?:\.[0-9]+)?", s).group())


def numbers(s: str) -> list:
    return [float(x) for x in re.findall(r"[0-9]+(?:\.[0-9]+)?", s)]


CARRIERS = {"A.1-1": "700MHz", "A.1-2": "2GHz", "A.1-3": "4GHz", "A.1-4": "7GHz", "A.1-5": "15GHz", "A.1-6": "30GHz"}


def bs_antennas(t: dict) -> dict:
    out = {}
    for key, carrier in CARRIERS.items():
        place = "outdoor"                      # Table A.1-1 has no indoor part
        out[carrier] = {}
        for r in t[key][1:]:
            if r[0] in ("Indoor", "Outdoor"):
                place = r[0].lower()
                continue
            m = re.match(r"Combination (\d)", r[0])
            if not m:
                continue
            v = [int(x) for x in numbers(r[3])]
            assert len(v) == 7, r
            d = numbers(r[4])
            c = dict(elements=int(num(r[1])), n_txru=int(num(r[2])), bs=v[:3], panels=v[3:5], txru=v[5:7],
                     spacing=d, baseline="Baseline" in r[0], optional="Optional" in r[0])
            assert c["elements"] == v[0] * v[1] * v[2] * v[3] * v[4], r
            assert c["n_txru"] == v[5] * v[6] * v[2] * v[3] * v[4], r
            out[carrier].setdefault(place, {})[m.group(1)] = c
    return out


def power_model(t: dict) -> dict:
    ref = t["A.6-1"]
    sets = {}
    for j, h in enumerate(ref[0][1:]):
        k = re.search(r"Set (\d)", h).group(1)
        col = {r[0]: r[1 + j] for r in ref[1:] if len(r) == len(ref[0])}
        sets[k] = dict(fr=h.split(" ", 2)[2], duplex=col["Duplex"], bandwidth_hz=num(col["System BW"]) * 1e6,
                       scs_hz=num(col["SCS"]) * 1e3, n_trp=int(num(col["Number of TRP"])),
                       n_tx_ru=int(num(col["Total number of DL TX RUs"])),
                       dl_power_dbm=num(col["Total DL power level"]), n_rx_ru=int(num(col["Total number of UL Rx RUs"])))
    p = {}
    for r in t["A.6-2"][2:]:
        v = [num(x) for x in r[1:] if x]
        if len(v) == 2:                        # one value for Cat 1, one for Cat 2 and 2.1
            v = [v[0]] * 4 + [v[1]] * 4
        elif len(v) == 4:                      # Sets 1 to 3 merged
            v = [v[0]] * 3 + [v[1]] + [v[2]] * 3 + [v[3]]
        assert len(v) == 8, r
        p[r[0].lower().replace(" ", "_")] = {"1": v[:4], "2": v[4:], "2.1": v[4:]}
    cats = ("1", "2", "2.1")
    ms = {r[0].lower().replace(" ", "_"): dict(zip(cats, (num(x) * (1.0 if "ms" in x else 1000.0) for x in r[1:])))
          for r in t["A.6-3"][1:]}
    e = {}
    for r in t["A.6-4"][2:]:
        v = [num(x) for x in r[1:]]
        assert len(v) == 6, r
        e[r[0].lower().replace(" ", "_")] = {c: [v[2 * i]] * 3 + [v[2 * i + 1]] for i, c in enumerate(cats)}
    states = {}
    for c in cats:
        states[c] = {}
        for s in range(4):
            st = {k: dict(p=p[k][c][s], t_ms=ms[k][c], e=e[k][c][s]) for k in ("deep_sleep", "light_sleep")}
            st["micro_sleep"] = dict(p=p["micro_sleep"][c][s], t_ms=0.0, e=0.0)
            st.update({k: dict(p=p[k][c][s]) for k in ("active_dl", "active_ul")})
            states[c][str(s + 1)] = st
    return dict(reference=sets, states=states)


def xr(t: dict) -> dict:
    a = {r[0].split(":")[0]: r[-1] for r in t["A.1-14"][1:]}
    b = {r[0].split(":")[0]: r[-1] for r in t["A.1-15"][1:]}
    u = {r[0].split(":")[0]: r[-1] for r in t["A.1-16"][1:]}
    share = [num(b[k]) / 100 for k in ("STD", "Min", "Max")]
    first, second = re.split(r"2nd candidate", u["Packet size"])
    grab = lambda s: [x / 100 for x in numbers(re.search(r"STD/Min/Max=([^)]*)", s).group(1))]
    pdb = [k for k in a if k == "PDB"][0]
    return dict(gaming=dict(rate_mbps=numbers(a["data rate"]), fps=numbers(a["frame generation rate"]),
                            pdb_ms=numbers(a[pdb]), size=share),
                ul_video=dict(rate_mbps=numbers(u["Data rate"]), fps=numbers(u["packet generation rate"]),
                              pdb_ms=numbers(u["PDB"]), size=grab(first), size_2=grab(second)),
                size_columns=["std", "min", "max"])


def main(path, out=OUT):
    t = tables(path)
    d = dict(source="3GPP TR 38.760-1 V1.0.0 (2026-12), draft for information, Tables A.1-1 to A.1-6, A.1-14 to "
                    "A.1-16 and A.6-1 to A.6-4 (tools/extract_38760.py)",
             bs_antennas=bs_antennas(t), power_model=power_model(t), xr=xr(t))
    Path(out).write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:3])
