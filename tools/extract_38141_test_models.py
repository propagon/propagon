"""Build propagon/hil/data/test_models.json from the 3GPP base station test documents.

Sources (from https://www.3gpp.org/ftp/Specs/archive/38_series/):

* TS 38.141-1 V19.6.0 (38141-1-j60.docx), clause 4.9.2: the FR1 test models
  NR-FR1-TM; Table 6.5.3.5-1: EVM limits; Table 6.5.2.5-1: frequency error;
* TS 38.141-2 V19.6.0 (38141-2-j60.docx), clause 4.9.2: the FR2 test models
  NR-FR2-TM; Table 6.6.3.5.2-1: EVM limits;
* TS 38.104 V19.6.0 (38104-j60.docx), Tables A.1-1, A.1-1a, A.1-2, A.2-1 and
  A.2-1a: reference channels for sensitivity and dynamic range.

The formulas of the boosted resource blocks are written by hand in
propagon/hil/testmodels.py; this script stops when their text in the document
is not the one that they were written from.

Usage:  python tools/extract_38141_test_models.py <folder with the three .docx> [out.json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import docx

OUT = Path(__file__).resolve().parents[1] / "propagon" / "hil" / "data" / "test_models.json"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

N_RBG = ("N_{RBG}=min(⌊(x(N_{RB}-3))/(P)⌋,(1)/(2)(⌊(N_{RB}-3+3modP-P)/(P)⌋-⌊(N_{RB}-3+3modP-P)/(P)⌋mod2)+1)")
LAST_RBG = "⌊(N_{RB}-3+3modP)/(P)⌋-1"


def equation(e) -> str:
    """An equation as text: fractions as (a)/(b), indices as _{} and ^{}."""
    def part(name):
        return equation(e.find(M + name))
    tag = e.tag.replace(M, "")
    if tag == "r":
        return "".join(x.text or "" for x in e.iter(M + "t"))
    if tag == "f":
        return f"({part('num')})/({part('den')})"
    if tag == "sSub":
        return f"{part('e')}_{{{part('sub')}}}"
    if tag == "sSup":
        return f"{part('e')}^{{{part('sup')}}}"
    if tag == "sSubSup":
        return f"{part('e')}_{{{part('sub')}}}^{{{part('sup')}}}"
    if tag == "d":
        sign = {k: (x.get(M + "val") if (x := e.find(f"{M}dPr/{M}{k}")) is not None else c)
                for k, c in (("begChr", "("), ("endChr", ")"))}
        return sign["begChr"] + ", ".join(equation(x) for x in e.findall(M + "e")) + sign["endChr"]
    if tag.endswith("Pr"):
        return ""
    return "".join(equation(x) for x in e)


def text(p) -> str:
    out = []

    def walk(e):
        for c in e:
            if c.tag in (M + "oMath", M + "oMathPara"):
                out.append(equation(c))
            elif c.tag == W + "t":
                out.append(c.text or "")
            elif c.tag == W + "tab":
                out.append(" ")
            else:
                walk(c)
    walk(p)
    return re.sub(r"\s+", " ", "".join(out).replace("\xa0", " ")).strip()


def read(path, join=False):
    """``({caption: rows}, paragraphs)`` of a document. ``join``: a caption
    has all the tables below it, not only the first."""
    tables, paras, cap = {}, [], ""
    for el in docx.Document(str(path)).element.body.iterchildren():
        if el.tag == W + "p":
            t = text(el)
            if t:
                cap = t
                paras.append(t)
        elif el.tag == W + "tbl":
            rows = [["\n".join(x for x in (text(p) for p in c.iter(W + "p")) if x) for c in r.iter(W + "tc")]
                    for r in el.iter(W + "tr")]
            if join:
                rows = tables.pop(cap, []) + rows
            tables.setdefault(cap, rows)
    return tables, paras


def table(tables, start):
    hit = [k for k in tables if re.match(re.escape(start) + r"[ :]", k)]
    if len(hit) != 1:
        raise ValueError(f"{start}: {len(hit)} tables")
    return tables[hit[0]]


def need(rows, name, value=None, squeeze=True):
    """The value of the row ``name``; stops when it is not ``value``."""
    def norm(s):
        return re.sub(r"\s", "", s) if squeeze else s
    got = [r[1] for r in rows if norm(r[0]) == norm(name)]
    if not got:
        raise ValueError(f"no row {name!r}")
    if value is not None and norm(got[0]) != norm(value):
        raise ValueError(f"{name}: {got[0]!r}, not {value!r}")
    return got[0]


def tdd(rows):
    """``{subcarrier spacing: [period in ms, slots, symbols down, slots, symbols up]}``"""
    names = ("Periodicity (ms) for dl-UL-TransmissionPeriodicity", "nrofDownlinkSlots", "nrofDownlinkSymbols",
             "nrofUplinkSlots", "nrofUplinkSymbols")
    row = {re.sub(r"\s", "", r[0]): r[1:] for r in rows}
    scs = row["referenceSubcarrierSpacing(kHz)"]
    cols = [row[re.sub(r"\s", "", n)] for n in names]
    out = {s: [float(c[i]) if k == 0 else int(c[i]) for k, c in enumerate(cols)] for i, s in enumerate(scs)}
    for s, (ms, d, ds, u, us) in out.items():
        slots = ms * int(s) / 15
        gap = 14 * (slots - d - u) - ds - us
        if gap < 0 or slots != round(slots):
            raise ValueError(f"{s} kHz: the pattern does not fit")
    return out


def pdcch(rows):
    for name, value in (("# of symbols used for control channel", "2"), ("Aggregation level", "1"),
                        ("Starting symbol number for control channel", "0"), ("# of CCEs allocated to PDCCH", "1"),
                        ("Starting RB location for PDCCH", "0"), ("# of available REGs", "6"),
                        ("Ratio of PDCCH EPRE to DM-RS EPRE", "0 dB"), ("Boosting level of control channel", "0 dB")):
        need(rows, name, value)
    return {"symbols": 2, "rb_start": 0, "n_rb": 3}


def pdsch(rows, users, additional):
    need(rows, rows[1][0], "PDSCH mapping type A")
    need(rows, "dmrs-AdditionalPosition for additional DM-RS symbol(s)", str(additional))
    need(rows, "dmrs-Type for comb pattern", "Configuration type 1")
    need(rows, "maxLength", "1")
    need(rows, "Ratio of PDSCH EPRE to DM-RS EPRE", "0 dB")
    if need(rows, "dmrs-TypeA-Position for the first DM-RS symbol").strip("'‘’") != "pos2":
        raise ValueError("DM-RS position")
    out, user = {}, None
    for r in users[1:]:
        if m := re.fullmatch(r"PDSCH ?n_\{RNTI\}=(\d)", r[0]):
            user = out.setdefault(m[1], {})
        elif r[0] == "Starting symbol":
            user["start_symbol"] = int(r[1])
        elif r[0] == "Starting PRB location":
            user["rb_start"] = int(r[1])
        elif r[0] == "Number of PRBs":
            user["n_rb"] = int(r[1])
    return {"type_a_position": 2, "additional_position": additional, "users": out}


def uses(paras, title):
    """What the clause ``title`` says the model is for."""
    i = max(k for k, p in enumerate(paras) if p == title)
    out = []
    for p in paras[i + 2:]:
        if not p.startswith("- "):
            break
        out.append(p[2:].strip())
    return out


def frcs(tables, start, additional=1):
    rows = table(tables, start)
    row = {re.sub(r" \(.*", "", r[0]): r[1:] for r in rows}
    note = rows[-1][0]
    code = int(re.search(r"target coding rate = (\d+)/1024", note)[1])
    out = {}
    for i, name in enumerate(row["Reference channel"]):
        def v(k, i=i):
            x = row[k][i].strip()
            return 0 if x == "-" else int(x)
        out[name] = {"table": start.replace("Table ", ""), "layers": 1, "additional_position": additional,
                     "scs_khz": v("Subcarrier spacing"), "n_rb": v("Allocated resource blocks"),
                     "n_data_symbols": v("CP-OFDM Symbols per slot"), "modulation": row["Modulation"][i],
                     "code_rate_1024": float(code), "payload": v("Payload size"),
                     "tb_crc": v("Transport block CRC"), "cb_crc": v("Code block CRC size"),
                     "n_code_blocks": v("Number of code blocks - C"),
                     "k_prime": v("Code block size including CRC"), "bits_per_slot": v("Total number of bits per slot"),
                     "re_per_slot": v("Total symbols per slot")}
    return out


def main(folder, out=OUT):
    folder = Path(folder)
    t1, p1 = read(folder / "38141-1-j60.docx")
    t2, p2 = read(folder / "38141-2-j60.docx")
    t4, _ = read(folder / "38104-j60.docx")

    models = {}

    def model(name, clause, paras, **kw):
        title = f"{clause} {'NR ' if 'FR2' in name else ''}FR{name[5]} test model {name.split('-TM')[1]} ({name})"
        models[name] = {**kw, "uses": uses(paras, title)}

    # FR1
    full = table(t1, "Table 4.9.2.2.1-1")
    for user, first in ((0, "3"), (2, "0")):
        need(full, f"Starting RB location of PDSCH n_{{RNTI}}={user}", first)
    need(full, "Modulation PDSCH n_{RNTI}=0", "QPSK")
    need(full, "Modulation of PDSCH n_{RNTI}=2", "QPSK")
    model("NR-FR1-TM1.1", "4.9.2.2.1", p1, kind="full", scheme="qpsk")

    r = table(t1, "Table 4.9.2.2.2-1")
    need(r, "Target percent of QPSK PDSCH PRBs boosted", "x=40%")
    if not need(r, "# of QPSK PDSCH RBGs which are boosted").startswith(N_RBG):
        raise ValueError("TM1.2: another formula")
    if LAST_RBG not in need(r, "Locations of PDSCH RBGs which are boosted"):
        raise ValueError("TM1.2: another location")
    model("NR-FR1-TM1.2", "4.9.2.2.2", p1, kind="groups", fraction=0.4, level_db=float(need(r, "Level of boosting (dB)")),
          groups_user=0, groups_scheme="qpsk", rest_user=1, rest_scheme="qpsk", measured=[])

    r = table(t1, "Table 4.9.2.2.3-1")
    need(r, "# of 64QAM PDSCH PRBs", "1")
    need(r, "Level of boosting (dB)", "0")
    where = re.sub(r"\s", "", need(r, "Location of 64QAM PRB"))
    if not where.startswith("SlotRBn3n0") or "3n+1⌊(N_{RB})/(2)⌋" not in where or "3n+2N_{RB}-1" not in where:
        raise ValueError(f"TM2: {where}")
    for name, clause, scheme, word in (("NR-FR1-TM2", "4.9.2.2.3", "64qam", None), ("NR-FR1-TM2a", "4.9.2.2.4", "256qam", "256QAM"),
                                       ("NR-FR1-TM2b", "4.9.2.2.4A", "1024qam", "1024QAM")):
        model(name, clause, p1, kind="single", scheme=scheme)
        if word and not any(f"replaced by {word} PDSCH PRBs" in p and "4.9.2.2.3-1" in p for p in p1):
            raise ValueError(name)
    for name, clause, word in (("NR-FR1-TM3.1", "4.9.2.2.5", "64QAM"), ("NR-FR1-TM3.1a", "4.9.2.2.6", "256QAM"),
                               ("NR-FR1-TM3.1b", "4.9.2.2.6A", "1024QAM")):
        if not any(f"QPSK PDSCH PRBs replaced by {word} PDSCH PRBs" in p and "4.9.2.2.1-1" in p for p in p1):
            raise ValueError(name)
        model(name, clause, p1, kind="full", scheme=word.lower())

    r = table(t1, "Table 4.9.2.2.7-1")
    need(r, "Target percent of 16QAM PDSCH PRBs deboosted", "x = 60%")
    if N_RBG not in need(r, "# of 16QAM PDSCH RBGs within a slot for which EVM is measured"):
        raise ValueError("TM3.2: another formula")
    if LAST_RBG not in need(r, "Locations of 16QAM RBGs which are deboosted"):
        raise ValueError("TM3.2: another location")
    model("NR-FR1-TM3.2", "4.9.2.2.7", p1, kind="groups", fraction=0.6, level_db=float(need(r, "Level of deboosting (dB)")),
          groups_user=1, groups_scheme="16qam", rest_user=0, rest_scheme="qpsk", measured=[1])
    r = table(t1, "Table 4.9.2.2.8-1")
    need(r, "Target percent of QPSK PDSCH PRBs deboosted", "x = 50 %")
    if N_RBG not in need(r, "# of QPSK PDSCH RBGs within a slot for which EVM is measured"):
        raise ValueError("TM3.3: another formula")
    if LAST_RBG not in need(r, "Locations of QPSK RBGs which are deboosted"):
        raise ValueError("TM3.3: another location")
    model("NR-FR1-TM3.3", "4.9.2.2.8", p1, kind="groups", fraction=0.5, level_db=float(need(r, "Level of deboosting (dB)")),
          groups_user=1, groups_scheme="qpsk", rest_user=0, rest_scheme="qpsk", measured=[1])

    users = {row[0]: row[1] for row in table(t1, "Table 4.9.2.3.2-1")[1:]}
    if sorted(users) != sorted(models):
        raise ValueError(f"models {sorted(users)}, read {sorted(models)}")
    for name, words in (("NR-FR1-TM1.2", "0 for boosted PRBs\n1 for de-boosted PRBs"),
                        ("NR-FR1-TM3.2", "0 for QPSK PRBs\n1 for 16QAM PRBs"),
                        ("NR-FR1-TM3.3", "0 for QPSK PRBs for which EVM is not measured\n1 for QPSK PRBs for which EVM is measured")):
        if not users[name].startswith(words):
            raise ValueError(f"{name}: {users[name]!r}")

    # FR2
    full = table(t2, "Table 4.9.2.2.1-1")
    need(full, "Starting RB location of PDSCH n_{RNTI}=0", "3")
    model("NR-FR2-TM1.1", "4.9.2.2.1", p2, kind="full", scheme="qpsk")
    where = re.sub(r"\s", "", need(table(t2, "Table 4.9.2.2.2-1"), "Location of 64QAM PRB"))
    if not where.startswith("SlotRBn3n0") or "3n+1⌊(N_{RB})/(2)⌋" not in where or "3n+2N_{RB}-1" not in where:
        raise ValueError(f"FR2 TM2: {where}")
    if not any("For 16QAM and QPSK, specific physical channel parameters for NR-FR2-TM2" in p for p in p2):
        raise ValueError("FR2 TM2: schemes")
    model("NR-FR2-TM2", "4.9.2.2.2", p2, kind="single", scheme="64qam", schemes=["qpsk", "16qam", "64qam"])
    model("NR-FR2-TM2a", "4.9.2.2.2a", p2, kind="single", scheme="256qam")
    model("NR-FR2-TM3.1", "4.9.2.2.3", p2, kind="full", scheme="64qam", schemes=["qpsk", "16qam", "64qam"])
    model("NR-FR2-TM3.1a", "4.9.2.2.4", p2, kind="full", scheme="256qam")
    if sorted(row[0] for row in table(t2, "Table 4.9.2.3.2-1")[1:]) != sorted(m for m in models if "FR2" in m):
        raise ValueError("FR2 models")

    ptrs = need(table(t2, "Table 4.9.2.2-3"), "PTRS configuration and density", squeeze=False)
    if re.sub(r"\s", "", ptrs) != "LPT-RS=4KPT-RS=2k_{ref}^{RE}=00":
        raise ValueError(f"PT-RS {ptrs!r}")
    need(table(t2, "Table 4.9.2.2-3"), "Ratio of PT-RS EPRE to DM-RS EPRE", "0 dB")

    def percent(rows):
        return {r[0].lower(): float(re.search(r"[\d.]+", r[1])[0]) for r in rows[1:] if len(r) == 2}

    evm1, last = percent(table(t1, "Table 6.5.3.5-1")), table(t1, "Table 6.5.3.5-1")
    many = [float(x) for x in re.findall(r"([\d.]+) %", next(r for r in last if r[0] == "1024QAM")[1])]
    if "4.2 GHz" not in last[-1][0] or len(many) != 2:
        raise ValueError("EVM of 1024QAM")
    evm1["1024qam"] = many
    error = {}
    for r in table(t1, "Table 6.5.2.5-1")[1:]:
        m = re.fullmatch(r"±\(([\d.]+) ppm \+ (\d+) Hz\)", r[1])
        error[r[0].replace(" BS", "").lower().replace(" ", "_")] = [float(m[1]), float(m[2])]

    channels = {}
    for start in ("Table A.1-1", "Table A.1-1a", "Table A.1-2", "Table A.2-1", "Table A.2-1a"):
        channels.update(frcs(t4, start))

    data = {
        "source": {"FR1 test models, limits": "3GPP TS 38.141-1 V19.6.0, clauses 4.9.2, 6.5.2.5 and 6.5.3.5",
                   "FR2 test models, limits": "3GPP TS 38.141-2 V19.6.0, clauses 4.9.2 and 6.6.3.5.2",
                   "reference channels": "3GPP TS 38.104 V19.6.0, Annexes A.1 and A.2"},
        "FR1": {"tdd": tdd(table(t1, "Table 4.9.2.2-1")), "pdcch": pdcch(table(t1, "Table 4.9.2.2-2")),
                "pdsch": pdsch(table(t1, "Table 4.9.2.2-3"), table(t1, "Table 4.9.2.2-4"), 1),
                "evm_percent": evm1, "frequency_error": error},
        "FR2": {"tdd": tdd(table(t2, "Table 4.9.2.2-1")), "pdcch": pdcch(table(t2, "Table 4.9.2.2-2")),
                "pdsch": {**pdsch(table(t2, "Table 4.9.2.2-3"), table(t2, "Table 4.9.2.2-4"), 0),
                          "ptrs": {"time_density": 4, "frequency_density": 2, "re_offset": "00"}},
                "evm_percent": percent(table(t2, "Table 6.6.3.5.2-1"))},
        "models": models, "frc": channels}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(models)} test models, {len(channels)} reference channels -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
