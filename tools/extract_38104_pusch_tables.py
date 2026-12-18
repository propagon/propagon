"""Extract the FR1 PUSCH performance requirements of TS 38.104 for Propagon Link validation.

Source: 3GPP TS 38.104 V20.1.0 (38104-k10.docx from
https://www.3gpp.org/ftp/Specs/archive/38_series/38.104/38104-k10.zip):

* Table 8.2.1.1-1 (test parameters) and Tables 8.2.1.2-1 to 8.2.1.2-20 (required SNR for
  70 % / 30 % of the maximum throughput, PUSCH with transform precoding disabled);
* the Annex A tables "FRC parameters for FR1 PUSCH performance requirements, transform
  precoding disabled" (fixed reference channels: allocation, modulation, code rate, payload,
  CRCs, code blocks, bits per slot);
* Annex G: Tables G.2.1.1-1 to G.2.1.1-4 (FR1 tapped delay lines TDLA30, TDLB100, TDLC300)
  and Table G.2.2-1 (FR1 Doppler combinations).

The requirement tables draw their merged "Number of TX / RX antennas" cells with borders
rather than vertical merges, so the antenna groups are rebuilt from the contents: the number
of TX antennas equals the layers of the row's FRC (1Tx, 2Tx two-layer, 3Tx three-layer, 4Tx
four-layer), and an RX group ends where a (channel, FRC) pair repeats within the TX group.
Every group must then hold exactly one RX antenna number, which the script checks.

    python tools/extract_38104_pusch_tables.py 38104-k10.docx propagon/link/data/ts38104_pusch.json
"""
import json
import re
import sys

import docx
from docx.oxml.ns import qn

SOURCE = "3GPP TS 38.104 V20.1.0 (2025-12)"


def text(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def rows_of(tbl):
    out = []
    for tr in tbl.iter(qn("w:tr")):
        row = []
        for tc in tr.findall(qn("w:tc")):
            pr = tc.find(qn("w:tcPr"))
            span = 1
            if pr is not None and pr.find(qn("w:gridSpan")) is not None:
                span = int(pr.find(qn("w:gridSpan")).get(qn("w:val")))
            paras = [text(p).strip() for p in tc.iter(qn("w:p"))]
            row += [re.sub(r"\s+", " ", " ".join(x for x in paras if x)).strip()] * span
        out.append(row)
    return out


def tables_with_captions(doc):
    """(caption, table element) pairs: the caption is the last non-empty paragraph."""
    cap = None
    for el in doc.element.body.iterchildren():
        if el.tag == qn("w:p"):
            t = text(el).strip()
            if t:
                cap = t
        elif el.tag == qn("w:tbl"):
            yield cap or "", el


def num(s):
    s = s.replace("\u2212", "-").strip()
    return float(s) if "." in s else int(s)


def rate(s):
    m = re.match(r"\s*([0-9.]+)\s*/\s*1024", s)
    return float(m.group(1)) if m else None


FRC_ROWS = {
    "Subcarrier spacing": "scs_khz",
    "Allocated resource blocks": "n_rb",
    "CP-OFDM Symbols per slot": "n_data_symbols",
    "Data bearing CP-OFDM Symbols per slot": "n_data_symbols",
    "Data beraing CP-OFDM Symbols per slot": "n_data_symbols",      # typo in Table A.3A-1
    "Modulation": "modulation",
    "Code rate": "code_rate_1024",
    "Payload size": "payload",
    "Transport block CRC": "tb_crc",
    "Code block CRC size": "cb_crc",
    "Number of code blocks": "n_code_blocks",
    "Code block size including CRC": "k_prime",
    "Total number of bits per slot": "bits_per_slot",
    "Total symbols per slot": "re_per_slot",
    "Total resource elements per slot": "re_per_slot",
}


def parse_frc(cap, rows):
    """{name: FRC} of one Annex A table (names can repeat in other tables, see main)."""
    m = re.match(r"Table (A\.[0-9A-Z]+-[0-9A-Z]+):", cap)
    layers = int(re.search(r"(\d+) transmission layer", cap).group(1))
    pos = int(re.search(r"pos(\d)", cap).group(1))
    names, name_notes = [], {}
    for raw in rows[0][1:]:             # "G-FR1-A4-11 (Note 3)", and the typo "G-FR1A4-15"
        ref = re.search(r"\(\s*Note\s*(\d+)\s*\)", raw, re.IGNORECASE)
        n = re.sub(r"^G-FR1[\s-]*A", "G-FR1-A", (raw[:ref.start()] if ref else raw).strip())
        names.append(n)
        if ref:
            name_notes[n] = int(ref.group(1))
    frcs = {n: {"table": m.group(1), "layers": layers, "additional_position": pos} for n in names}
    for n, k in name_notes.items():
        frcs[n].setdefault("value_notes", {})["name"] = k
    note = ""
    for r in rows[1:]:
        label = r[0]
        if label.upper().startswith("NOTE"):
            note = " ".join(dict.fromkeys(r))
            continue
        key = next((v for k, v in FRC_ROWS.items() if label.startswith(k)), None)
        if key is None:                 # e.g. "Number of TBoMS slots" (multi-slot FRCs)
            for n, v in zip(names, r[1:]):
                frcs[n].setdefault("extra", {})[label] = v.strip()
            continue
        for n, v in zip(names, r[1:]):
            v = v.strip()
            if key == "modulation":
                frcs[n][key] = v.replace(" ", "")          # "64 QAM" in Table A.11-1
            elif key == "code_rate_1024":
                frcs[n][key] = rate(v)
            else:
                ref = re.search(r"\(\s*Note\s*(\d+)\s*\)", v, re.IGNORECASE)
                if ref:                 # a value with its own footnote, e.g. "12(Note4)"
                    frcs[n].setdefault("value_notes", {})[key] = int(ref.group(1))
                    v = v[:ref.start()].strip()
                frcs[n][key] = 0 if v in ("-", "") else num(v)
    return frcs, note


def pick(frcs, name, scs, n_rb, layers=None):
    """The variant of FRC ``name`` for this SCS and full allocation (the spec reuses some names,
    e.g. G-FR1-A4-22 is a 2-layer 25-RB FRC in Table A.4-4 and a 3-layer 270-RB one in A.4-9)."""
    c = [f for f in frcs[name] if f["scs_khz"] == scs and f["n_rb"] == n_rb
         and (layers is None or f["layers"] == layers)]
    if len(c) == 1:
        return c[0]
    # Table 8.2.1.2-20 (15 kHz) names the 30 kHz, 273-RB FRCs G-FR1-A3-46, A4-24, A5-20: keep the
    # row with its FRC by name and layers, flagged, so it is left out of the validation
    c = [f for f in frcs[name] if layers is None or f["layers"] == layers]
    if len(c) != 1:
        raise ValueError(f"{name}: no single FRC for {scs} kHz, {n_rb} RB, {layers} layers")
    return dict(c[0], mismatch=f"the table is {scs} kHz with {n_rb} RB")


def parse_requirements(cap, rows, frcs, nrb):
    m = re.match(r"Table (8\.2\.1\.2-\d+): Minimum requirements for PUSCH with (\d+)% of maximum throughput, "
                 r"Type ([AB]),? (\d+) MHz channel bandwidth, (\d+) kHz SCS", cap)
    tab, frac, mapping, bw, scs = m.groups()
    n_rb = nrb[scs][bw]
    hdr = rows[0]
    assert hdr[0].startswith("Number of TX") and hdr[1].startswith("Number of RX") and hdr[-1].startswith("SNR")
    groups, cur, tx_layers, tx_groups = [], None, None, []
    for r in rows[1:]:
        tx, rx, cp, cond, fr, frc, pos, snr = r[:8]
        if tx.strip():
            layers = int(tx)
        else:                           # the FRC's layers; a repeated name keeps the current group
            cands = {f["layers"] for f in frcs[frc] if f["scs_khz"] == int(scs) and f["n_rb"] == n_rb}
            layers = cands.pop() if len(cands) == 1 else tx_layers
        pick(frcs, frc, int(scs), n_rb, layers)
        key = (cond, frc)
        if layers != tx_layers:
            tx_groups.append({"layers": layers, "tx": []})
        if tx.strip():
            tx_groups[-1]["tx"].append(int(tx))
        if cur is None or layers != tx_layers or key in cur["keys"]:
            cur = {"keys": set(), "rows": [], "rx": [], "layers": layers}
            groups.append(cur)
            tx_layers = layers
        cur["keys"].add(key)
        cur["rows"].append((cp, cond, fr, frc, pos, snr))
        if rx.strip():
            cur["rx"].append(int(rx))
    for g in tx_groups:                 # each TX group shows its antenna number once, = layers
        if g["tx"] != [g["layers"]]:
            raise ValueError(f"{tab}: a {g['layers']}-layer group shows TX antennas {g['tx']}")
    out = []
    for g in groups:
        if len(g["rx"]) != 1:
            raise ValueError(f"{tab}: an RX antenna group holds {g['rx']}")
        for cp, cond, fr, frc, pos, snr in g["rows"]:
            ch, corr = cond.split()
            f = pick(frcs, frc, int(scs), n_rb, g["layers"])
            out.append({"table": tab, "mapping": mapping, "bandwidth_mhz": int(bw), "scs_khz": int(scs),
                        "fraction": int(frac), "n_tx": g["layers"], "n_rx": g["rx"][0], "cp": cp.lower(),
                        "channel": ch, "correlation": corr.lower(), "frc": frc, "frc_table": f["table"],
                        "additional_position": int(pos.replace("pos", "")), "snr_db": num(snr)})
            if "mismatch" in f:
                out[-1]["frc_mismatch"] = f"{frc} ({f['table']}) is {f['scs_khz']} kHz with {f['n_rb']} RB; " \
                                          + f["mismatch"]
            assert int(fr.rstrip(" %")) == int(frac)
    return out


def main(src, dst, bandwidths="propagon/link/data/nr_bandwidths.json"):
    with open(bandwidths) as f:
        nrb = json.load(f)["tables"]["FR1"]
    doc = docx.Document(src)
    frcs, req, params, profiles, combos, notes = {}, [], [], {}, {}, {}
    pending = []
    for cap, tbl in tables_with_captions(doc):
        rows = rows_of(tbl)
        if re.match(r"Table A\.[0-9A-Z]+-[0-9A-Z]+: FRC parameters for FR1 PUSCH performance", cap) and \
                "transform precoding disabled" in cap:
            if any(r[0].startswith("Number of TBoMS slots") for r in rows):
                continue                # multi-slot TB FRCs (clause 8.2.12), not slot-based
            got, note = parse_frc(cap, rows)
            for name, f in got.items():
                frcs.setdefault(name, []).append(f)
            notes[next(iter(got.values()))["table"]] = note
        elif re.match(r"Table 8\.2\.1\.2-\d+:", cap):
            pending.append((cap, rows))
        elif cap.startswith("Table: 8.2.1.1-1"):
            last = ""
            for r in rows[1:]:
                vals = list(dict.fromkeys(x for x in r if x))
                if len(vals) == 3:
                    last = vals[0]
                    params.append(vals)
                elif len(vals) == 2:
                    params.append([last, vals[0], vals[1]] if r[0] == "" else vals)
        elif re.match(r"Table G\.2\.1\.1-[234]:", cap):
            name = re.match(r"Table G\.2\.1\.1-[234]: (TDL[A-Z]\d+)", cap).group(1)
            profiles.setdefault(name, {})["taps_ns_db"] = [[num(r[1]), num(r[2])] for r in rows[1:] if r[0].strip()]
        elif cap.startswith("Table G.2.1.1-1:"):
            for r in rows[1:]:
                profiles.setdefault(r[0], {}).update(
                    n_taps=int(r[1]), ds_ns=num(r[2].split()[0]), span_ns=num(r[3].split()[0]),
                    resolution_ns=num(r[4].split()[0]))
        elif cap.startswith("Table G.2.2-1:"):
            for r in rows[1:]:
                combos[r[0]] = {"profile": r[1], "max_doppler_hz": num(r[2].split()[0])}
    for cap, rows in pending:          # the FRC tables come after the requirements
        req += parse_requirements(cap, rows, frcs, nrb)
    used = sorted({(r["frc"], r["frc_table"]) for r in req})
    out = {"source": SOURCE + ": clause 8.2.1 (Tables 8.2.1.1-1, 8.2.1.2-1 to 8.2.1.2-20), Annex A "
                              "(FR1 PUSCH FRCs, transform precoding disabled), Annex G (Tables G.2.1.1-1 to "
                              "G.2.1.1-4, G.2.2-1)",
           "test_parameters": params, "requirements": req,
           "frc": {k: frcs[k] for k in sorted(frcs)}, "frc_notes": notes, "frc_used": [list(u) for u in used],
           "delay_profiles": profiles, "channels": combos}
    with open(dst, "w") as f:           # one requirement / FRC per line
        f.write("{\n")
        items = list(out.items())
        for i, (k, v) in enumerate(items):
            end = ",\n" if i < len(items) - 1 else "\n"
            if isinstance(v, list) and v and isinstance(v[0], dict):
                body = ",\n  ".join(json.dumps(x, separators=(",", ":")) for x in v)
                f.write(f"{json.dumps(k)}: [\n  {body}\n]{end}")
            elif isinstance(v, dict) and k in ("frc", "delay_profiles", "frc_notes", "channels"):
                body = ",\n  ".join(f"{json.dumps(a)}: {json.dumps(b, separators=(',', ':'))}"
                                     for a, b in v.items())
                f.write(f"{json.dumps(k)}: {{\n  {body}\n}}{end}")
            else:
                f.write(f"{json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}{end}")
        f.write("}\n")
    print(f"{len(req)} requirements in {len(pending)} tables, {sum(map(len, frcs.values()))} FRCs "
          f"({len(used)} used), "
          f"{len(profiles)} delay profiles, {len(combos)} channel combinations")


if __name__ == "__main__":
    main(*sys.argv[1:3])
