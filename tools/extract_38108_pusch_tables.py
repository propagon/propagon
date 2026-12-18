"""Extract the FR1-NTN PUSCH performance requirements of TS 38.108 for Propagon Link validation.

Source: 3GPP TS 38.108 V20.0.0 (38108-k00.docx from
https://www.3gpp.org/ftp/Specs/archive/38_series/38.108/38108-k00.zip), the satellite access
node (SAN) conformance specification:

* Table 5.3.2-1 (N_RB of the FR1-NTN channel bandwidths);
* clause 8.2.1: Table 8.2.1.1-1 (test parameters) and Tables 8.2.1.2-1 to 8.2.1.2-4 (SNR for
  70 % of the maximum throughput, PUSCH with transform precoding disabled);
* clause 8.2.4: Table 8.2.4.1-1 and Tables 8.2.4.2-1 to 8.2.4.2-4 (PUSCH repetition type A,
  aggregation factor 2: SNR for a residual BLER of 1 %);
* clause 8.2.5: Table 8.2.5.1-1 and Tables 8.2.5.2-1 to 8.2.5.2-4 (PUSCH with DM-RS bundling,
  aggregation factor 4 at 15 kHz and 8 at 30 kHz, a time-domain window of as many slots,
  6 PRBs: SNR for 70 % of the maximum throughput);
* the Annex A tables "FRC parameters for FR1-NTN PUSCH performance requirements, transform
  precoding disabled" (A.3-1, A.3-3, A.3A-1);
* Annex D: Tables D.2.1.1-1 to D.2.1.1-3 (NTN-TDLA100, NTN-TDLC5) and Table D.2.2-1 (their
  200 Hz combinations).

Unlike TS 38.104, these tables mark merged antenna cells as vertical merges, so a continued
cell takes the value above it.

    python tools/extract_38108_pusch_tables.py 38108-k00.docx propagon/link/data/ts38108_pusch.json
"""
import json
import re
import sys

import docx
from docx.oxml.ns import qn
from extract_38104_pusch_tables import num, parse_frc, tables_with_captions, text

SOURCE = "3GPP TS 38.108 V20.0.0 (2025-09)"
CLAUSES = {"8.2.1": "throughput", "8.2.4": "repetition", "8.2.5": "bundling"}


def rows_of(tbl):
    """Cell texts row by row; a cell continuing a vertical merge repeats the value above it."""
    out, above = [], []
    for tr in tbl.iter(qn("w:tr")):
        row = []
        for tc in tr.findall(qn("w:tc")):
            pr = tc.find(qn("w:tcPr"))
            span, cont = 1, False
            if pr is not None:
                if pr.find(qn("w:gridSpan")) is not None:
                    span = int(pr.find(qn("w:gridSpan")).get(qn("w:val")))
                vm = pr.find(qn("w:vMerge"))
                cont = vm is not None and vm.get(qn("w:val")) != "restart"
            paras = [text(p).strip() for p in tc.iter(qn("w:p"))]
            cell = re.sub(r"\s+", " ", " ".join(x for x in paras if x)).strip()
            for _ in range(span):
                i = len(row)
                row.append(above[i] if cont and not cell and i < len(above) else cell)
        out.append(row)
        above = row
    return out


def parse_params(rows):
    """[[group, parameter, value], ...] of a test-parameter table."""
    out = []
    for r in rows[1:]:
        if r[0].upper().startswith("NOTE"):
            out.append(["note", "", r[0]])
            continue
        out.append([r[0], r[1], r[-1]])
    return out


def parse_requirements(cap, rows, n_rb, frcs):
    m = re.match(r"Table (8\.2\.(\d)\.2-\d+): Minimum requirements for PUSCH.*?Type ?([AB]),? (\d+) ?MHz "
                 r"channel bandwidth, (\d+) ?kHz SCS", cap)
    tab, clause, mapping, bw, scs = m.groups()
    kind = CLAUSES["8.2." + clause]
    hdr = rows[0]
    assert hdr[0].startswith("Number of TX") and hdr[1].startswith("Number of RX") and hdr[-1].startswith("SNR")
    target = hdr[4]
    out = []
    for r in rows[1:]:
        if r[0].upper().startswith("NOTE"):
            continue
        tx, rx, cp, cond, val, frc, pos, snr = r[:8]
        ch, corr = cond.split()
        f = [d for d in frcs[frc] if d["scs_khz"] == int(scs)]
        assert len(f) == 1, (tab, frc)
        row = {"table": tab, "clause": "8.2." + clause, "kind": kind, "mapping": mapping,
               "bandwidth_mhz": int(bw), "scs_khz": int(scs), "carrier_n_rb": n_rb[scs][bw],
               "n_tx": int(tx), "n_rx": int(rx), "cp": cp.lower(), "channel": ch, "correlation": corr.lower(),
               "frc": frc, "frc_table": f[0]["table"], "additional_position": int(pos.replace("pos", "")),
               "snr_db": num(snr)}
        if target.startswith("Fraction"):
            row["fraction"] = int(val.replace("%", "").strip())
        else:
            assert target.startswith("Target BLER"), target
            row["target_bler"] = float(re.match(r"\s*([0-9.]+)\s*%", val).group(1)) / 100
        out.append(row)
    return out


def main(src, dst):
    doc = docx.Document(src)
    frcs, pending, params, profiles, combos, notes, n_rb = {}, [], {}, {}, {}, {}, {}
    for cap, tbl in tables_with_captions(doc):
        rows = rows_of(tbl)
        if re.match(r"Table A\.3A?-\d+: FRC parameters for FR1-NTN PUSCH performance", cap) and \
                "transform precoding disabled" in cap:
            got, note = parse_frc(cap, rows)
            for name, f in got.items():
                frcs.setdefault(name, []).append(f)
            notes[next(iter(got.values()))["table"]] = note
        elif re.match(r"Table 8\.2\.[145]\.2-\d+:", cap):
            pending.append((cap, rows))
        elif re.match(r"Table: ?8\.2\.[145]\.1-1", cap):
            params["8.2." + cap.split("8.2.")[1][0]] = parse_params(rows)
        elif cap.startswith("Table 5.3.2-1:") and "FR1-NTN" in cap:
            bws = [b.replace(" MHz", "") for b in rows[0][1:]]
            for r in rows[2:]:
                n_rb[r[0]] = {b: int(v) for b, v in zip(bws, r[1:]) if v.isdigit()}
        elif re.match(r"Table D\.2\.1\.1-[23]:", cap):
            name = re.match(r"Table D\.2\.1\.1-[23]: (NTN-TDL[A-Z]\d+)", cap).group(1)
            taps = []
            for r in rows[1:]:
                taps.append({"tap": int(r[0]), "delay_ns": num(r[1]), "power_db": num(r[2]),
                             "fading": "LOS" if r[3].upper().startswith("LOS") else r[3]})
            profiles.setdefault(name, {})["taps"] = taps
        elif cap.startswith("Table D.2.1.1-1:"):
            for r in rows[1:]:
                profiles.setdefault(r[0], {}).update(
                    n_taps=int(r[1]), ds_ns=num(r[2].split()[0]), span_ns=num(r[3].split()[0]),
                    resolution_ns=num(r[4].replace("ns", "").split()[0]))
        elif cap.startswith("Table D.2.2-1:"):
            for r in rows[1:]:
                combos[r[0]] = {"profile": r[1], "max_doppler_hz": num(r[2].split()[0])}
    req = []
    for cap, rows in pending:
        req += parse_requirements(cap, rows, n_rb, frcs)
    used = sorted({(r["frc"], r["frc_table"]) for r in req})
    out = {"source": SOURCE + ": Table 5.3.2-1; clauses 8.2.1, 8.2.4, 8.2.5 (Tables 8.2.1.1-1, 8.2.1.2-1 to -4, "
                              "8.2.4.1-1, 8.2.4.2-1 to -4, 8.2.5.1-1, 8.2.5.2-1 to -4); Annex A (FR1-NTN PUSCH "
                              "FRCs, transform precoding disabled: A.3-1, A.3-3, A.3A-1); Annex D (Tables "
                              "D.2.1.1-1 to D.2.1.1-3, D.2.2-1)",
           "n_rb": n_rb, "test_parameters": params, "requirements": req,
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
            elif isinstance(v, dict) and k in ("frc", "delay_profiles", "frc_notes", "channels", "test_parameters"):
                body = ",\n  ".join(f"{json.dumps(a)}: {json.dumps(b, separators=(',', ':'))}"
                                     for a, b in v.items())
                f.write(f"{json.dumps(k)}: {{\n  {body}\n}}{end}")
            else:
                f.write(f"{json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}{end}")
        f.write("}\n")
    kinds = {}
    for r in req:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"{len(req)} requirements in {len(pending)} tables ({kinds}), {sum(map(len, frcs.values()))} FRCs "
          f"({len(used)} used), {len(profiles)} delay profiles, {len(combos)} channel combinations")


if __name__ == "__main__":
    main(*sys.argv[1:3])
