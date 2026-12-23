"""Build propagon/stack/data/sl_tables.json: what direct links between
devices (the NR sidelink) need from the 3GPP documents.

Sources (all from https://www.3gpp.org/ftp/Specs/archive/):

* TS 23.287 V20.0.0 (23287-k00.docx): PC5 QoS identifiers, Table 5.4.4-1;
* TS 38.213 V19.6.0 (38213-j60.docx): offsets of the second-stage control
  information, Table 9.3-2; cyclic shift pairs of the feedback channel,
  Table 16.3-1;
* TS 38.214 V19.5.0 (38214-j50.docx): resource elements of the reference
  signals, Table 8.1.3.2-1; processing times of the resource choice, Tables
  8.1.4-1 and 8.1.4-2, and of the congestion control, Tables 8.1.6-1,
  8.1.6-2 and 8.2.4.3-1;
* TS 38.321 V19.5.0 (38321-j50.docx): LCID values, Table 6.2.4-1;
* TS 38.101-1 V20.1.0 (38101-1-k10_s06-06.docx): limits for the error vector
  magnitude, Table 6.4.2.1-1, and for in-band emissions, Table 6.4.2.3-1;
* TR 37.885 V15.3.0 (37885-f30.docx): traffic models of vehicles, Clause
  6.1.5; delay spread and Rice factor of links between them, Table 6.2.3-1;
* TR 38.885 V16.0.0 (38885-g00.docx, converted from .doc): packet reception
  ratios that companies simulated, Tables 11.3.1-1 to -3 and 11.3.2-1 to -3.

Usage:  python tools/extract_sl_tables.py <folder with the seven .docx> [out.json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from extract_l2_tables import blocks, five_qi, table
from extract_l3_tables import numbers, text, value

OUT = Path(__file__).resolve().parents[1] / "propagon" / "stack" / "data" / "sl_tables.json"


def column(rows, col=1):
    """Column ``col`` of the rows that begin with 0, 1, 2 and so on, up to
    the first reserved one."""
    out = []
    for r in rows:
        if r[0].strip() == str(len(out)) and r[col].strip() != "Reserved":
            out.append(value(r[col]))
    return out


def lcids(rows):
    """[first, last, meaning] per row."""
    out = []
    for r in rows[1:]:
        n = numbers(r[0])
        out.append([n[0], n[-1], " ".join(re.sub(r"\(.*?\)|as specified in TS [\d.]+ \[\d+\]", "", r[1]).split())])
    if [a for a, _, _ in out] != [0] + [b + 1 for _, b, _ in out[:-1]] or out[-1][1] != 63:
        raise ValueError("LCID table has holes")
    return out


def traffic(paras):
    """The five models of TR 37.885 Clause 6.1.5: time between two packets
    (fixed part and mean of the random part, ms), packet sizes (bytes) with
    their probabilities or as a repeating pattern, latency (ms)."""
    i = next(k for k, p in enumerate(paras) if p.startswith("6.1.5") and p.endswith("Traffic model"))
    j = next(k for k in range(i, len(paras)) if paras[k].startswith("6.1.6"))
    out, kind, row = {}, None, None
    for p in (q.lstrip("-") for q in paras[i:j]):
        if p in ("Periodic traffic", "Aperiodic traffic"):
            kind = p.split()[0].lower()
        elif m := re.match(r"Model (\d) \((\w+) traffic intensity\)", p):
            row = out[f"{kind} {m.group(1)}"] = dict(intensity=m.group(2))
        elif p.startswith("Inter-packet arrival time:"):
            n = numbers(p)
            row.update(interval_ms=n[0], random_ms=n[1] if "exponential" in p else 0)
        elif p.startswith("Packet size: Pattern"):
            row.update(sizes=numbers(p), pattern=True)
        elif p.startswith("Packet size: Uniformly"):
            lo, hi, step = numbers(p)
            row["sizes"] = list(range(lo, hi + 1, step))
        elif p.startswith("Packet size:"):
            n = re.findall(r"(\d+) bytes with probability of (0\.\d+)", p)
            row.update(sizes=[int(a) for a, _ in n], share=[float(b) for _, b in n])
        elif p.startswith("Latency requirement:"):
            row["latency_ms"] = numbers(p)[0]
    if len(out) != 5 or any("latency_ms" not in r or "sizes" not in r for r in out.values()):
        raise ValueError("traffic models")
    return out


def fading(rows):
    """Table 6.2.3-1 by scenario and state: ``lg_ds``: [a, b] of the mean
    a lg(1 + fc / GHz) + b of lg(delay spread / s) and ``lg_ds_std``;
    ``k_db`` and ``k_std``: Rice factor, None without a line of sight."""
    names = [f"{'urban' if i < 3 else 'highway'} {c}" for i, c in enumerate(rows[1][1:])]
    i = next(k for k, r in enumerate(rows) if r[0].startswith("Delay spread"))
    j = next(k for k, r in enumerate(rows) if r[0].startswith("K-factor"))

    def mean(c):
        m = re.fullmatch(r"(?:(-?[\d.]+) ?log10\(1\+ fc\) ?[–-] ?([\d.]+))|(-?[\d.]+)", c)
        return [0, float(m.group(3))] if m.group(3) else [float(m.group(1)), -float(m.group(2))]

    def number(c):
        return None if c == "N/A" else float(c)

    out = {}
    for n, name in enumerate(names):
        out[name] = dict(lg_ds=mean(rows[i][2 + n]), lg_ds_std=float(rows[i + 1][2 + n]),
                         k_db=number(rows[j][2 + n]), k_std=number(rows[j + 1][2 + n]))
    if list(out) != ["urban LOS", "urban NLOS", "urban NLOSv", "highway LOS", "highway NLOSv"]:
        raise ValueError("fading parameters")
    return out


def study(tables):
    """Rows of the packet reception ratios: [mode, cast, source, note,
    subcarrier spacing in kHz, highway periodic, highway aperiodic, urban
    periodic, urban aperiodic]; None where a source gives no value."""
    out = []
    for mode in (1, 2):
        for n, cast in enumerate(("unicast", "groupcast", "broadcast"), 1):
            source = note = None
            for r in table(tables, f"Table 11.3.{mode}-{n}:")[2:]:
                r = [c.strip() for c in r]
                source, note = int(numbers(r[0])[0]) if r[0] else source, r[1] or note
                v = [None if c == "-" else float(c) for c in r[-4:]]
                out.append([mode, cast, source, note, int(r[-5]), *v])
    return out


def main():
    src = Path(sys.argv[1])
    find = lambda k: next(iter(sorted(src.glob(k + "*.docx"))))  # noqa: E731
    t287, _ = blocks(find("23287"), text)
    t213, _ = blocks(find("38213"), text)
    t214, _ = blocks(find("38214"), text)
    t321, _ = blocks(find("38321"), text)
    t101, _ = blocks(find("38101-1"), text)
    t885, _ = blocks(find("38885"), text)
    t37, p37 = blocks(find("37885"), text)
    shifts = table(t213, "Table 16.3-1:")[2:]
    limits = table(t101, "Table 6.4.2.3-1:")
    data = dict(
        sources=dict(pqi="TS 23.287 V20.0.0 Table 5.4.4-1", beta_offset="TS 38.213 V19.6.0 Table 9.3-2",
                     shift_pairs="TS 38.213 V19.6.0 Table 16.3-1", dmrs_re="TS 38.214 V19.5.0 Table 8.1.3.2-1",
                     t_proc0="TS 38.214 V19.5.0 Table 8.1.4-1", t_proc1="TS 38.214 V19.5.0 Table 8.1.4-2",
                     congestion_slots="TS 38.214 V19.5.0 Tables 8.1.6-1, 8.1.6-2 and 8.2.4.3-1",
                     lcid="TS 38.321 V19.5.0 Table 6.2.4-1",
                     evm_percent="TS 38.101-1 V20.1.0 Table 6.4.2.1-1",
                     image_db="TS 38.101-1 V20.1.0 Table 6.4.2.3-1, output power above 10 dBm",
                     traffic="TR 37.885 V15.3.0 Clause 6.1.5", fading="TR 37.885 V15.3.0 Table 6.2.3-1",
                     study="TR 38.885 V16.0.0 Tables 11.3.1-1 to -3 and 11.3.2-1 to -3"),
        pqi=five_qi(table(t287, "Table 5.4.4-1:")),
        beta_offset=column(table(t213, "Table 9.3-2:")),
        shift_pairs={r[0]: [int(c) for c in r[1:] if c != "-"] for r in shifts},
        dmrs_re={r[0].strip("{} ").replace(" ", ""): int(r[1]) for r in table(t214, "Table 8.1.3.2-1:")[1:]},
        t_proc0=column(table(t214, "Table 8.1.4-1:")), t_proc1=column(table(t214, "Table 8.1.4-2:")),
        congestion_slots=[column(table(t214, f"Table {n}:")) for n in ("8.1.6-1", "8.1.6-2", "8.2.4.3-1")],
        lcid=lcids(table(t321, "Table 6.2.4-1:")),
        evm_percent={r[0].replace(" ", ""): value(r[2]) for r in table(t101, "Table 6.4.2.1-1:")[1:]},
        image_db=value(next(r for r in limits if r[0] == "IQ Image")[2]),
        traffic=traffic(p37), fading=fading(table(t37, "Table 6.2.3-1:")),
        study_columns=["mode", "cast", "source", "note", "scs_khz", "highway periodic", "highway aperiodic",
                       "urban periodic", "urban aperiodic"],
        study=study(t885))
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{out}: {out.stat().st_size / 1e3:.0f} kB, {len(data['study'])} rows of the study")


if __name__ == "__main__":
    main()
