"""Extract the link-adaptation and HARQ tables of 3GPP TS 38.214, 38.212 and 38.213 into
propagon/link/data/link_adaptation.json.

Sources (Word files from https://www.3gpp.org/ftp/Specs/archive/38_series/):

* TS 38.214 V19.5.0 (38214-j50.docx)
  - Table 5.2.2.1-1      sub-band differential CQI value -> offset level
  - Tables 5.2.2.1-2..-5 the four 4-bit CQI tables (cqi-Table 'table1' .. 'table4-r17')
  - Clause 5.2.2.1       the transport block error probability each CQI table targets
  - Clause 5.2.2.5       the CSI reference resource (n_CSI_ref of periodic CSI) and the UE
                         assumptions for CQI (control symbols, PDSCH + DM-RS symbols, RV, PRG)
  - Table 5.1.2.1-2      redundancy version of the n-th transmission occasion
  - Tables 5.3-1, 5.3-2  PDSCH processing time N1 (capability 1 and 2)
* TS 38.212 V19.4.0 (38212-j40.docx), Clause 7.3.1.2.2: DCI format 1_1 field widths (MCS, new
  data indicator, redundancy version, HARQ process number)
* TS 38.213 V19.5.0 (38213-j50.docx), Clause 9.2.3: the HARQ-ACK slot timing values K1 of
  DCI format 1_0
* TS 38.331 V19.4.0 (38331-j40.docx): the periodicities of CSI-ReportPeriodicityAndOffset and
  the range of dl-DataToUL-ACK (the K1 values of DCI format 1_1)

    python tools/extract_adaptation_tables.py 38214-j50.docx 38212-j40.docx 38213-j50.docx \
        38331-j40.docx propagon/link/data/link_adaptation.json
"""
import json
import re
import sys

import docx
from docx.oxml.ns import qn

MATH_T = "{http://schemas.openxmlformats.org/officeDocument/2006/math}t"
QM = {"QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8, "1024QAM": 10}


def _txt(el):
    parts = [" " if t.tag == qn("w:tab") else (t.text or "") for t in el.iter() if t.tag in (qn("w:t"), MATH_T, qn("w:tab"))]
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _body(path):
    """Paragraph texts and tables of a docx in document order: [("p", text) | ("t", rows)]."""
    out = []
    for el in docx.Document(path).element.body.iterchildren():
        if el.tag == qn("w:p"):
            out.append(("p", _txt(el)))
        elif el.tag == qn("w:tbl"):
            out.append(("t", [[_txt(tc) for tc in tr.findall(qn("w:tc"))] for tr in el.iter(qn("w:tr"))]))
    return out


def _tables(body, wanted):
    """The first table after each caption 'Table <id>:'."""
    out, last = {}, None
    for kind, x in body:
        if kind == "p":
            m = re.match(r"Table (\d[\d.]*-\d+):", x)
            last = m.group(1) if m else (last if not x else None)
        elif last:
            if last in wanted and last not in out:
                out[last] = x
            last = None
    missing = [w for w in wanted if w not in out]
    assert not missing, missing
    return out


def _heading(key, start):
    """``key`` (a paragraph without spaces) is the heading ``start``, not its table-of-contents
    entry (which ends with the page number)."""
    return key.startswith(start) and not re.search(r"\d$", key[len(start):])


def _clause(body, start, end):
    on, out = False, []
    for kind, x in body:
        if kind != "p":
            continue
        key = x.replace(" ", "")
        if not on and _heading(key, start):
            on = True
        elif on and _heading(key, end):
            break
        if on:
            out.append(x)
    assert out, start
    return out


def cqi(body):
    t = _tables(body, ["5.2.2.1-1", "5.2.2.1-2", "5.2.2.1-3", "5.2.2.1-4", "5.2.2.1-5"])
    tabs = {}
    for name, cap in (("table1", "5.2.2.1-2"), ("table2", "5.2.2.1-3"), ("table3", "5.2.2.1-4"),
                      ("table4", "5.2.2.1-5")):
        rows = t[cap]
        assert rows[0][:4] == ["CQI index", "modulation", "code rate x 1024", "efficiency"], rows[0]
        out = []
        for r in rows[1:]:
            i = int(r[0])
            if r[1] == "out of range":
                out.append([i, None, None, None])
                continue
            out.append([i, QM[r[1].replace(" ", "")], int(r[2]), float(r[3])])
        assert [r[0] for r in out] == list(range(16)), cap
        for i, qm, rate, eff in out[1:]:        # efficiency = Qm * rate / 1024 to the 4 decimals given
            assert abs(qm * rate / 1024 - eff) < 6e-4, (cap, i)
        tabs[name] = out
    off = t["5.2.2.1-1"]
    assert off[0] == ["Sub-band differential CQI value", "Offset level"], off[0]
    sb = {int(a): b.replace(" ", "").replace("≥", ">=").replace("≤", "<=") for a, b in off[1:]}
    assert sb == {0: "0", 1: "1", 2: ">=2", 3: "<=-1"}, sb
    # transport block error probability per cqi-Table (Clause 5.2.2.1)
    txt = " ".join(_clause(body, "5.2.2.1Channelqualityindicator", "5.2.2.1.1"))
    target = {}
    for m in re.finditer(r"- (0\.\d+), if the higher layer parameter cqi-Table(.*?)(?=- 0\.\d+, if|If the higher)", txt):
        for name in re.findall(r"'(table\d)(?:-r17)?'", m.group(2)):
            target[name] = float(m.group(1))
    assert target == {"table1": 0.1, "table2": 0.1, "table4": 0.1, "table3": 1e-5}, target
    return tabs, [sb[k] for k in range(4)], target


def csi_reference(body):
    txt = " ".join(_clause(body, "5.2.2.5CSIreferenceresourcedefinition", "5.2.2.5.1a"))
    ctrl = int(re.search(r"The first (\d+) OFDM symbols are occupied by control signaling", txt).group(1))
    sym = int(re.search(r"The number of PDSCH and DM-RS symbols is equal to (\d+)", txt).group(1))
    prg = int(re.search(r"Assume PRB bundling size of (\d+) PRBs", txt).group(1))
    rv = int(re.search(r"Redundancy Version (\d)", txt).group(1))
    assert "Assume the PDSCH symbols are not containing DM-RS" in txt
    assert "Assume no REs allocated for NZP CSI-RS and ZP CSI-RS" in txt
    m = re.search(r"single CSI-RS/SSB resource is configured for channel measurement nCSI_ref is the smallest "
                  r"value greater than or equal to (\d+)⋅2µDL", txt)
    return {"control_symbols": ctrl, "pdsch_dmrs_symbols": sym, "dmrs_symbols_carry_pdsch": False,
            "prb_bundling": prg, "rv": rv, "n_csi_ref_periodic_slots_mu0": int(m.group(1))}


def harq(body):
    t = _tables(body, ["5.1.2.1-2", "5.3-1", "5.3-2"])
    rv = t["5.1.2.1-2"]
    assert rv[1][1:] == ["n mod 4 = 0", "n mod 4 = 1", "n mod 4 = 2", "n mod 4 = 3"], rv[1]
    rv_tab = {int(r[0]): [int(x) for x in r[1:]] for r in rv[2:]}
    assert rv_tab[0] == [0, 2, 3, 1], rv_tab
    n1 = t["5.3-1"]
    cap1 = {}
    for r in n1[2:]:
        mu = int(r[0])
        cap1[mu] = [int(r[1]), None if r[2].startswith("N1,0") else int(r[2])]
    assert cap1[1] == [10, 13] and cap1[0] == [8, None], cap1
    cap2 = {}
    for r in t["5.3-2"][2:]:
        cap2[int(r[0])] = float(r[1].split()[0])
    assert cap2 == {0: 3.0, 1: 4.5, 2: 9.0}, cap2
    txt = " ".join(_clause(body, "5.3UEPDSCHprocessingproceduretime", "5.3.1"))
    m = re.search(r"l1=12 then N1,0=(\d+) in Table 5.3-1, otherwise N1,0=(\d+)", txt)
    return {"rv_table": {str(k): v for k, v in rv_tab.items()},
            "n1_cap1": {str(k): v for k, v in cap1.items()}, "n1_0": {"l1_12": int(m.group(1)), "else": int(m.group(2))},
            "n1_cap2": {str(k): v for k, v in cap2.items()}}


def dci_1_1(body):
    txt = " ".join(_clause(body, "7.3.1.2.2Format1_1", "7.3.1.2.3"))
    mcs = int(re.search(r"For transport block 1: - Modulation and coding scheme - (\d) bits", txt).group(1))
    ndi = int(re.search(r"New data indicator - (\d) bit", txt).group(1))
    m = re.search(r"HARQ process number - (\d) bits if higher layer parameter harq-ProcessNumberSizeDCI-1-1 "
                  r"or harq-ProcessNumberSizeDCI-1-1-Ext is configured; otherwise (\d) bits", txt)
    return {"mcs_bits": mcs, "ndi_bits": ndi, "harq_process_bits": int(m.group(2)),
            "harq_process_bits_ext": int(m.group(1))}


def k1(body):
    for kind, x in body:
        if kind == "p" and x.startswith("For DCI format 1_0, the PDSCH-to-HARQ_feedback timing indicator field"):
            sets = re.findall(r"\{([\d, ]+)\}", x)
            return [int(v) for v in sets[0].split(",")]
    raise AssertionError("K1 of DCI format 1_0 not found")


def rrc(path):
    """CSI-ReportPeriodicityAndOffset choices (slots) and the dl-DataToUL-ACK list of TS 38.331."""
    paras = [p.text for p in docx.Document(path).paragraphs]
    i = next(k for k, t in enumerate(paras) if t.startswith("CSI-ReportPeriodicityAndOffset ::="))
    periods = []
    for t in paras[i + 1:]:
        if t.strip() == "}":
            break
        m = re.match(r"\s*slots(\d+)\s+INTEGER\s*\(0\.\.(\d+)\)", t)
        assert m and int(m.group(2)) == int(m.group(1)) - 1, t
        periods.append(int(m.group(1)))
    assert periods == [4, 5, 8, 10, 16, 20, 40, 80, 160, 320], periods
    k1 = None
    for t in paras:
        m = re.match(r"\s*dl-DataToUL-ACK\s+SEQUENCE \(SIZE \(1\.\.(\d+)\)\) OF INTEGER \((\d+)\.\.(\d+)\)", t)
        if m:
            k1 = {"max_entries": int(m.group(1)), "min": int(m.group(2)), "max": int(m.group(3))}
            break
    assert k1 == {"max_entries": 8, "min": 0, "max": 15}, k1
    return {"csi_report_periods_slots": periods, "dl_data_to_ul_ack": k1}


def main(p214, p212, p213, p331, out):
    b214, b212, b213 = _body(p214), _body(p212), _body(p213)
    tabs, sb, target = cqi(b214)
    data = {
        "source": {"ts38214": "3GPP TS 38.214 V19.5.0 Tables 5.2.2.1-1 to 5.2.2.1-5, 5.1.2.1-2, 5.3-1, 5.3-2; "
                              "Clauses 5.2.2.1, 5.2.2.5",
                   "ts38212": "3GPP TS 38.212 V19.4.0 Clause 7.3.1.2.2 (DCI format 1_1)",
                   "ts38213": "3GPP TS 38.213 V19.5.0 Clause 9.2.3 (K1 of DCI format 1_0)",
                   "ts38331": "3GPP TS 38.331 V19.4.0 CSI-ReportPeriodicityAndOffset, PUCCH-Config dl-DataToUL-ACK"},
        "cqi": tabs, "cqi_bler_target": target, "subband_offset": sb,
        "csi_reference": csi_reference(b214), "harq": harq(b214), "dci_1_1": dci_1_1(b212),
        "k1_dci_1_0": k1(b213), "rrc": rrc(p331),
    }
    with open(out, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:6])
