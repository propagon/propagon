"""Extract the NOMA link-level results and spreading sequences of 3GPP TR 38.812 for Propagon Link.

Source: TR 38.812 V16.0.0 (38812-g00.docx from
https://www.3gpp.org/ftp/Specs/archive/38_series/38.812/38812-g00.zip):

* the spreadsheet embedded in clause 8.2.1 ("Case (n)" sheets): BLER against SNR per company, blocks for the
  first and second number of users, ideal channel estimation on the left half (columns before the second
  "SNR (dB)" heading) and realistic estimation on the right half. Kept: cases 1 to 5, ideal estimation;
* Tables A.4.1-1 to -4 (WBE sequences) and A.4.3-3 (MUSA pool, spreading factor 4).

    python tools/extract_38812_noma.py 38812-g00.docx propagon/link/data/ts38812_noma.json
"""
import io
import json
import re
import sys
import zipfile
from xml.etree import ElementTree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
X = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def column(ref):
    n = 0
    for ch in re.sub(r"\d", "", ref):
        n = n * 26 + ord(ch) - 64
    return n


class Workbook:
    def __init__(self, blob):
        self.z = zipfile.ZipFile(io.BytesIO(blob))
        self.strings = ["".join(t.text or "" for t in s.iter(X + "t"))
                        for s in ElementTree.fromstring(self.z.read("xl/sharedStrings.xml"))]
        rel = {r.get("Id"): r.get("Target") for r in ElementTree.fromstring(self.z.read("xl/_rels/workbook.xml.rels"))}
        self.sheets = {s.get("name"): "xl/" + rel[s.get(REL)]
                       for s in ElementTree.fromstring(self.z.read("xl/workbook.xml")).iter(X + "sheet")}

    def cells(self, name):
        out = {}
        for c in ElementTree.fromstring(self.z.read(self.sheets[name])).iter(X + "c"):
            v = c.find(X + "v")
            if v is not None:
                r = int(re.sub(r"\D", "", c.get("r")))
                out[r, column(c.get("r"))] = self.strings[int(v.text)] if c.get("t") == "s" else v.text
        return out


def number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def curves(cells, head):
    """The ideal-estimation curves of the block whose "Source" row is ``head``."""
    split = sorted(c for (r, c), v in cells.items() if r == head + 1 and "SNR (dB)" in str(v))[1]
    out = {}
    for c in range(2, split):
        name = " ".join(str(cells.get((head, c), "")).split())
        pts = [(number(cells.get((r, 1))), number(cells.get((r, c)))) for r in range(head + 2, head + 34)]
        pts = [(s, b) for s, b in pts if s is not None and b is not None and b > 0]
        if name and len(pts) >= 2:
            name = re.sub(r"\s*/\s*", " / ", name)
            while name in out:
                name += " (2)"
            out[name] = [[s for s, _ in pts], [round(b, 6) for _, b in pts]]
    return out


def tables(doc):
    for t in doc.iter(W + "tbl"):
        yield [["".join(x.text or "" for x in c.iter(W + "t")).strip() for c in row.iter(W + "tc")]
               for row in t.iter(W + "tr")]


def main(src, dst):
    z = zipfile.ZipFile(src)
    book = Workbook(z.read("word/embeddings/Microsoft_Excel_Worksheet.xlsx"))
    models = {"TDL-A 30ns": ("A", 30e-9), "TDL-C 300ns": ("C", 300e-9)}
    cont = book.cells("Content")
    cases = []
    for r in range(1, 60):
        n = number(cont.get((r, 2)))
        if n is None or not 1 <= n <= 5 or cont.get((r, 3)) != "mMTC":
            continue
        cells = book.cells(f"Case ({int(n)})")
        users = [int(v) for v in re.findall(r"\d+", cont[r, 11])][:2]
        heads = sorted(rr for (rr, c), v in cells.items() if c == 1 and str(v).strip() == "Source")[:2]
        m, ds = models[cont[r, 9].strip()]
        cases.append({"number": int(n), "scenario": "mMTC", "fc": 700e6, "n_rx": int(cont[r, 5]), "model": m,
                      "delay_spread": ds, "tbs": 8 * int(cont[r, 10]), "n_users": users, "n_prb": 6,
                      "curves": {str(u): curves(cells, h) for u, h in zip(users, heads)}})
    wbe, musa = {}, {}
    doc = ElementTree.fromstring(z.read("word/document.xml"))
    for t in tables(doc):
        flat = " ".join(" ".join(r) for r in t)
        if "Sequence Sample #" in flat:
            seqs, sf = {}, 0
            for row in t:
                if "Sequence #" in row:
                    ids = [int(v) for v in row[row.index("Sequence #") + 1:] if v]
                    continue
                vals = [re.sub(r"\s", "", v) for v in row if re.search(r"\di$", v.replace(" ", ""))]
                for i, v in zip(ids, vals):
                    a, b = re.fullmatch(r"(-?[\d.]+)([+-][\d.]+)i", v).groups()
                    seqs.setdefault(i, []).append([float(a), float(b)])
            sf = len(seqs[1])
            wbe[f"{sf}x{len(seqs)}"] = [seqs[i] for i in sorted(seqs)]
        elif t and t[0][:5] == ["No.", "c1", "c2", "c3", "c4"] and len(t[0]) == 10:
            val = {"1": [1, 0], "-1": [-1, 0], "j": [0, 1], "-j": [0, -1]}
            for row in t[1:]:
                for o in (0, 5):
                    musa[int(row[o])] = [val[v.replace("−", "-")] for v in row[o + 1:o + 5]]
    assert sorted(wbe) == ["4x12", "4x8", "6x12", "6x18"] and len(musa) == 64 and len(cases) == 5
    out = {"source": "3GPP TR 38.812 V16.0.0 (2018-12), Tables A.4.1-1 to -4 and A.4.3-3, and the spreadsheet of clause 8.2.1",
           "sequences": {"wbe": wbe, "musa4": [musa[i] for i in sorted(musa)]}, "cases": cases}
    with open(dst, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    for c in cases:
        print(c["number"], c["model"], c["tbs"], {u: len(v) for u, v in c["curves"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:3])
