"""Extract the land-mobile-satellite parameters into propagon/data/p681_lms.json.

Source: Recommendation ITU-R P.681-11 (08/2019), Annex 2 (two-state model of
Annex 1 Section 6).
https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.681-11-201908-I!!PDF-E.pdf

Usage: pdftotext -layout R-REC-P.681-11.pdf p681.txt
       python tools/extract_p681_tables.py p681.txt
"""
import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "propagon" / "data" / "p681_lms.json"
NAMES = {"wooded": "rural-wooded", "rural wooded": "rural-wooded"}


def nums(s):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]


def main(src):
    t = Path(src).read_text().replace("–", "-").replace("−", "-")
    t = t[t.index("Frequencies between 1.5 and 3 GHz\n"):]
    head = list(re.finditer(r"(\d[\d.]*) ?GHz ?/ ?([\w ]+?) ?/ ?(\d+) degrees", t))
    rows = []
    for k, m in enumerate(head):
        block = t[m.end(): head[k + 1].start() if k + 1 < len(head) else len(t)].splitlines()
        i0 = next(i for i, l in enumerate(block) if "GOOD" in l and "BAD" in l)
        data = []
        for l in block[i0 + 1:]:
            if not l.strip() or "Rec. ITU" in l:
                continue
            # the label is one of the seven parameter names; the numbers follow it
            lab = re.match(r"\s*(µ ?G,B,? ?.?G,B|durminG,B|.{1,3}𝑀.*?(?:𝐺𝐵|GB)\s*,.*?(?:𝐺𝐵|GB)|"
                           r"h1G,B, h2G,B|g1G,B, g2G,B|LcorrG,B|f1.?MA ?\+ ?f2|\[pB,min , pB,max\])", l)
            if lab:
                data.append(nums(l[lab.end():]))
            if len(data) == 8:
                break
        assert [len(d) for d in data] == [4, 2, 4, 4, 4, 2, 2, 2], (m.group(0), data)
        d = data
        env = m.group(2).strip().lower()
        rows.append(dict(
            fc_ghz=float(m.group(1)), environment=NAMES.get(env, env), elevation=int(m.group(3)),
            good=dict(mu=d[0][0], sigma=d[0][1], dur_min=d[1][0], mu_ma=d[2][0], sigma_ma=d[2][1],
                      h1=d[3][0], h2=d[3][1], g1=d[4][0], g2=d[4][1], l_corr=d[5][0]),
            bad=dict(mu=d[0][2], sigma=d[0][3], dur_min=d[1][1], mu_ma=d[2][2], sigma_ma=d[2][3],
                     h1=d[3][2], h2=d[3][3], g1=d[4][2], g2=d[4][3], l_corr=d[5][1]),
            f1=d[6][0], f2=d[6][1], pb_min=d[7][0], pb_max=d[7][1]))
    assert len(rows) == 54, len(rows)
    OUT.write_text(json.dumps({"source": "Recommendation ITU-R P.681-11 (08/2019), Annex 2",
                               "tables": rows}, indent=0))


if __name__ == "__main__":
    main(sys.argv[1])
