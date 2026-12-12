"""Count the QuaDRiGa-parity checklist (docs/quadriga-parity.md).

Updates the summary table in the checklist and writes docs/quadriga-parity.json
(totals per section) for the website.  Run:  python tools/parity_status.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "quadriga-parity.md"
MARKS = ("✅", "◐", "✗")


def count(text: str):
    sections = []
    for block in re.split(r"\n## ", text)[1:]:
        title = block.split("\n")[0].strip()
        if not re.match(r"\d+\.", title) or title.split(".")[0] in ("0", "16", "17"):
            continue
        c = [0, 0, 0]
        items = []
        for line in block.split("\n"):
            if not line.startswith("|") or line.startswith("|---") or "Propagon-only" in line:
                continue
            cells = [x.strip() for x in line.strip("|").split("|")]
            for j, cell in enumerate(cells[1:], 1):
                hit = [i for i, m in enumerate(MARKS) if cell.startswith(m)]
                if hit:
                    c[hit[0]] += 1
                    items.append({"feature": cells[0],
                                  "status": ("present", "partial", "missing")[hit[0]],
                                  "note": " | ".join(cells[j + 1:]) or cell[1:].strip()})
                    break
        sections.append({"section": title, "present": c[0], "partial": c[1], "missing": c[2],
                         "total": sum(c), "items": items})
    tot = {k: sum(s[k] for s in sections) for k in ("present", "partial", "missing", "total")}
    tot["score"] = round(100 * (tot["present"] + 0.5 * tot["partial"]) / max(tot["total"], 1), 1)
    return sections, tot


def table(sections, tot):
    rows = ["| Area | Items | ✅ | ◐ | ✗ |", "|---|---|---|---|---|"]
    for s in sections:
        rows.append(f"| {s['section']} | {s['total']} | {s['present']} | {s['partial']} | "
                    f"{s['missing']} |")
    pc = {k: round(100 * tot[k] / tot["total"]) for k in ("present", "partial", "missing")}
    rows.append(f"| **Total** | **{tot['total']}** | **{tot['present']} ({pc['present']}%)** | "
                f"**{tot['partial']} ({pc['partial']}%)** | **{tot['missing']} ({pc['missing']}%)** |")
    return "\n".join(rows)


def main():
    text = DOC.read_text()
    sections, tot = count(text)
    start = text.index("| Area | Items |")
    end = text.index("\n\n", start)
    text = text[:start] + table(sections, tot) + text[end:]
    DOC.write_text(text)
    out = {"reference": "QuaDRiGa v2.8.1", "sections": sections, "total": tot}
    DOC.with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(tot))


if __name__ == "__main__":
    main()
