"""Compare :func:`propagon.oran.policy_problems` with an independent JSON
Schema validator (``pip install jsonschema``) on the example policies in
Annex A of ETSI TS 103 988 V9.0.0, and on many damaged copies of them.

Usage:  python tools/check_a1_policies.py <103988.pdf>  (or its text from ``pdftotext -layout``)
"""
from __future__ import annotations

import copy
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from extract_a1_schemas import document  # noqa: E402

from propagon.oran.a1 import policy_problems, policy_types  # noqa: E402


def examples(lines: list[str]) -> list[tuple[str, dict]]:
    """(headline, JSON object) of Annex A."""
    start = max(i for i, s in enumerate(lines) if s.startswith("Annex A (informative)"))
    end = max(i for i, s in enumerate(lines) if s.startswith("Annex B (informative)"))
    text, out, at = "\n".join(lines[start:end]), [], 0
    decoder = json.JSONDecoder()
    while (at := text.find("\n{", at)) >= 0:
        title = re.findall(r"^A\.[\d.]+\s+(.*)$", text[:at], re.M)[-1]
        try:
            v, at = decoder.raw_decode(text, at + 1)
            out.append((title.strip(), v))
        except json.JSONDecodeError as e:
            print(f"   {title}: not valid JSON in the document ({e})")
            at += 1
    return out


def damage(v, rng: random.Random):
    """A copy with one change somewhere."""
    v, places = copy.deepcopy(v), []

    def walk(x):
        for k in (list(x) if isinstance(x, dict) else range(len(x)) if isinstance(x, list) else ()):
            places.append((x, k))
            walk(x[k])

    walk(v)
    x, k = rng.choice(places)
    what = rng.randrange(6)
    if what == 0:
        del x[k]
    elif what == 1:
        x[k] = rng.choice([None, True, -1, 0, 1, 2.5, 300, 1e12, "", "12", "x", [], {}, [1], {"a": 1}])
    elif what == 2 and isinstance(x, dict):
        x[rng.choice(["extra", "sst", "cellId", "ueId", "qosId", "primary", "prbTotalDl"])] = x[k]
    elif what == 3 and isinstance(x[k], (int, float)):
        x[k] = rng.choice([x[k] * 1000, -x[k], x[k] + 0.5, float(x[k])])
    elif what == 4 and isinstance(x[k], str):
        x[k] = x[k][:-1] if rng.random() < 0.5 else x[k] + rng.choice(["0", "G"])
    elif isinstance(x, list):
        x.append(copy.deepcopy(x[k]))
    return v


def main(path: Path):
    from jsonschema import Draft202012Validator

    other = {k: Draft202012Validator(s) for k, s in policy_types().items()}
    for v in other.values():
        v.check_schema(v.schema)
    rng, tried, wrong, good = random.Random(1), 0, 0, 0
    for title, body in examples(document(path)[1]):
        fits = [k for k in other if not policy_problems(k, body)]
        same = fits == [k for k, v in other.items() if v.is_valid(body)]
        print(f"{'ok ' if same else 'DIFFERENT'} {title}: {', '.join(fits) or 'no complete policy'}")
        wrong += not same
        for _ in range(100):
            bad = damage(body, rng)
            if rng.random() < 0.3 and isinstance(bad, dict) and bad:
                bad = damage(bad, rng)
            for k in {*fits, rng.choice(list(other))}:                # the other validator needs 10 ms for each
                a, b = not policy_problems(k, bad), other[k].is_valid(bad)
                tried, wrong, good = tried + 1, wrong + (a != b), good + a
                if a != b and wrong < 5:
                    print("   DIFFERENT", k, a, b, json.dumps(bad)[:300])
    print(f"{tried} damaged policies, {good} of them still valid, {wrong} differences")
    return wrong


if __name__ == "__main__":
    sys.exit(bool(main(Path(sys.argv[1]))))
