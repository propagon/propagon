"""Compare the RRC codec with pycrate, an independent ASN.1 compiler. (The
E2 interface has its own check, ``tools/check_e2_codec.py``.)

    pip install pycrate
    python3 tools/check_rrc_codec.py <38331-j50.docx> [result.json]

pycrate reads the ASN.1 of TS 38.331 from the specification itself. Random
values of every type (messages and information elements, with extensions) are
encoded by both programs, the bytes have to be the same, and Propagon has to
decode them to the value it began with. About a minute.
"""
from __future__ import annotations

import json
import random
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_rrc_asn1 import MODULES, VARIABLES, asn1_text  # noqa: E402

from propagon.stack.asn1 import _flat, _pack, rrc_asn1  # noqa: E402

REPEATS = 20
ELEMENT = {255: ("procedureCode", "criticality", "value"), 65535: ("id", "criticality", "value")}


def members(t) -> list:
    return t[1] + (_flat(t[2]) if len(t) > 2 else [])


def draw(codec, t, rnd, depth=0):
    """A random value of a type; deep levels leave out most options."""
    while isinstance(t, str):
        t = codec.types[t]
    kind = t[0]
    if kind == "b":
        return rnd.random() < 0.5
    if kind == "i":
        lo, hi = (t[1], t[2]) if len(t) > 2 else (-2**31, 2**31)
        if len(t) == 2 or len(t) > 3 and rnd.random() < 0.2:             # any number, or one outside the constraint
            return rnd.choice([0, 1, -1, 127, 128, -128, -129, hi + 1, rnd.randint(lo, hi) * 3])
        return rnd.choice([lo, hi, rnd.randint(lo, hi), rnd.randint(lo, min(hi, lo + 300))])
    if kind == "r":
        return rnd.choice([0.0, 1.0, -0.5, 1e-9, 12345.678, -3e20, rnd.gauss(0, 1), float(rnd.randint(-999, 999))])
    if kind == "p":
        lo, hi = (t[1], t[2]) if len(t) > 2 else (0, 40)
        longer = len(t) > 4 and 0 < lo < hi < 500 and rnd.random() < 0.1
        n = hi + rnd.randint(1, 5) if longer else rnd.randint(lo, min(hi, lo + 40))
        return "".join(rnd.choice("ABCxyz019 .-") for _ in range(n))
    if kind == "x":
        r = rnd.choice(t[3])
        v = draw(codec, r[3], rnd, depth + 1)
        return v if len(t[3]) == 1 else {r[0]: v}
    if kind == "f":
        return {r[0]: draw(codec, r[3], rnd, depth + 1) for r in t[3][3]
                if r[4] == "mandatory" or rnd.random() < 0.5}
    if kind == "e":
        return rnd.choice([x for part in t[1:] for x in part.split()])
    if kind == "t":
        lo, hi = (t[1], t[2]) if len(t) > 2 else (0, 40)
        return "".join(rnd.choice("01") for _ in range(rnd.randint(lo, min(hi, lo + 20))))
    if kind == "o":
        if len(t) > 3 and t[3] is not None:
            return draw(codec, t[3], rnd, depth + 1)
        lo, hi = (t[1], t[2]) if len(t) == 3 else (0, rnd.choice([3, 140]))                       # 1 or 2 length octets
        return bytes(rnd.randrange(256) for _ in range(rnd.randint(lo, min(hi, lo + 200))))
    if kind == "l":
        return [draw(codec, t[3], rnd, depth + 1)
                for _ in range(rnd.randint(t[1], min(t[2], t[1] + (2 if depth < 4 else 0))))]
    if kind == "c":
        m = rnd.choice(members(t))
        return {m[0]: draw(codec, m[1], rnd, depth + 1)}
    if kind != "s":
        return None
    out, p = {}, 0.5 if depth < 3 else 0.25 if depth < 6 else 0.06
    for m in t[1]:
        if len(m) == 2 or rnd.random() < p:
            out[m[0]] = draw(codec, m[1], rnd, depth + 1)
    for g in t[2] if len(t) > 2 else []:                              # mandatory members of the groups that are there
        group = g[1] if g[0] == "[[" else [g]
        there = [m for m in group if rnd.random() < p]
        for m in group:
            if there and (m in there or (len(m) == 2 and g[0] == "[[")):
                out[m[0]] = draw(codec, m[1], rnd, depth + 1)
    return out


def translate(codec, t, v):
    """A value as pycrate writes it."""
    while isinstance(t, str):
        t = codec.types[t]
    kind = t[0]
    if kind == "t":
        return int(v, 2) if v else 0, len(v)
    if kind == "o" and not isinstance(v, bytes):
        return _pack(codec._enc(t[3], v))
    if kind == "r":
        m, d = v.as_integer_ratio()
        odd = max((m & -m).bit_length() - 1, 0)
        return m >> odd, 2, odd + 1 - d.bit_length()
    if kind == "x":
        (name, x), = v.items() if len(t[3]) > 1 else ((t[3][0][0], v),)
        row = next(r for r in t[3] if r[0] == name)
        return dict(zip(ELEMENT[t[1]], (row[1], row[2], (row[3], translate(codec, row[3], x)))))
    if kind == "f":
        rows = {r[0]: r for r in t[3][3]}
        return [dict(id=rows[k][1], criticality=rows[k][2], value=(rows[k][3], translate(codec, rows[k][3], v[k])))
                for k in sorted(v, key=list(rows).index)]
    if kind == "l":
        return [translate(codec, t[3], x) for x in v]
    if kind == "n":
        return 0
    if kind in "cs":
        types = {m[0]: m[1] for m in members(t)}
        out = {n: translate(codec, types[n], x) for n, x in v.items()}
        return out if kind == "s" else next(iter(out.items()))
    return v


def same(codec, t, a, b) -> bool:
    """Is the decoded value ``b`` the value ``a``, with the defaults filled
    in?"""
    while isinstance(t, str):
        t = codec.types[t]
    if t[0] == "l":
        return len(a) == len(b) and all(same(codec, t[3], x, y) for x, y in zip(a, b))
    if t[0] == "o" and len(t) > 3 and t[3] is not None:
        return same(codec, t[3], a, b)
    if t[0] in "xf":
        types = {r[0]: r[3] for r in (t if t[0] == "x" else t[3])[3]}
        if t[0] == "x" and len(types) == 1:
            return same(codec, *types.values(), a, b)
        return a.keys() == b.keys() and all(same(codec, types[k], a[k], b[k]) for k in a)
    if t[0] not in "cs":
        return a == b
    types = {m[0]: m for m in members(t)}
    return set(a) <= set(b) and all(same(codec, types[n][1], a[n], x) if n in a else types[n][2:3] == [2]
                                    and types[n][3] == x for n, x in b.items())


def reference(text: str, folder: str):
    """The modules, compiled by pycrate into a Python module in ``folder``:
    a function from the name of a type to its encoder."""
    from pycrate_asn1c.asnproc import PycrateGenerator, compile_text, generate_modules
    parts = []
    for name in MODULES:
        a = text.index(name + " DEFINITIONS")
        parts.append(text[a:re.compile(r"^END\b", re.M).search(text, a).end()])
    compile_text(parts)
    generate_modules(PycrateGenerator, str(Path(folder) / "rrc_reference.py"))
    sys.path.insert(0, folder)
    import rrc_reference
    found = [getattr(rrc_reference, m.replace("-", "_")) for m in MODULES]
    return lambda name: next(getattr(m, name.replace("-", "_")) for m in found if hasattr(m, name.replace("-", "_")))


def main(path, out=None, seed=1):
    t0, codec, rnd = time.time(), rrc_asn1(), random.Random(seed)
    with tempfile.TemporaryDirectory() as folder:
        find = reference(asn1_text(Path(path)), folder)
    print(f"compiled in {time.time() - t0:.0f} s")
    n = size = 0
    wrong, types = [], [t for t in codec.types if t not in VARIABLES]
    for name in types:
        there = find(name)
        for _ in range(REPEATS):
            v = draw(codec, name, rnd)
            mine = codec.encode(name, v)
            there.set_val(translate(codec, name, v))
            theirs = there.to_uper() or b"\0"                         # X.691 Clause 11.1: at least one octet
            n, size = n + 1, size + len(mine)
            if mine != theirs or not same(codec, name, v, codec.decode(name, mine)):
                wrong.append(dict(type=name, propagon=mine.hex(), pycrate=theirs.hex()))
    res = dict(types=len(types), values=n, bytes=size, differences=len(wrong), seconds=round(time.time() - t0))
    print(json.dumps(res))
    for w in wrong[:10]:
        print(w)
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
