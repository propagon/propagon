"""Compare the RRC codec with pycrate, an independent ASN.1 compiler.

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
        return rnd.choice([t[1], t[2], rnd.randint(t[1], t[2])])
    if kind == "e":
        return rnd.choice([x for part in t[1:] for x in part.split()])
    if kind == "t":
        return "".join(rnd.choice("01") for _ in range(rnd.randint(t[1], min(t[2], t[1] + 20))))
    if kind == "o":
        if len(t) > 3:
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
    if t[0] == "o" and len(t) > 3:
        return same(codec, t[3], a, b)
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
