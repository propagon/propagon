"""Compare Propagon's codec for the O-RAN E2 interface with pycrate and
asn1tools, two independent ASN.1 compilers.

    pip install pycrate asn1tools
    python3 tools/check_e2_codec.py <104039.pdf> <104040.pdf> <104300.pdf> [result.json]

Both read the ASN.1 of the ETSI specifications (see
``tools/extract_e2_asn1.py``) and of Propagon's own control model
(``propagon/oran/data/propagon_control.asn``) themselves. Random values of
every type of E2AP, of the E2SM common elements, of E2SM-KPM and of the
control model, with extensions and values outside of extensible constraints,
are encoded in the aligned packed encoding rules, and Propagon has to decode
them to the value it began with. The bytes
have to be the same as pycrate's. Where pycrate adds an octet of padding that
X.691 does not have (before extension additions and after empty strings), it
has to read the value from Propagon's bytes, or asn1tools has to give the same
bytes; asn1tools in turn leaves out the octet of a NULL among the additions of
a CHOICE. pycrate's own copy of E2AP is a check on the text that the
extraction tool made from the PDF. A few seconds.
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_rrc_codec import draw, same, translate  # noqa: E402
from extract_e2_asn1 import asn1_text  # noqa: E402

from propagon.oran.control import control_asn1  # noqa: E402
from propagon.oran.messages import e2ap_asn1, e2sm_asn1  # noqa: E402

REPEATS = 40
FORMAT255 = ("actionDefinition-Format255", "indicationMessage-Format255")


def compiled(name: str, texts: list[str], folder: str):
    """The modules in ``texts``, compiled by pycrate."""
    from pycrate_asn1c.asnproc import PycrateGenerator, compile_text, generate_modules
    from pycrate_asn1c.glob import GLOBAL
    GLOBAL.clear()
    compile_text(texts)
    generate_modules(PycrateGenerator, str(Path(folder) / f"{name}.py"))
    sys.path.insert(0, folder)
    return __import__(name)


def find(module, name: str):
    """A type of a compiled module (pycrate writes ``-`` as ``_``)."""
    for c in vars(module).values():
        if isinstance(c, type) and hasattr(c, "_name_") and hasattr(c, name.replace("-", "_")):
            return getattr(c, name.replace("-", "_"))
    return None


def tools_value(codec, t, v):
    """A value as asn1tools writes it."""
    while isinstance(t, str):
        t = codec.types[t]
    kind = t[0]
    if kind == "t":
        n = len(v)
        return (int(v.ljust(-(-n // 8) * 8, "0"), 2).to_bytes(-(-n // 8), "big") if n else b"", n)
    if kind == "l":
        return [tools_value(codec, t[3], x) for x in v]
    if kind in "sc":
        types = {m[0]: m[1] for part in t[1:] for m in part}
        out = {k: tools_value(codec, types[k], x) for k, x in v.items()}
        return out if kind == "s" else next(iter(out.items()))
    return v


def nested(v, inside=()) -> bool:
    """Whether a report of several jobs contains another one: the notation
    allows it, pycrate cannot encode a type inside itself."""
    if isinstance(v, dict):
        return any(k in inside or nested(x, (*inside, k) if "-Format255" in k else inside) for k, x in v.items())
    return isinstance(v, list) and any(nested(x, inside) for x in v)


def reads(there, data: bytes, value) -> bool:
    """Whether pycrate finds ``value`` in ``data``."""
    try:
        there.from_aper(data)
    except Exception:                                                 # noqa: BLE001 - whatever it cannot read
        return False
    return there.get_val() == value


def main(e2ap, common, kpm, out=None, seed=1):
    t0, rnd = time.time(), random.Random(seed)
    texts = [asn1_text(Path(p)) for p in (e2ap, common, kpm)]
    texts.append((Path(__file__).resolve().parents[1] / "propagon/oran/data/propagon_control.asn").read_text())
    res, wrong = {}, []
    with tempfile.TemporaryDirectory() as folder:
        for part, codec, sources in (("e2ap", e2ap_asn1(), texts[:1]), ("e2sm", e2sm_asn1(), texts[1:3]),
                                     ("control", control_asn1(), texts[1:2] + texts[3:])):
            ref = compiled(f"{part}_reference", sources, folder)
            shipped = __import__("pycrate_asn1dir.E2AP", fromlist=["E2AP"]) if part == "e2ap" else None
            second = None
            if part != "e2ap":                                        # asn1tools knows no table constraints (E2AP)
                import asn1tools
                second = asn1tools.compile_string("\n".join(sources), "per")
            n = dict(types=len(codec.types), values=0, bytes=0, same_as_pycrate=0, read_by_pycrate=0,
                     same_as_asn1tools=0, neither=0)
            for name in codec.types:
                there, own = find(ref, name), find(shipped, name) if shipped else None
                for _ in range(REPEATS):
                    v = draw(codec, name, rnd)
                    while nested(v, FORMAT255 if "MultiReport" in name or "Format255" in name else ()):
                        v = draw(codec, name, rnd)
                    mine, theirs, other = codec.encode(name, v), translate(codec, name, v), None
                    n["values"], n["bytes"] = n["values"] + 1, n["bytes"] + len(mine)
                    there.set_val(theirs)
                    first = there.to_aper() or b"\0"                   # X.691 Clause 11.1: at least one octet
                    if second is not None and name in second.types:
                        try:
                            other = second.encode(name, tools_value(codec, name, v)) or b"\0"
                        except NotImplementedError:                   # sizes with an extension marker
                            pass
                    n["same_as_asn1tools"] += mine == other
                    if mine == first:
                        n["same_as_pycrate"] += 1
                    elif reads(there, mine, theirs):
                        n["read_by_pycrate"] += 1
                    elif mine != other:
                        n["neither"] += 1
                        wrong.append(dict(type=name, propagon=mine.hex(), pycrate=first.hex(),
                                          asn1tools=other and other.hex()))
                    if not same(codec, name, v, codec.decode(name, mine)):
                        wrong.append(dict(type=name, propagon=mine.hex(), value=repr(v)[:300]))
                    if own is not None:
                        own.from_aper(mine)
                        if own.to_aper() != mine:
                            wrong.append(dict(type=name, propagon=mine.hex(), own_copy=own.to_aper().hex()))
            res[part] = n
            print(part, json.dumps(n), f"{time.time() - t0:.0f} s")
    res["differences"] = len(wrong)
    print(json.dumps(res))
    for w in wrong[:10]:
        print(w)
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
