"""Build propagon/stack/data/rrc_asn1.json: the message definitions of
TS 38.331 as a compact type table for :mod:`propagon.stack.asn1`.

Source: TS 38.331 V19.5.0 (38331-j50.docx in
https://www.3gpp.org/ftp/Specs/archive/38_series/38.331/38331-j50.zip). The
ASN.1 stands between the lines ``-- ASN1START`` and ``-- ASN1STOP``; the
modules NR-RRC-Definitions, PC5-RRC-Definitions and NR-InterNodeDefinitions
are read completely; of the module NR-UE-Variables only the two inputs of the
integrity code are read, the only UE variables that are ever encoded. The
table keeps names, order, optionality, defaults, constraints and extension
markers, which is all that the unaligned packed encoding rules need.

Usage:  python tools/extract_rrc_asn1.py <38331-j50.docx or its ASN.1 text> [out.json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "propagon" / "stack" / "data" / "rrc_asn1.json"
MODULES = ("NR-RRC-Definitions", "PC5-RRC-Definitions", "NR-InterNodeDefinitions")
VARIABLES = ("VarResumeMAC-Input", "VarShortMAC-Input")
TOKEN = re.compile(r"\s*(::=|\.\.\.|\.\.|\[\[|\]\]|[{}(),]|-?\d+|[A-Za-z][A-Za-z0-9-]*[A-Za-z0-9]|[A-Za-z]|\S)")


def asn1_text(path: Path) -> str:
    """The ASN.1 of the specification, one line per paragraph."""
    if path.suffix != ".docx":
        lines = path.read_text().split("\n")
    else:
        import docx
        from docx.oxml.ns import qn
        lines = ["".join("\t" if t.tag == qn("w:tab") else t.text or "" for t in p.iter(qn("w:t"), qn("w:tab")))
                 for p in docx.Document(str(path)).element.body.iter(qn("w:p"))]
    out, on = [], False
    for s in lines:
        s = s.replace("\xa0", " ")
        if s.strip().startswith("-- ASN1ST"):
            on = "START" in s
        elif on:
            out.append(re.sub(r"--.*", "", s))
    return "\n".join(out)


class Parser:
    """Recursive descent over the ASN.1 subset that TS 38.331 uses."""

    def __init__(self, text: str, constants: dict):
        self.tok, self.i, self.constants = TOKEN.findall(text), 0, constants

    def peek(self, k: int = 0) -> str:
        return self.tok[self.i + k] if self.i + k < len(self.tok) else ""

    def next(self) -> str:
        self.i += 1
        return self.tok[self.i - 1]

    def take(self, *want):
        for w in want:
            got = self.next()
            if got != w:
                raise ValueError(f"expected {w!r}, found {got!r} after {' '.join(self.tok[self.i - 12:self.i])}")

    def number(self):
        t = self.next()
        return int(t) if re.fullmatch(r"-?\d+", t) else t             # a name is resolved later

    def range(self) -> list:
        """``(a..b)`` or ``(a)``."""
        self.take("(")
        lo = hi = self.number()
        if self.peek() == "..":
            self.next()
            hi = self.number()
        self.take(")")
        return [lo, hi]

    def size(self) -> list:
        self.take("SIZE")
        return self.range()

    def type(self):
        t = self.next()
        if t == "SEQUENCE" and self.peek() == "(":
            self.take("(")
            s = self.size()
            self.take(")", "OF")
            return ["l", *s, self.type()]
        if t in ("SEQUENCE", "CHOICE"):
            return self.members("s" if t == "SEQUENCE" else "c")
        if t == "ENUMERATED":
            self.take("{")
            root, ext = [], None
            while self.peek() != "}":
                x = self.next()
                if x == "...":
                    ext = []
                elif x != ",":
                    (root if ext is None else ext).append(x)
            self.take("}")
            return ["e", " ".join(root)] + ([] if ext is None else [" ".join(ext)])
        if t == "INTEGER":
            return ["i", *self.range()]
        if t in ("BIT", "OCTET"):
            self.take("STRING")
            code = "t" if t == "BIT" else "o"
            if self.peek() != "(":
                return [code]
            if self.peek(1) == "CONTAINING":
                self.take("(", "CONTAINING")
                inner = self.type()
                self.take(")")
                return [code, None, None, inner]
            self.take("(")
            s = self.size()
            self.take(")")
            return [code, *s]
        if t in ("BOOLEAN", "NULL"):
            return ["b" if t == "BOOLEAN" else "n"]
        if t == "SetupRelease":
            self.take("{")
            inner = self.type()
            self.take("}")
            return ["c", [["release", ["n"]], ["setup", inner]]]
        if not t[0].isupper():
            raise ValueError(f"{t!r} is not a type")
        return t

    def member(self, choice: bool) -> list:
        name = self.next()
        m = [name, self.type()]
        if not choice:
            if self.peek() == "OPTIONAL":
                self.next()
                m.append(1)
            elif self.peek() == "DEFAULT":
                self.next()
                m += [2, self.number()]
        return m

    def members(self, kind: str) -> list:
        """Body of a SEQUENCE or CHOICE: root members, then, when there is
        an extension marker, a list of additions, each a member or a list
        of members (a ``[[ ]]`` group)."""
        self.take("{")
        root, ext = [], None
        while self.peek() != "}":
            t = self.peek()
            if t == ",":
                self.next()
            elif t == "...":
                self.next()
                ext = []
            elif t == "[[":
                self.next()
                group = []
                while self.peek() != "]]":
                    if self.peek() == ",":
                        self.next()
                    else:
                        group.append(self.member(kind == "c"))
                self.next()
                ext.append(["[[", group])
            else:
                (root if ext is None else ext).append(self.member(kind == "c"))
        self.take("}")
        return [kind, root] + ([] if ext is None else [ext])


def resolve(t, constants: dict):
    """Replace constant names in constraints by their values."""
    if isinstance(t, str):
        return t
    if t[0] in ("i", "t", "o", "l"):
        t = [constants.get(x, x) if isinstance(x, str) and k in (1, 2) else x for k, x in enumerate(t)]
        if any(isinstance(x, str) for x in t[1:3]):
            raise ValueError(f"unknown constant in {t}")
        return t[:3] + [resolve(x, constants) for x in t[3:]]
    if t[0] in ("s", "c"):
        def one(m):
            if m[0] == "[[":
                return ["[[", [one(x) for x in m[1]]]
            return [m[0], resolve(m[1], constants), *m[2:]]
        return [t[0]] + [[one(m) for m in part] for part in t[1:]]
    return t


def references(t) -> set:
    if isinstance(t, str):
        return {t}
    out = set()
    if t[0] in ("t", "o", "l") and len(t) > 3:
        out |= references(t[3])
    elif t[0] in ("s", "c"):
        for part in t[1:]:
            for m in part:
                for x in (m[1] if m[0] == "[[" else [m]):
                    out |= references(x[1])
    return out


def extract(text: str) -> dict:
    types, constants = {}, {}
    for name in VARIABLES:
        m = re.search(rf"^{name}\s*::=\s*(SEQUENCE\s*\{{.*?\n\}})", text, re.M | re.S)
        types[name] = Parser(m[1], constants).type()
    for name in MODULES:
        a = text.index(name + " DEFINITIONS")
        body = text[text.index("BEGIN", a) + 5:re.compile(r"^END\b", re.M).search(text, a).start()]
        body = re.sub(r"\bIMPORTS\b.*?;", "", body, flags=re.S)
        p = Parser(body, constants)
        while p.i < len(p.tok):
            left = p.next()
            if p.peek() == "INTEGER" and p.peek(1) == "::=":
                p.take("INTEGER", "::=")
                constants[left] = p.number()
                continue
            if p.peek() == "{":                                       # SetupRelease { ElementTypeParam }
                p.take("{", "ElementTypeParam", "}", "::=", "CHOICE")
                if left != "SetupRelease":
                    raise ValueError(f"parameterised type {left}")
                p.members("c")
                continue
            p.take("::=")
            t = p.type()
            if left in types and types[left] != t:
                raise ValueError(f"{left} is defined twice")
            types[left] = t
    types = {k: resolve(v, constants) for k, v in types.items()}
    missing = set().union(*(references(t) for t in types.values())) - set(types)
    if missing:
        raise ValueError(f"undefined types: {sorted(missing)[:10]}")
    return dict(source="TS 38.331 V19.5.0", modules=list(MODULES), types=types,
                constants={k: v for k, v in constants.items() if isinstance(v, int)})


def main():
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    d = extract(asn1_text(src))
    out.write_text(json.dumps(d, separators=(",", ":")) + "\n")
    print(f"{len(d['types'])} types, {len(d['constants'])} constants, {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
