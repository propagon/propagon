"""Answers from the documentation, with the search index of propagon.github.io."""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
import unicodedata
import urllib.request

log = logging.getLogger("propagon_bot")
SITE = "https://propagon.github.io/"
STOP = set("a an and are as at be by can do does for from get give go how i in into is it its me my of on or should "
           "show that the their them then there these this to use used using want what when where which who will with "
           "you your about please find tell see propagon".split())
WEIGHT = dict(A=12, T=10, W=5, C=3, X=1.5)
KIND = dict(topic=1.5, section=1.0, demo=0.85, tutorial=1.0, example=0.75, api=0.3)


def words(s) -> list[str]:
    s = unicodedata.normalize("NFKD", str(s or "").lower())
    out = []
    for w in re.findall(r"[a-z0-9]+(?:[.\-_/][a-z0-9]+)*", "".join(c for c in s if not unicodedata.combining(c))):
        out.append(w)
        if re.search(r"[.\-_/]", w):
            out += [p for p in re.split(r"[.\-_/]", w) if p]
    return out


class Docs:
    """The index is fetched once a day; without a connection the last one stays in use."""

    def __init__(self, url: str = SITE + "assets/search.json", every: float = 86400.0, rows=None):
        self._url, self._every, self._next, self._lock = url, every, 0.0, threading.Lock()
        self._idx = []
        if rows is not None:
            self._set(rows)
            self._next = math.inf

    def _set(self, rows):
        idx = []
        for r in rows:
            f = dict(A=set(words(" ".join(r.get("a") or []))), T=set(words(r.get("t"))),
                     W=set(words(" ".join(str(r.get(k) or "") for k in ("w", "d", "hd", "s")))),
                     C=set(words(r.get("c"))), X=set(words(" ".join(str(r.get(k) or "") for k in ("h", "x")))))
            keep = {k: r.get(k) for k in ("k", "t", "u", "s", "d", "w", "h", "l")}
            idx.append((keep, f, [str(a).lower() for a in r.get("a") or []]))
        self._idx = idx

    def refresh(self):
        with self._lock:
            if time.monotonic() < self._next:
                return
            try:
                with urllib.request.urlopen(self._url, timeout=30) as r:
                    self._set(json.load(r))
                self._next = time.monotonic() + self._every
            except (OSError, ValueError) as e:
                log.warning("search index: %s", e)
                self._next = time.monotonic() + 300

    def find(self, question: str, n: int = 4) -> list[dict]:
        """The best pages for a question, best first."""
        self.refresh()
        ask = [w for w in dict.fromkeys(words(question)) if w not in STOP][:12]
        if not ask and "propagon" in words(question):               # "what is Propagon?"
            ask = ["overview"]
        if not ask or not self._idx:
            return []
        N = len(self._idx)
        seen = [sum(any(w in s for s in f.values()) for _, f, _ in self._idx) for w in ask]
        phrase, found = " ".join(ask), []
        for r, f, names in self._idx:
            score = hit = 0
            for w, df in zip(ask, seen):
                s = 0.0
                for k, have in f.items():
                    if w in have:
                        s = max(s, WEIGHT[k])
                    elif len(w) >= 4 and any(x.startswith(w) for x in have):
                        s = max(s, 0.7 * WEIGHT[k])
                if s:
                    hit += 1
                    score += s * math.log(1 + N / (1 + df))
            cover = hit / len(ask)
            if cover < 0.5:
                continue
            if any(p == phrase or (" " in p and p in phrase) for p in names):
                score += 40
            found.append((score * cover ** 2 * KIND.get(r["k"], 1.0), r))
        found.sort(key=lambda x: -x[0])
        return [r for _, r in found[:n]]


def link(u: str) -> str:
    return u if re.match(r"https?:", u) else SITE + u
