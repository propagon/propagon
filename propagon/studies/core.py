"""Settings, setup files, running and results of the ready-made studies."""
from __future__ import annotations

import copy
import difflib
import importlib
import json
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MODULES = ("sites", "band", "spacing", "users", "antennas", "indoor", "night", "satellite")
_CATALOG: dict[str, "Study"] = {}


class SettingError(ValueError):
    """A setup asks for something a study cannot do. The message names the setting."""


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Setting:
    """One line of a setup file. ``value`` is the default and gives the type; ``options`` limits text."""

    key: str
    value: object
    help: str
    unit: str = ""
    lo: float | None = None
    hi: float | None = None
    options: tuple = ()

    def check(self, v, where: str = ""):
        name = f"{where}{self.key}"
        d = self.value
        if isinstance(d, (list, tuple)):
            if not isinstance(v, (list, tuple)) or not len(v):
                raise SettingError(f"{name} must be a list with at least one value")
            if d and isinstance(d[0], str):
                return [self._text(x, name) for x in v]
            return [self._number(x, name, all(isinstance(q, int) for q in d)) for x in v]
        if isinstance(d, bool):
            if not isinstance(v, bool):
                raise SettingError(f"{name} must be true or false")
            return v
        if isinstance(d, str):
            return self._text(v, name)
        return self._number(v, name, isinstance(d, int))

    def _text(self, v, name):
        if not isinstance(v, str):
            raise SettingError(f"{name} must be text")
        if self.options and v not in self.options:
            raise SettingError(f"{name} must be one of {', '.join(self.options)}, not {v!r}")
        return v

    def _number(self, v, name, whole):
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v):
            raise SettingError(f"{name} must be a number")
        if whole and v != int(v):
            raise SettingError(f"{name} must be a whole number")
        if (self.lo is not None and v < self.lo) or (self.hi is not None and v > self.hi):
            lim = " and ".join(t for t in ("" if self.lo is None else f"at least {self.lo:g}",
                                           "" if self.hi is None else f"at most {self.hi:g}") if t)
            raise SettingError(f"{name} must be {lim}{' ' + self.unit if self.unit else ''}, not {v:g}")
        return int(v) if whole else float(v)

    def comment(self) -> str:
        lim = ""
        if self.options:
            lim = ", ".join(self.options)
        elif self.lo is not None and self.hi is not None:
            lim = f"{self.lo:g} to {self.hi:g}" + (f" {self.unit}" if self.unit else "")
        elif self.unit:
            lim = self.unit
        return self.help + (f" ({lim})" if lim else "")


@dataclass(frozen=True)
class Rows:
    """A list of things to compare: ``[[key]]`` tables in the setup, one per thing, with ``columns``."""

    key: str
    help: str
    columns: tuple
    rows: tuple

    def default(self) -> list:
        return [{c.key: r.get(c.key, c.value) for c in self.columns} for r in self.rows]

    def check(self, rows) -> list:
        if isinstance(rows, dict):
            rows = [rows]
        if not isinstance(rows, (list, tuple)) or not rows or not all(isinstance(r, dict) for r in rows):
            raise SettingError(f"{self.key} must be a list of tables, [[{self.key}]] in a setup file")
        out, cols = [], {c.key: c for c in self.columns}
        for i, r in enumerate(rows):
            where = f"{self.key}[{r.get('name', i + 1)}]."
            _unknown(r, cols, where)
            out.append({k: c.check(r.get(k, c.value), where) for k, c in cols.items()})
        names = [r.get("name") for r in out]
        if "name" in cols and len(set(names)) < len(names):
            raise SettingError(f"two of the {self.key} have the same name")
        return out


def _unknown(given, known, where=""):
    for k in given:
        if k not in known:
            near = difflib.get_close_matches(str(k), list(known), 1)
            raise SettingError(f"there is no setting {where}{k}" + (f". Did you mean {near[0]}?" if near else
                                                                   f". It can be {', '.join(known)}"))


@dataclass
class Study:
    """A question, its settings and the function that answers it."""

    fn: object
    key: str
    question: str
    about: str
    settings: tuple = ()
    rows: tuple = ()
    quick: dict = field(default_factory=dict)
    repeats: int = 4
    memory: float = 1.0
    minutes: float = 1.0

    def defaults(self) -> dict:
        return {**{s.key: copy.copy(s.value) for s in self.settings}, **{r.key: r.default() for r in self.rows}}

    def check(self, values: dict) -> dict:
        """All settings with the right types; :class:`SettingError` names the one that is wrong."""
        known = {**{s.key: s for s in self.settings}, **{r.key: r for r in self.rows}}
        _unknown(values, known)
        d = self.defaults()
        return {k: s.check(values.get(k, d[k])) for k, s in known.items()}


def study(key, question, about, settings=(), rows=(), quick=None, repeats=4, memory=1.0, minutes=1.0):
    """Register a study, one of Propagon's or your own::

        @study("my-question", "What do I want to know?", "One sentence about the method.",
               [Setting("power_dbm", 46.0, "Transmit power", "dBm", 0, 80)])
        def my_question(p, ctx):
            values = ctx.map(simulate, [(p, seed) for seed in ctx.seeds])
            return dict(answer="...", kpis=[], charts=[], tables=[], assumptions=[], limits=[])

    ``p`` holds the checked settings and ``ctx`` is a :class:`Context`. ``quick`` replaces defaults in a
    quick run, ``memory`` is what one process needs in GB, ``minutes`` the usual time on four cores."""
    def add(fn):
        _CATALOG[key] = Study(fn, key, question, about, tuple(settings), tuple(rows), dict(quick or {}), repeats,
                              memory, minutes)
        return fn
    return add


def catalog() -> dict:
    """``{name: Study}`` of all studies, Propagon's first."""
    mine = dict(_CATALOG)
    for m in MODULES:
        importlib.import_module(f"{__package__}.{m}")
    first = {m: _CATALOG[m] for m in MODULES}
    return {**first, **{k: v for k, v in {**_CATALOG, **mine}.items() if k not in first}}


def get(name: str) -> Study:
    c = catalog()
    if name not in c:
        near = difflib.get_close_matches(str(name), list(c), 1)
        raise SettingError(f"there is no study {name!r}" + (f". Did you mean {near[0]}?" if near else
                                                            f". The studies are {', '.join(c)}"))
    return c[name]


# --------------------------------------------------------------------------- #
# setup files
# --------------------------------------------------------------------------- #
def _toml(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml(x) for x in v) + "]"
    return repr(v)


def setup_text(name: str, values: dict | None = None, seed: int = 1, repeats: int | None = None) -> str:
    """The setup file of a study (TOML), every setting with its meaning, ready to change and run."""
    s = get(name)
    p = s.check(values or {})
    out = [f"# {s.question}", f"# {s.about}", f"# Run it with: propagon study run {name}.toml", "", "[study]",
           f'name = "{name}"', "# The same seed gives the same result", f"seed = {seed}",
           "# Independent simulations of everything, each with its own users and channels",
           f"repeats = {repeats or s.repeats}", "", "[settings]"]
    for q in s.settings:
        out += [f"# {q.comment()}", f"{q.key} = {_toml(p[q.key])}"]
    for r in s.rows:
        out += ["", f"# {r.help}"] + [f"#   {c.key}: {c.comment()}" for c in r.columns if c.key != "name"]
        for row in p[r.key]:
            out += ["", f"[[{r.key}]]"] + [f"{k} = {_toml(v)}" for k, v in row.items()]
    return "\n".join(out) + "\n"


def is_setup(cfg) -> bool:
    return isinstance(cfg, dict) and isinstance(cfg.get("study"), dict)


def load_setup(src) -> dict:
    """A setup file (TOML, JSON, YAML), its text, or the name of a study, as
    ``dict(name, seed, repeats, values, base)`` with every setting checked."""
    base = os.getcwd()
    if isinstance(src, dict):
        cfg = src
    elif isinstance(src, str) and "\n" not in src and not os.path.exists(src) and not os.path.splitext(src)[1]:
        cfg = dict(study=dict(name=src))
    else:
        from ..config import _parse
        if "\n" in str(src):
            text, ext = str(src), ""
        else:
            if not os.path.exists(src):
                raise FileNotFoundError(f"there is no setup file {src}")
            text, ext = Path(src).read_text(encoding="utf-8-sig"), os.path.splitext(str(src))[1].lower()
            base = os.path.dirname(os.path.abspath(src))
        cfg = _parse(text, ext)
    if not is_setup(cfg) or "name" not in cfg["study"]:
        raise SettingError('this is not the setup of a study: it needs [study] with a name, such as name = "band"')
    s = get(cfg["study"]["name"])
    _unknown(cfg["study"], ("name", "seed", "repeats"), "study.")
    _unknown(cfg, ("study", "settings", *(r.key for r in s.rows)))
    seed = Setting("study.seed", 1, "", lo=0).check(cfg["study"].get("seed", 1))
    repeats = Setting("study.repeats", 1, "", lo=1, hi=1000).check(cfg["study"].get("repeats", s.repeats))
    values = {**cfg.get("settings", {}), **{r.key: cfg[r.key] for r in s.rows if r.key in cfg}}
    return dict(name=s.key, seed=seed, repeats=repeats, values=s.check(values), base=base)


# --------------------------------------------------------------------------- #
# running
# --------------------------------------------------------------------------- #
_ONE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")


def _memory_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (AttributeError, ValueError, OSError):    # Windows
        return 16.0


def _start():
    """In every new process: end it when the one that started it is gone, however that ended."""
    import multiprocessing as mp
    import threading
    parent = mp.parent_process()
    if parent is not None:
        threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()


def _call(job):
    fn, x = job
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(x)


class Context:
    """What a study gets besides its settings: ``seeds`` (one per repeat), :meth:`map`, :meth:`progress` and
    :meth:`path` for files named in the setup."""

    def __init__(self, seed=1, repeats=4, processes=1, memory=1.0, report=None, base=None):
        most = max(1, int(0.7 * _memory_gb() / memory))
        self.processes = max(1, min(int(processes or os.cpu_count() or 1), most))
        self.seed, self.repeats = int(seed), int(repeats)
        self.seeds = [self.seed + 1000 * k for k in range(self.repeats)]
        self._report, self.base = report or (lambda share, text: None), base or os.getcwd()

    def progress(self, share: float, text: str = ""):
        self._report(max(0.0, min(1.0, float(share))), text)

    def path(self, name: str) -> str:
        return name if os.path.isabs(name) else os.path.join(self.base, name)

    def map(self, fn, items, start=0.0, end=1.0, text="", weight=None) -> list:
        """``[fn(x) for x in items]``, in order, on ``processes`` processes. ``fn`` must be a function of a module."""
        items = list(items)
        w = [float(weight(x)) if weight else 1.0 for x in items]
        total, done, out = sum(w) or 1.0, 0.0, [None] * len(items)
        self.progress(start, text)
        if self.processes == 1 or len(items) < 2:
            for i, x in enumerate(items):
                out[i] = _call((fn, x))
                done += w[i]
                self.progress(start + (end - start) * done / total, text)
            return out
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        old = {k: os.environ.get(k) for k in _ONE_THREAD}
        os.environ.update({k: "1" for k in _ONE_THREAD})          # read by the new processes when they start
        try:
            with ProcessPoolExecutor(min(self.processes, len(items)), mp_context=mp.get_context("spawn"), initializer=_start) as pool:
                jobs = {pool.submit(_call, (fn, items[i])): i for i in sorted(range(len(items)), key=lambda i: -w[i])}
                try:
                    for f in as_completed(jobs):
                        out[jobs[f]] = f.result()
                        done += w[jobs[f]]
                        self.progress(start + (end - start) * done / total, text)
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        return out


def run(setup, *, quick: bool = False, processes: int | None = 1, seed: int | None = None, repeats: int | None = None,
        progress=None, base=None, **changes) -> "StudyResult":
    """Run a study and return its :class:`StudyResult`.

    ``setup``: the name of a study, a setup file, its text or a dict. ``changes`` replace settings, for example
    ``run("band", target_down_mbps=100)``. ``quick`` uses fewer users, slots and repeats where the setup does not
    say otherwise: good for a first look, not for a decision. ``processes``: simulations at the same time (``None``:
    one per core; a script then needs ``if __name__ == "__main__":``). ``progress(share, text)`` is called on the way."""
    from .. import __version__
    c = load_setup(setup)
    s = get(c["name"])
    values = c["values"]
    if quick:
        d = s.check({})
        values = {**values, **{k: v for k, v in s.quick.items() if values[k] == d[k]}}
        if repeats is None and c["repeats"] == s.repeats:
            repeats = min(2, s.repeats)
    p = s.check({**values, **changes})
    ctx = Context(c["seed"] if seed is None else seed, repeats or c["repeats"], processes, s.memory, progress,
                  base or c["base"])
    t0 = time.perf_counter()
    r = s.fn(copy.deepcopy(p), ctx)
    ctx.progress(1.0, "Done")
    return StudyResult(study=s.key, question=s.question, about=s.about, answer=r["answer"], settings=p, seed=ctx.seed,
                       repeats=ctx.repeats, quick=bool(quick), version=__version__, seconds=round(time.perf_counter() - t0, 1),
                       kpis=[[str(a), str(b)] for a, b in r.get("kpis", [])], charts=r.get("charts", []),
                       tables=r.get("tables", []), assumptions=[a for a in r.get("assumptions", []) if a], limits=list(r.get("limits", [])),
                       notes=[n for n in r.get("notes", []) if n], data=r.get("data", {}))


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #
@dataclass
class StudyResult:
    """The answer to the question of a study and everything behind it.

    ``answer`` is the answer in words. ``data`` holds the numbers behind it, to go on with in Python. ``kpis``,
    ``charts``, ``tables`` and ``notes`` have the form that the desktop app and Propagon Cloud draw."""

    study: str
    question: str
    about: str
    answer: str
    settings: dict
    seed: int
    repeats: int
    quick: bool
    version: str
    seconds: float
    kpis: list
    charts: list
    tables: list
    assumptions: list
    limits: list
    notes: list
    data: dict

    def as_dict(self) -> dict:
        return plain({k: getattr(self, k) for k in self.__dataclass_fields__})

    def setup(self) -> str:
        """The setup file that gives this result again."""
        return setup_text(self.study, self.settings, self.seed, self.repeats)

    def report(self, path=None) -> str:
        """The report as one HTML file that needs nothing else; written to ``path`` if given."""
        from .report import html
        text = html(self)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def save(self, folder) -> list:
        """Write ``report.html``, ``result.json``, the setup and one CSV per chart and table. Returns the names."""
        from .report import csv_files
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.report(folder / "report.html")
        (folder / "result.json").write_text(json.dumps(self.as_dict(), indent=1, allow_nan=False), encoding="utf-8")
        (folder / f"{self.study}.toml").write_text(self.setup(), encoding="utf-8")
        return ["report.html", "result.json", f"{self.study}.toml", *csv_files(self, folder)]

    def __str__(self) -> str:
        out = [self.question, "", self.answer]
        if self.kpis:
            w = max(len(a) for a, _ in self.kpis)
            out += [""] + [f"  {a:{w}s}  {b}" for a, b in self.kpis]
        return "\n".join(out + [""] + self.notes).rstrip()


def plain(v):
    """``v`` as what JSON can hold: lists, numbers and None for what is not finite."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return plain(v.tolist())
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(f"{float(v):.6g}") if math.isfinite(v) else None
    if v is None or isinstance(v, str):
        return v
    return plain(vars(v)) if hasattr(v, "__dict__") else str(v)


def lines(title, x, y, series, note="", ylim=None):
    """``series``: tuples ``(name, x, y)``, ``(name, x, y, style)`` with style line, dots, dash or step, or
    ``(name, x, y, style, low, high)``."""
    out = []
    for s in series:
        d = dict(name=str(s[0]), x=plain(np.asarray(s[1], float)), y=plain(np.asarray(s[2], float)),
                 style=s[3] if len(s) > 3 else "line")
        if len(s) > 5 and np.isfinite(np.asarray(s[4], float)).any():
            d.update(low=plain(np.asarray(s[4], float)), high=plain(np.asarray(s[5], float)))
        out.append(d)
    return dict(kind="lines", title=title, xlabel=x, ylabel=y, series=out, log=False, equal=False, note=note, ylim=ylim)


def cdf(title, x, named, n=60, note=""):
    out = []
    for name, v in named:
        v = np.asarray(v, float).ravel()
        v = v[np.isfinite(v)]
        if v.size:
            q = np.linspace(0, 1, n)
            out.append((name, np.quantile(v, q), 100 * q))
    return lines(title, x, "Share of users below (%)", out, note, [0, 100])


def bars(title, y, names, series, note="", target=None):
    """``series``: tuples ``(name, values)`` or ``(name, [Value, ...])``, which brings the intervals."""
    out = []
    for name, v in series:
        d = dict(name=str(name), y=plain([getattr(x, "value", x) for x in v]))
        if any(getattr(x, "known", False) for x in v):
            d.update(low=plain([x.low for x in v]), high=plain([x.high for x in v]))
        out.append(d)
    c = dict(kind="bars", title=title, ylabel=y, names=[str(n) for n in names], series=out, note=note)
    if target is not None:
        c["target"] = plain(target)
    return c


def heat(title, x, y, z, xs, ys, unit="", points=(), note="", lo=None, hi=None):
    """A map: ``z`` rows from the lowest ``ys`` up, NaN where there is nothing (inside buildings)."""
    return dict(kind="heat", title=title, xlabel=x, ylabel=y, x=plain(np.asarray(xs, float)), y=plain(np.asarray(ys, float)),
                z=[[None if q is None else round(q, 1) for q in r] for r in plain(np.asarray(z, float))], unit=unit,
                equal=True, note=note, lo=lo, hi=hi,
                points=[dict(name=str(n), x=plain(np.asarray(a, float)), y=plain(np.asarray(b, float))) for n, a, b in points])


def table(title, head, rows):
    return dict(title=title, head=[str(h) for h in head], rows=[[_cell(c) for c in r] for r in rows])


def _cell(c):
    if hasattr(c, "known"):
        return c.text()
    if isinstance(c, (bool, np.bool_)):
        return "Yes" if c else "No"
    if isinstance(c, (float, np.floating)):
        return fmt(c)
    if isinstance(c, (int, np.integer)):
        return int(c)
    return "" if c is None else str(c)


def fmt(v, digits=3) -> str:
    """A number as people write it, with three significant digits."""
    v = float(v)
    if not math.isfinite(v):
        return "–"
    if abs(v) < 5e-4:
        return "0"
    if abs(v) >= 100:
        return f"{v:,.0f}"
    n = max(0, digits - 1 - math.floor(math.log10(abs(v))))
    t = f"{v:.{n}f}"
    return t.rstrip("0").rstrip(".") if "." in t else t


def listing(words) -> str:
    """``a, b and c``."""
    words = [str(w) for w in words]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def crossing(x, y, level, falling=True) -> float:
    """Where ``y`` first crosses ``level`` between the points ``x``, by straight lines. ``falling``: from above.
    ``-inf`` when it is past the level at the first point already, ``inf`` when it never gets there."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = (y - level) * (1 if falling else -1)
    if g[0] < 0:
        return -math.inf
    for i in range(1, len(x)):
        if g[i] < 0:
            return float(x[i - 1] + (x[i] - x[i - 1]) * g[i - 1] / (g[i - 1] - g[i]))
    return math.inf
