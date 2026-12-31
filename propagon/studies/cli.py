"""``propagon study``: ready-made studies from the command line."""
from __future__ import annotations

import sys
from pathlib import Path


def add_parser(sub):
    """Add the ``study`` command to the argparse sub-parsers ``sub``."""
    b = sub.add_parser("study", help="answer a common question with a ready-made study")
    c = b.add_subparsers(dest="action", required=True)
    c.add_parser("list", help="the studies and the questions they answer")
    p = c.add_parser("new", help="write the setup file of a study, ready to change")
    p.add_argument("name")
    p.add_argument("--out", help="file to write (default <name>.toml)")
    p.add_argument("--force", action="store_true", help="replace a file that is there already")
    p = c.add_parser("run", help="run a study and write its report")
    p.add_argument("setup", help="a setup file, or the name of a study to run as it is")
    add_run_options(p)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="change one setting (repeatable)")


def add_run_options(p):
    p.add_argument("--out", help="output folder (default study-<name>)")
    p.add_argument("--quick", action="store_true", help="fewer users and repeats, for a first look")
    p.add_argument("--models", action="append", default=[], metavar="FILE", help="Python file with channel models of your own (repeatable)")
    p.add_argument("--processes", type=int, help="simulations at the same time (default: one per core)")


def _changes(items) -> dict:
    from ..config import _parse
    out = {}
    for t in items:
        k, eq, v = t.partition("=")
        if not eq:
            raise ValueError(f"--set needs KEY=VALUE, not {t}")
        try:
            out[k.strip()] = _parse(f"v = {v}\n", ".toml")["v"]
        except Exception:                             # a word without quotes
            out[k.strip()] = v.strip()
    return out


class _Bar:
    def __init__(self):
        self.last, self.on = "", sys.stderr.isatty()

    def __call__(self, share, text):
        line = f"{100 * share:3.0f} %  {text}"
        if self.on and line != self.last:
            print(f"\r{line:<70s}", end="" if share < 1 else "\r" + " " * 70 + "\r", file=sys.stderr, flush=True)
        self.last = line


def run_setup(setup, out=None, quick=False, processes=None, changes=None) -> int:
    """Run a study setup, print the answer and write the report."""
    from .core import run
    r = run(setup, quick=quick, processes=processes, progress=_Bar(), **(changes or {}))
    folder = Path(out or f"study-{r.study}")
    names = r.save(folder)
    print(r)
    if quick:
        print("\nThis was a quick run. Leave out --quick before you decide anything.")
    print(f"\n{len(names)} files in {folder}. Open {folder / 'report.html'} in a browser.")
    return 0


def run(a) -> int:
    """Run the parsed ``study`` command; returns the exit code."""
    from ..models import use
    from .core import catalog, setup_text
    try:
        for f in getattr(a, "models", []):
            use(f)
        if a.action == "list":
            for k, s in catalog().items():
                print(f"{k:10s} {s.question}")
            print("\npropagon study run <name>    runs a study as it is\npropagon study new <name>    writes its setup file to change")
        elif a.action == "new":
            path = Path(a.out or f"{a.name}.toml")
            text = setup_text(a.name)
            if path.exists() and not a.force:
                print(f"{path} is there already. Add --force to replace it.", file=sys.stderr)
                return 1
            path.write_text(text, encoding="utf-8")
            print(f"written to {path}. Change it, then run: propagon study run {path}")
        else:
            return run_setup(a.setup, a.out, a.quick, a.processes, _changes(a.set))
    except (ValueError, FileNotFoundError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0
