"""The Code workspace: every example that ships with Propagon, the user's own programs, and
the console, in the app's Python or in an environment.

A program runs in a process of its own (this same app started with ``--runner``) in a
folder of its own; what it prints goes to a log that the window reads, and figures of
matplotlib become pictures.
"""
from __future__ import annotations

import ast
import base64
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import system

HERE = Path(__file__).resolve().parent
ROOT = Path(getattr(sys, "_MEIPASS", HERE.parents[1]))
EXAMPLES = ROOT / "examples"
DATA = ROOT / "tests" / "data"                      # small files that some examples read
RESULTS = ROOT / "docs"
EARLIER = ("system-mimo.json", "system-sensing.json", "system-energy.json")   # system/15 reads what 07, 09 and 11 wrote
ME = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, str(HERE.parent / "launch.py")]
GROUPS = {"": "Channels", "link": "Link level", "system": "System level"}
SHOWN = 200_000                                    # characters of output in the window
RUNNER = HERE / "ide" / "runner.py"


def examples() -> list[dict]:
    """The shipped examples with the first sentence of what they say about themselves."""
    out = []
    for f in sorted(EXAMPLES.rglob("*.py")):
        g = f.parent.relative_to(EXAMPLES).as_posix().replace(".", "")
        if g not in GROUPS:
            continue
        code = f.read_text(encoding="utf-8")
        doc = " ".join((ast.get_docstring(ast.parse(code)) or f.stem).split())
        out.append(dict(path=f.relative_to(EXAMPLES).as_posix(), group=GROUPS[g], number=f.stem.split("_")[0], title=f.stem.split("_", 1)[1].replace("_", " "),
                        about=_about(doc), needs="PyTorch" if re.search(r"^import torch|^from torch", code, re.M) else "pyarrow and shapely" if f.stem == "40_city_pipeline" else "", args="--quick" if '"--quick"' in code else ""))
    return out


def _about(doc) -> str:
    """The first sentence of a docstring without the release it came with."""
    t = re.split(r"(?<=[a-z0-9)])(?<!Sec)\.(?: |$)| \* | Part 1 | Run:? ", doc)[0]
    t = re.sub(r"^(Propagon )?(System|Link)( [\d.]+)?(, module \d+|, module \d+, part \d+)?( \([^)]*\))?(, module \d+)?(, part \d+)?: ", "", t)
    t = re.sub(r"\s*\((v?\d|Link \d|System \d|Propagon \d)[^)]*\)", "", t)
    t = re.sub(r"^Propagon Link( [\d.]+)? module \d+: |\. 1$", "", t).strip(" .:")
    return (t[:1].upper() + t[1:])[:160]


def example(path) -> str:
    f = (EXAMPLES / path).resolve()
    if EXAMPLES.resolve() not in f.parents or f.suffix != ".py":
        raise ValueError("unknown example")
    return f.read_text(encoding="utf-8")


class _Program:
    """A process that talks to the window through a folder (see ``ide.runner``)."""

    def _open(self, what, args, python, cwd, breaks=None):
        self.box.mkdir(parents=True)
        if breaks:
            (self.box / "breaks.json").write_text(json.dumps(breaks), encoding="utf-8")
        self.log = self.box / "output.txt"
        self._sent = 0
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        if python:
            from .ide.envs import home
            system.clean_env(env)
            command, paths = [python, str(RUNNER)], [str(home())]
        else:
            env["MPLCONFIGDIR"] = str(system.cache_dir() / "matplotlib")
            command, paths = [*ME, "--runner"], []
        kw = dict(creationflags=subprocess.CREATE_NO_WINDOW) if sys.platform == "win32" else dict(start_new_session=True)
        self._t0, self._t1, self._stopped = time.time(), None, False
        with open(self.log, "wb") as f:
            self._proc = subprocess.Popen([*command, what, *args[:1 if what == "run" else 0], str(self.box), json.dumps(paths), *args[1:]], cwd=cwd, env=env,
                                          stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, **kw)

    @property
    def running(self) -> bool:
        if self._proc.poll() is None:
            return True
        self._t1 = self._t1 or time.time()
        return False

    def send(self, **message):
        f = self.box / "in" / f"{self._sent}.json"
        f.parent.mkdir(exist_ok=True)
        f.with_suffix(".new").write_text(json.dumps(message), encoding="utf-8")
        os.replace(f.with_suffix(".new"), f)
        self._sent += 1

    def stop(self):
        """End the program and the processes it started."""
        if self.running:
            self._stopped = True
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self._proc.pid)], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                os.killpg(self._proc.pid, signal.SIGKILL)
            self._proc.wait(10)

    def _told(self) -> dict:
        for _ in range(5):
            try:
                return json.loads((self.box / "state.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                return {}
            except (OSError, ValueError):          # being replaced at this moment
                time.sleep(0.02)
        return {}

    def _text(self) -> str:
        with open(self.log, "rb") as f:
            size = f.seek(0, 2)
            f.seek(max(0, size - 4 * SHOWN))
            text = f.read().decode("utf-8", "replace").replace("\r\n", "\n")
        text = re.sub(r"[^\n]*\r(?!\n)", "", text)     # progress bars write over their line
        return ("…\n" if len(text) > SHOWN or size > 4 * SHOWN else "") + text[-SHOWN:]


class Script(_Program):
    """One run of a program: a file of the user in its own folder, or a copy in ``folder``.
    ``breaks``: where to stop, [[file or None for this one, [lines]]]."""

    def __init__(self, folder, name, code, args="", path=None, python=None, breaks=None):
        self.folder, self.box = Path(folder) / "work", Path(folder) / "box"
        if path:
            self.file, cwd = Path(path), Path(path).parent
        else:
            parts = [re.sub(r"[^\w.-]", "_", p) for p in Path(name).parts[-3:] if p not in ("..", "/", "\\")] or ["program.py"]
            self.file = self.folder.joinpath(*parts)   # an example keeps its place: it looks for its data around it
            self.file.parent.mkdir(parents=True, exist_ok=True)
            if DATA.is_dir():
                shutil.copytree(DATA, self.folder / "tests" / "data")
            (self.folder / "docs").mkdir()         # where the shipped examples write their results
            for n in EARLIER:
                if n in code and (RESULTS / n).exists():
                    shutil.copy2(RESULTS / n, self.folder / "docs" / n)
            self.file.write_text(code, encoding="utf-8")
            cwd = self.folder
        self._cwd = cwd
        self._own = not path
        self._open("run", [str(self.file), *shlex.split(args)], python, cwd, self._marks(breaks))

    def _marks(self, breaks):
        return [[f or str(self.file), lines] for f, lines in breaks or [] if lines]

    def go(self, how, breaks):
        """Move on after a stop: ``go``, ``over``, ``into`` or ``out``."""
        self.send(go=how, breaks=self._marks(breaks))

    def files(self) -> dict:
        """What the program wrote: name in the window and place on disk."""
        out = {f.name: f for f in sorted(self.box.glob("figure_*.png"), key=lambda f: (len(f.name), f.name))}
        if self._own:
            out |= {f.relative_to(self.folder).as_posix(): f for f in sorted(self.folder.rglob("*")) if f.is_file() and f != self.file and f.stat().st_mtime >= self._t0 - 1 and "__pycache__" not in f.parts and self.folder / "tests" not in f.parents}
        else:                                      # pictures beside the user's file that are new
            out |= {f.name: f for f in sorted(self._cwd.glob("*.png")) if f.stat().st_mtime >= self._t0 - 1}
        return out

    def state(self) -> dict:
        run = self.running
        files, told = list(self.files()), self._told() if run else {}
        return dict(running=run, seconds=round((self._t1 or time.time()) - self._t0, 1), text=self._text(), stopped=self._stopped, asking=told.get("asking"), paused=told.get("paused"),
                    failed=not run and not self._stopped and self._proc.returncode != 0, files=files, pictures=[f for f in files if f.endswith(".png")][:40])

    def picture(self, name) -> str:
        return _picture(self.files().get(name))


class Console(_Program):
    """Python that waits for the next lines and keeps the variables."""

    def __init__(self, folder, python=None, cwd=None):
        self.box = Path(folder) / "box"
        self._open("console", [], python, cwd or folder)
        self._asked = 0

    def code(self, code, line=1, name="<console>"):
        self._asked += 1
        self.send(code=code, line=line, name=name)

    def interrupt(self):
        self.send(interrupt=True)

    def state(self) -> dict:
        run, told = self.running, self._told()
        return dict(running=run, text=self._text(), busy=run and self._asked > told.get("done", 0), asking=told.get("asking") if run else None, variables=told.get("variables", []),
                    pictures=[f"figure_{i}.png" for i in range(max(1, told.get("figures", 0) - 19), told.get("figures", 0) + 1)])

    def picture(self, name) -> str:
        return _picture(self.box / name if re.fullmatch(r"figure_\d+\.png", name) else None)


def _picture(f) -> str:
    if f is None or not f.is_file():
        raise ValueError("unknown picture")
    return "data:image/png;base64," + base64.b64encode(f.read_bytes()).decode()


def as_python(argv) -> int:
    """``-m module``, ``-c code`` or ``file.py`` with arguments, as the Python program does it.

    ``sys.executable`` is the app itself, so a program that starts Python with it arrives here."""
    import runpy
    if sys.stdout is None:
        sys.stdout = sys.stderr = open(os.devnull, "w")
    system.prepare(log=False)
    what, *args = argv
    if what.endswith(".py"):
        sys.argv = argv
        sys.path.insert(0, str(Path(what).resolve().parent))
        runpy.run_path(what, run_name="__main__")
        return 0
    sys.path.insert(0, os.getcwd())
    sys.argv = [what, *args[1:]]
    if what == "-m":
        runpy.run_module(args[0], run_name="__main__", alter_sys=True)
    else:
        exec(compile(args[0], "<string>", "exec"), {"__name__": "__main__"})
    return 0
