"""The Code workspace: every example that ships with Propagon, and the user's own programs,
run in the app's Python.

A program runs in a process of its own (this same app started with ``--script``) in a
folder of its own; what it prints goes to a log that the window reads, and figures of
matplotlib become pictures.
"""
from __future__ import annotations

import ast
import base64
import os
import re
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
GROUPS = {"": "Channels", "link": "Link level", "system": "System level"}
SHOWN = 200_000                                    # characters of output in the window
NO_TORCH = "\nThis program needs PyTorch, which the app does not include. Save it and run it with Python after: pip install \"propagon[torch]\"\n"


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


class Script:
    """One run of a program."""

    def __init__(self, folder, name, code, args=""):
        compile(code, name, "exec")                # a syntax error is shown at once, with its line
        self.folder = Path(folder)
        parts = [re.sub(r"[^\w.-]", "_", p) for p in Path(name).parts[-3:] if p not in ("..", "/", "\\")] or ["program.py"]
        self.file = self.folder.joinpath(*parts)   # an example keeps its place: it looks for its data around it
        self.file.parent.mkdir(parents=True, exist_ok=True)
        if DATA.is_dir():
            shutil.copytree(DATA, self.folder / "tests" / "data")
        (self.folder / "docs").mkdir()             # where the shipped examples write their results
        self.file.write_text(code, encoding="utf-8")
        self.log = self.folder / "output.txt"
        me = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, str(HERE.parent / "launch.py")]
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(system.cache_dir() / "matplotlib"), PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        kw = dict(creationflags=subprocess.CREATE_NO_WINDOW) if sys.platform == "win32" else dict(start_new_session=True)
        self._t0, self._t1, self._stopped = time.time(), None, False
        with open(self.log, "wb") as f:
            self._proc = subprocess.Popen([*me, "--script", str(self.file), str(self.log), *args.split()], cwd=self.folder, env=env,
                                          stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, **kw)

    @property
    def running(self) -> bool:
        if self._proc.poll() is None:
            return True
        self._t1 = self._t1 or time.time()
        return False

    def stop(self):
        """End the program and the processes it started."""
        if self.running:
            self._stopped = True
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self._proc.pid)], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                os.killpg(self._proc.pid, signal.SIGKILL)
            self._proc.wait(10)

    def files(self) -> list[Path]:
        return sorted(f for f in self.folder.rglob("*") if f.is_file() and f not in (self.file, self.log) and "__pycache__" not in f.parts
                      and self.folder / "tests" not in f.parents)

    def state(self) -> dict:
        run = self.running
        text = self.log.read_text(encoding="utf-8", errors="replace")
        cut = len(text) > SHOWN
        files = [f.relative_to(self.folder).as_posix() for f in self.files()]
        return dict(running=run, seconds=round((self._t1 or time.time()) - self._t0, 1), text=("…\n" if cut else "") + text[-SHOWN:], stopped=self._stopped,
                    failed=not run and not self._stopped and self._proc.returncode != 0, files=files, pictures=[f for f in files if f.endswith(".png")][:40])

    def picture(self, name) -> str:
        f = (self.folder / name).resolve()
        if self.folder.resolve() not in f.parents or f.suffix != ".png":
            raise ValueError("unknown picture")
        return "data:image/png;base64," + base64.b64encode(f.read_bytes()).decode()


def execute(argv) -> int:
    """In the new process: run ``argv[0]`` as a program; ``argv[1]`` is the log."""
    import runpy
    import traceback
    import warnings
    file, log, *args = argv
    if sys.stdout is None:                         # a Windows app without a console
        sys.stdout = sys.stderr = open(log, "a", encoding="utf-8", buffering=1)
    else:
        for s in (sys.stdout, sys.stderr):
            s.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    system.prepare(log=False)
    if sys.platform == "win32":                    # lets processes of the program find its functions in the packaged app too
        from multiprocessing import spawn
        spawn.WINEXE = False
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")      # its figure appears in the window
    sys.argv = [file, *args]
    sys.path.insert(0, str(Path(file).parent))
    code = 0
    try:
        runpy.run_path(file, run_name="__main__")
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else int(bool(e.code))
        if isinstance(e.code, str):
            print(e.code)
    except BaseException as e:
        traceback.print_exc()
        code = 1
        if isinstance(e, ModuleNotFoundError) and e.name == "torch":
            print(NO_TORCH)
        elif isinstance(e, ImportError):
            print("\nThis program needs a package that the app does not include. Save it and run it with Python.")
    if "matplotlib.pyplot" in sys.modules:         # figures that the program showed but did not save
        plt = sys.modules["matplotlib.pyplot"]
        for i in plt.get_fignums():
            plt.figure(i).savefig(f"figure_{i}.png", dpi=150)
    sys.stdout.flush()
    return code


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
