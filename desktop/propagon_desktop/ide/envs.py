"""Python environments of the Code workspace: the app's own Python, environments that the app
creates with uv (which also downloads Python itself), and environments that were there before."""
from __future__ import annotations

import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import propagon

from .. import system
from .brain import NO_WINDOW, tool

BUILT_IN = "Built in"
INSIDE = ("numpy", "matplotlib", "numba", "llvmlite", "pillow", "contourpy", "cycler", "fonttools", "kiwisolver", "packaging", "pyparsing", "python-dateutil", "six", "certifi")
PYTHONS = ("3.13", "3.12", "3.11", "3.10")
# what Propagon needs, and what most programs with figures need; numba has no packages for Intel Macs
BASE = ["numpy>=2", "matplotlib"]
EXTRAS = {"torch": ("PyTorch", ["torch"]), "numba": ("Numba, faster ray tracing", ["numba"]), "maps": ("Map downloads (pyarrow, shapely)", ["pyarrow", "shapely"]),
          "science": ("SciPy and pandas", ["scipy", "pandas"])}


def python_of(folder) -> Path:
    return Path(folder) / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


class Environments:
    def __init__(self, folder=None):
        self.root = Path(folder or system.data_dir())
        self._file = self.root / "environments.json"
        self._job, self._proc, self._log, self._error, self._stopped = None, None, "", None, False
        self._lock, self._numbers = threading.Lock(), itertools.count(1)
        try:
            self._state = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._state = {}
        self._state.setdefault("selected", BUILT_IN)
        self._state.setdefault("added", [])

    def _save(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self._file.write_text(json.dumps(self._state), encoding="utf-8")

    @property
    def folder(self) -> Path:
        return self.root / "environments"

    def _all(self) -> dict:
        out = {BUILT_IN: None}
        if self.folder.is_dir():
            out |= {d.name: d for d in sorted(self.folder.iterdir()) if python_of(d).exists()}
        for p in self._state["added"]:
            if python_of(p).exists():
                p = Path(p)
                name = p.name if p.name not in (".venv", "venv", "env") else f"{p.parent.name}/{p.name}"
                out[name if name not in out else str(p)] = p
        return out

    def state(self) -> dict:
        number = next(self._numbers)       # taken before the rest is read: of two states, the one with the smaller number is older
        envs = self._all()
        if self._state["selected"] not in envs:
            self._state["selected"] = BUILT_IN
        rows = [dict(name=n, path=str(p) if p else "", python=_version(p) if p else sys.version.split()[0], own=bool(p) and self.folder in p.parents) for n, p in envs.items()]
        return dict(number=number, environments=rows, selected=self._state["selected"], pythons=PYTHONS, extras=[[k, t, k == "numba" and not _intel_mac()] for k, (t, _) in EXTRAS.items() if k != "numba" or not _intel_mac()],
                    job=self._job, log=self._log[-20000:], error=self._error, stopped=self._stopped)

    def select(self, name):
        if name not in self._all():
            raise ValueError("this environment is not there any more")
        self._state["selected"] = name
        self._save()
        return self.state()

    def python(self, name=None) -> str | None:
        """The program of the chosen environment, or None for the app's own Python."""
        p = self._all().get(name or self._state["selected"])
        return str(python_of(p)) if p else None

    def add(self, folder):
        """An environment that exists already: its folder, or a project with one inside."""
        for f in (Path(folder), *(Path(folder) / n for n in (".venv", "venv", "env"))):
            if python_of(f).exists():
                if self.folder not in f.parents and str(f) not in self._state["added"]:
                    self._state["added"].append(str(f))
                    self._save()
                return self.select(next(n for n, p in self._all().items() if p == f))
        raise ValueError("there is no Python environment in this folder. Choose the folder that python -m venv or conda made")

    def remove(self, name):
        """Deletes an environment that the app made; only forgets any other one."""
        p = self._all().get(name)
        if p is None or self._job:
            raise ValueError("this environment can't be removed now")
        if self.folder in p.parents:
            _delete(p)
        else:
            self._state["added"].remove(str(p))
        if self._state["selected"] == name:
            self._state["selected"] = BUILT_IN
        self._save()
        return self.state()

    # what takes longer runs in the background, one job at a time
    def create(self, name, python="3.13", extras=(), packages=""):
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z0-9][\w .-]{0,40}", name) or name.endswith("."):
            raise ValueError("choose a name of letters, digits, spaces, dots and dashes")
        if name in self._all() or (self.folder / name).exists():
            raise ValueError(f"there is an environment {name!r} already")
        if python not in PYTHONS:
            raise ValueError("unknown Python version")
        env = self.folder / name
        want = BASE + [p for k in extras for p in EXTRAS[k][1]] + _specs(packages)

        def steps():
            self._run(["venv", "--python", python, str(env)])
            self._run(["pip", "install", "--python", str(python_of(env)), *_torch(want), *want])
            self._link(env)
            self._state["selected"] = name
            self._save()
        return self._start(f"Creating {name}", steps, undo=lambda: shutil.rmtree(env, ignore_errors=True))

    def install(self, name, packages):
        want, p = _specs(packages), self._all().get(name)
        if p is None:
            raise ValueError("packages can't be added to the built-in Python. Create an environment")
        if not want:
            raise ValueError("write the names of packages, such as scipy")
        return self._start("Installing " + " ".join(want), lambda: self._run(["pip", "install", "--python", str(python_of(p)), *_torch(want), *want]))

    def requirements(self, name, file):
        p = self._all().get(name)
        if p is None:
            raise ValueError("packages can't be added to the built-in Python. Create an environment")
        return self._start(f"Installing {Path(file).name}", lambda: self._run(["pip", "install", "--python", str(python_of(p)), "-r", str(file)]))

    def uninstall(self, name, package):
        p = self._all().get(name)
        if p is None:
            raise ValueError("the built-in Python can't be changed")
        return self._start(f"Removing {package}", lambda: self._run(["pip", "uninstall", "--python", str(python_of(p)), package]))

    def packages(self, name) -> list:
        p = self._all().get(name)
        if p is None:
            import importlib.metadata as md
            out = [("propagon", propagon.__version__)]
            for n in INSIDE:
                try:
                    out.append((n, md.version(n)))
                except md.PackageNotFoundError:
                    pass
            return sorted(out)
        r = subprocess.run([tool("uv"), "pip", "list", "--format", "json", "--python", str(python_of(p))], capture_output=True, encoding="utf-8", env=self._env(), timeout=60, **NO_WINDOW)
        if r.returncode:
            raise ValueError(r.stderr.strip()[-300:])
        return [(d["name"], d["version"]) for d in json.loads(r.stdout)]

    def freeze(self, name) -> str:
        return "".join(f"{n}=={v}\n" for n, v in self.packages(name))

    def cancel(self):
        self._stopped = bool(self._job)
        if self._proc:
            self._proc.terminate()
        return self.state()

    def close(self):
        if self._proc:
            self.cancel()

    def wait(self, seconds=600):
        end = time.time() + seconds
        while self._job and time.time() < end:
            time.sleep(0.1)
        return self.state()

    def _env(self):
        e = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(self.root / "python"), UV_CACHE_DIR=str(system.cache_dir() / "uv"), UV_NO_CONFIG="1", UV_NO_PROGRESS="1", NO_COLOR="1", UV_LINK_MODE="copy")
        for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
            e.pop(k, None)
        return system.clean_env(e)

    def _run(self, args):
        if self._stopped:
            raise InterruptedError
        self._log += "uv " + " ".join(shlex.quote(a) for a in args) + "\n"
        self._proc = subprocess.Popen([tool("uv"), *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", env=self._env(), **NO_WINDOW)
        for line in self._proc.stdout:
            self._log += line
        code, self._proc = self._proc.wait(), None
        if self._stopped:
            raise InterruptedError
        if code:
            raise RuntimeError(_reason(self._log))

    def _start(self, title, steps, undo=None):
        with self._lock:
            if self._job:
                raise ValueError("another change of an environment is still running")
            self._job, self._log, self._error, self._stopped = title, "", None, False

        def work():
            try:
                steps()
            except InterruptedError:
                if undo:
                    undo()
            except Exception as e:
                self._error = str(e)
                if undo:
                    undo()
            self._job = None
        threading.Thread(target=work, daemon=True).start()
        return self.state()

    def _link(self, env):
        """Lets the environment's Python import this app's Propagon, also outside the app."""
        for site in [env / "Lib" / "site-packages"] if sys.platform == "win32" else (env / "lib").glob("python*/site-packages"):
            (site / "propagon-app.pth").write_text(str(home()) + "\n", encoding="utf-8")

    def refresh(self):
        """After an update of the app: point the environments at the new Propagon."""
        for p in self._all().values():
            if p and self.folder in p.parents:
                try:
                    self._link(p)
                except OSError:
                    pass


def _delete(folder):
    for last in [False] * 20 + [True]:             # Windows frees the files of a stopped program a moment later
        try:
            return shutil.rmtree(folder)
        except FileNotFoundError:
            return None
        except OSError:
            if last:
                raise ValueError(f"{folder.name} is still in use by another program. Close it and try again") from None
            time.sleep(0.25)


def home() -> Path:
    """A folder that holds the propagon package and nothing else."""
    src = Path(propagon.__file__).resolve().parent
    if not getattr(sys, "frozen", False):
        return src.parent
    return _copy(src, system.data_dir() / "propagon", f"{propagon.__version__}-{src.stat().st_mtime:.0f}")


_COPYING = threading.Lock()


def _copy(src, root, version) -> Path:
    """A folder per version of the app, complete as soon as it has its name: a program may start at any moment."""
    dest = root / version
    with _COPYING:
        if not dest.exists():
            new = root / f"{version}.{os.getpid()}.new"
            shutil.rmtree(new, ignore_errors=True)
            shutil.copytree(src, new / "propagon")
            try:
                new.rename(dest)
            except OSError:                        # a second window was faster
                shutil.rmtree(new, ignore_errors=True)
            for old in root.iterdir():
                if old != dest and old.is_dir() and not old.name.endswith(".new"):
                    shutil.rmtree(old, ignore_errors=True)
    return dest


def _intel_mac():
    import platform
    return sys.platform == "darwin" and platform.machine() == "x86_64"


def _version(p):
    try:
        t = (Path(p) / "pyvenv.cfg").read_text(encoding="utf-8")
        return re.search(r"^version(?:_info)?\s*=\s*([\d.]+)", t, re.M).group(1).rstrip(".")
    except (OSError, AttributeError):
        return ""


def _specs(text):
    try:
        return [t for t in shlex.split(text.replace(",", " ") if "[" not in text else text) if t]
    except ValueError:
        raise ValueError("the list of packages has an open quote") from None


def _torch(want):
    """PyTorch for the graphics card of this computer, when there is one."""
    return ["--torch-backend", "auto"] if any(re.match(r"torch\b", w) for w in want) and sys.platform != "darwin" else []


def _reason(log):
    lines = [x for x in log.splitlines() if x.strip()]
    i = next((k for k in range(len(lines) - 1, -1, -1) if re.search(r"error|×", lines[k])), max(0, len(lines) - 3))
    return " ".join(x.strip(" ×╰─▶│") for x in lines[i:i + 5])[:500] or "uv ended with an error"
