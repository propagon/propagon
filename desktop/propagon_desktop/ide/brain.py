"""Suggestions, signatures, documentation, jumps, problems and formatting for Python code.

jedi reads the code and the packages of the chosen environment without running the program;
ruff finds problems and formats. One process of its own answers one question at a time.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

NO_WINDOW = dict(creationflags=0x08000000) if sys.platform == "win32" else {}
MOST = 300                                         # suggestions sent to the window
RULES = "E9,F"                                     # mistakes only; taste is left to Format


def tool(name) -> str:
    """The program ``ruff`` or ``uv`` that comes with the app."""
    exe = name + (".exe" if sys.platform == "win32" else "")
    if getattr(sys, "frozen", False):
        return str(Path(sys._MEIPASS) / "tools" / exe)
    import sysconfig
    f = Path(sysconfig.get_path("scripts")) / exe
    return str(f) if f.exists() else exe


class Brain:
    """Lives in the process; remembers the last suggestions so that their documentation can be asked for."""

    def __init__(self):
        import jedi
        jedi.settings.case_insensitive_completion = True
        self.jedi, self._last, self._id, self._env = jedi, [], 0, {}

    def _environment(self, python):
        if python not in self._env:
            if python:
                # this Python reads jedi from inside the app: it must not leave compiled files there
                from propagon_desktop import system
                self._env[python] = self.jedi.create_environment(python, safe=False, env_vars=system.clean_env(dict(os.environ, PYTHONDONTWRITEBYTECODE="1")))
            else:
                from jedi.api.environment import InterpreterEnvironment
                self._env[python] = InterpreterEnvironment()
        return self._env[python]

    def _script(self, code, path=None, python=None, extra=()):
        folder = Path(path).parent if path else None
        project = self.jedi.Project(str(folder) if folder else str(Path.home() / ".propagon-none"), added_sys_path=[p for p in extra if p], smart_sys_path=bool(folder), load_unsafe_extensions=False)
        return self.jedi.Script(code, path=path or None, environment=self._environment(python), project=project)

    def complete(self, code, line, col, **k):
        names = self._script(code, **k).complete(line, col, fuzzy=False)
        self._last, self._id = names[:MOST], self._id + 1
        return dict(id=self._id, items=[(c.name_with_symbols if c.type == "param" else c.name, c.type, "", i) for i, c in enumerate(self._last)])

    def about(self, id, k, **_):
        if id != self._id:
            return None
        return _about(self._last[k])

    def signature(self, code, line, col, **k):
        found = self._script(code, **k).get_signatures(line, col)
        if not found:
            return None
        s = found[0]
        parts = [(s.name + "(", False)]
        for i, p in enumerate(s.params):
            parts += [(", ", False)] * bool(i) + [(p.to_string(), i == s.index)]
        text = _first(s.docstring(raw=True))
        return dict(signatures=[parts + [(")", False)]], text=text, line=s.bracket_start[0], col=s.bracket_start[1])

    def hover(self, code, line, col, **k):
        s = self._script(code, **k)
        found = s.help(line, col) or s.infer(line, col)
        return _about(found[0]) if found and found[0].type != "keyword" else None

    def define(self, code, line, col, **k):
        s = self._script(code, **k)
        for f in (s.goto(line, col, follow_imports=True, follow_builtin_imports=False), s.infer(line, col)):
            for d in f:
                if d.line and (d.module_path is None or d.module_path.suffix == ".py"):
                    return dict(path=str(d.module_path) if d.module_path else None, line=d.line, col=d.column, name=d.name)
        return None

    def rename(self, code, line, col, name, **k):
        if not name.isidentifier():
            raise ValueError(f"{name!r} is not a name that Python allows")
        files = self._script(code, **k).rename(line, col, new_name=name).get_changed_files()
        return {str(p) if p else "": f.get_new_code() for p, f in files.items()}

    def problems(self, code, path=None, **_):
        r = _ruff(["check", "--output-format", "json", "--select", RULES, "--exit-zero"], code, path)
        out = []
        for d in json.loads(r.stdout or "[]"):
            fix, a, b = d.get("fix"), d["location"], d["end_location"]
            out.append(dict(line=a["row"], col=a["column"] - 1, line2=b["row"], col2=b["column"] - 1, message=d["message"], code=d.get("code") or "",
                            severity="error" if not d.get("code") or d["code"].startswith(("E9", "F82", "invalid")) else "warning",
                            fix=dict(name="Fix", edits=[[e["location"]["row"], e["location"]["column"] - 1, e["end_location"]["row"], e["end_location"]["column"] - 1, e["content"]] for e in fix["edits"]]) if fix and fix["applicability"] == "safe" else None))
        return out

    def format(self, code, path=None, **_):
        r = _ruff(["format"], code, path)
        if r.returncode:
            raise ValueError("fix the marked errors first: " + r.stderr.strip().splitlines()[0][:200])
        return r.stdout

    def warm(self, **k):
        for text in ("import numpy as np\nnp.", "import propagon as pg\npg.", "import matplotlib.pyplot as plt\nplt."):
            try:
                self.complete(text, 2, len(text.split("\n")[1]), **k)
            except Exception:                      # an environment without that package
                pass


def _ruff(args, code, path):
    return subprocess.run([tool("ruff"), *args, "--no-cache", *([] if path else ["--isolated"]), "--stdin-filename", path or "program.py", "-"], input=code, capture_output=True, encoding="utf-8", timeout=20, **NO_WINDOW)


def _first(text, most=900):
    text = re.sub(r":\w+(?::\w+)*:`~?([^`]*)`", r"\1", text or "").replace("``", "").strip()   # plain words, no markup
    return text if len(text) <= most else text[:most].rsplit("\n", 1)[0] + "\n…"


def _about(c):
    raw = c.docstring(raw=True)
    full = c.docstring()
    head = full[:len(full) - len(raw)].strip() if raw and full.endswith(raw) else full if not raw else ""
    return dict(title=(head or f"{c.type} {c.name}")[:600], text=_first(raw, 2500))


def _serve(conn):
    from propagon_desktop import system
    from propagon_desktop.studies.pool import die_with_parent
    die_with_parent()
    system.prepare()
    brain = Brain()
    while True:
        try:
            name, args = conn.recv()
        except (EOFError, KeyboardInterrupt):
            return
        try:
            conn.send((True, getattr(brain, name)(**args)))
        except ValueError as e:
            conn.send((False, str(e)))
        except Exception as e:                     # code that is half written may confuse the reader
            print("suggestions:", name, type(e).__name__, e, file=sys.stderr)
            conn.send((None, ""))


class Client:
    """Questions from the window; the process starts with the first one and is replaced when it hangs."""

    def __init__(self):
        self._lock, self._proc = threading.Lock(), None

    def ask(self, question, timeout=25, **args):
        with self._lock:
            if self._proc is None or not self._proc.is_alive():
                ctx = mp.get_context("spawn")
                self._conn, child = ctx.Pipe()
                self._proc = ctx.Process(target=_serve, args=(child,), daemon=True)
                self._proc.start()
                child.close()
            try:
                self._conn.send((question, args))
                if not self._conn.poll(timeout):
                    raise EOFError
                ok, value = self._conn.recv()
            except (EOFError, OSError):
                self._proc.terminate()
                self._proc.join(5)
                self._proc = None
                return None
        if ok is False:
            raise ValueError(value)
        return value if ok else None

    def close(self):
        """Lets go of the environment's files; the next question starts a new process."""
        with self._lock:
            if self._proc is not None:
                self._proc.terminate()
                self._proc.join(5)
                self._proc = None
