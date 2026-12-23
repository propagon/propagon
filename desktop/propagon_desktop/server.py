"""The local web server behind the window.

It listens on 127.0.0.1 only, on a free port, and answers calls that carry the
secret token of this window; other programs and web pages cannot use it.
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import secrets
import shutil
import socketserver
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import propagon

from . import engine, jobs, scripts, system
from .history import History
from .ide import brain, envs
from .ide.files import Files
from .library import Library
from .twin import Twin
from .worker import Runner, Stopped

UI = Path(__file__).resolve().parent / "ui"
STUDIO = Path(propagon.__file__).resolve().parent / "twin" / "data"          # the page of the Twin workspace
TYPES = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".woff2": "font/woff2"}
TITLES = {"raytrace": "Ray tracing", "coverage": "Coverage map", "hybrid": "Ray tracing with 3GPP clusters", "3gpp": "3GPP TR 38.901",
          "tcsl": "Measurement-based"}
SETUP_TYPES = ("Propagon setup (*.toml;*.json;*.zip)",)
CODE_TYPES = ("Python program (*.py)", "All files (*.*)")
MAP_TYPES = ("Maps (*.geojson;*.json;*.osm;*.xml;*.obj;*.ply)",)
SITE_TYPES = ("Sites and maps (*.json;*.geojson;*.osm;*.xml;*.glb;*.gltf;*.obj;*.ply;*.stl)",)


ANSWER_WITHIN = 20      # seconds; the web view of macOS gives up on a request after 60


class Dialogs:
    """File dialogs of the window; the app replaces these with the system's."""

    def open_file(self, types) -> str | None:
        return None

    def save_file(self, name, types) -> str | None:
        return None

    def choose_folder(self) -> str | None:
        return None

    def quit(self):
        pass


class Api:
    """The calls of the window: each public method is ``/api/<name>``."""

    def __init__(self, dialogs: Dialogs, open_path: str | None = None, maps_dir=None, state_dir=None):
        self._dialogs, self._open_path = dialogs, open_path
        self._maps = Path(maps_dir or Path.home() / "Documents" / "Propagon" / "Maps")
        self._tmp = Path(tempfile.mkdtemp(prefix="propagon-"))
        self._state = Path(state_dir or system.data_dir())
        self._results = None
        self._runner = Runner()
        self._lab = Runner(warm=False)             # Link, System and Library
        self._studies = {}                         # the last result of each study
        self.library = Library(state_dir)
        self._script = self._console = None
        self._files = Files(Path(state_dir or system.data_dir()) / "code.json")
        self._envs, self._brain = envs.Environments(state_dir), brain.Client()
        self._twin = Twin(Path(state_dir or system.data_dir()) / "twin.json")
        self.is_dirty = False
        self._job = None
        self._history = History(Path(state_dir or system.data_dir()) / "runs")

    @property
    def is_busy(self) -> bool:
        """True while something runs that takes longer than a look: a dataset, a study or a program."""
        return bool(self._job and self._job.running) or self._lab.busy or bool(self._script and self._script.running) \
            or bool(self._envs.state()["job"]) or bool(self._console and self._console.running and self._console.state()["busy"])

    def refresh_environments(self):
        self._envs.refresh()

    def shutdown(self):
        if self._job and self._job.running:
            self._job.stop()
        if self._script:
            self._script.stop()
        self._close_console()
        self._envs.close()
        self._brain.close()
        self.library.pause()
        self._runner.close()
        self._lab.close()
        self._twin.close()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def hello(self):
        p, self._open_path = self._open_path, None
        return dict(version=propagon.__version__, sample=engine.sample_scene(), open=p)

    def look(self, look):
        """Remember light, dark or auto for the next start."""
        system.set_look(look, self._state)

    def dirty(self, dirty):
        self.is_dirty = bool(dirty)

    def quit(self):
        self.is_dirty = False
        self._dialogs.quit()

    def scene(self, scene):
        return engine.scene_info(scene)

    def toml(self, setup):
        return engine.toml(setup)

    def open(self, path=None):
        path = path or self._dialogs.open_file(SETUP_TYPES)
        if not path:
            return None
        setup = engine.open_setup(path, unpack_to=self._maps)
        # a zip is opened as a copy, so Save asks for a name
        is_zip = Path(path).suffix.lower() == ".zip"
        return dict(setup=setup, path=None if is_zip else str(path), name=Path(path).name)

    def save(self, setup, path=None, name="setup.toml"):
        path = path or self._dialogs.save_file(name, ("Propagon setup (*.toml)",))
        if not path:
            return None
        if Path(path).suffix.lower() not in (".toml", ".json"):
            path = str(path) + ".toml"
        engine.save_setup(setup, path)
        return dict(path=str(path))

    def mapfile(self):
        path = self._dialogs.open_file(MAP_TYPES)
        return engine.scene_from_file(path) if path else None

    def antenna(self, path=None):
        path = path or self._dialogs.open_file(("Antenna pattern (*.msi;*.pln;*.txt)",))
        return engine.antenna_file(path) if path else None

    # field measurements
    def measured_open(self, scene):
        from propagon import config

        from . import measured
        path = self._dialogs.open_file(("Measurements (*.csv;*.txt;*.tsv)",))
        return measured.read(path, config._scene({"scene": scene}, os.getcwd()).origin) if path else None

    def measured_compare(self, measured, cover):
        from .measured import compare
        return compare(measured, cover)

    def measured_save(self, measured, difference):
        from .measured import save
        path = self._dialogs.save_file("comparison.csv", ("Table (*.csv)",))
        if not path:
            return None
        save(path, measured, difference)
        return dict(path=str(path))

    def place(self, lat, lon, radius):
        return engine.download_map(lat, lon, radius, self._maps)

    def run(self, setup):
        out = Path(tempfile.mkdtemp(prefix="run-", dir=self._tmp))
        try:
            r = self._runner.run("setup", setup=setup, out_dir=str(out))
        except BaseException as e:
            shutil.rmtree(out, ignore_errors=True)
            if isinstance(e, Stopped):
                return dict(stopped=True)
            raise
        if self._results:
            shutil.rmtree(self._results, ignore_errors=True)
        self._results = out
        return self._keep(r, "channel", r["summary"]["model"], TITLES[r["summary"]["model"]], setup, out)

    def run_progress(self):
        return list(self._runner.progress)

    def stop(self):
        self._runner.stop()

    # Link and System: studies with a form
    def studies(self):
        from .studies import catalog
        return dict(studies=[s.describe() for s in catalog().values()], cores=os.cpu_count() or 1)

    def study(self, key, values, cores=None, setup=None):
        out = Path(tempfile.mkdtemp(prefix="study-", dir=self._tmp))
        try:
            r = self._lab.run("study", key=key, values=values, cores=cores, setup=setup, out=str(out))
        except BaseException as e:
            shutil.rmtree(out, ignore_errors=True)
            if isinstance(e, Stopped):
                return dict(stopped=True)
            raise
        self._took(key, r, out)
        return self._keep(r, r["group"], key, r["title"], values, *([out] if r["files"] else []))

    def _took(self, key, r, folder=None):
        """The result that Save results saves from now on, with the folder of its files."""
        old = self._studies.get(key)
        self._studies[key] = (r, folder)
        if old and old[1]:
            shutil.rmtree(old[1], ignore_errors=True)

    def _keep(self, r, *about):
        """A full disk must not cost the user the result."""
        group, key, title, settings, *files = about
        try:
            return dict(r, run=self._history.add(group, key, title, settings, r, *files))
        except OSError:
            traceback.print_exc()
            return dict(r, run=None)

    # finished runs
    def runs(self):
        return self._history.list()

    def run_get(self, run):
        return self._history.get(run)

    def run_open(self, run):
        """The same, and what Save results saves is this run's from now on."""
        r = self._history.get(run)
        if r["group"] == "channel":
            old, src, self._results = self._results, self._history.files(run), None
            if src:
                self._results = Path(tempfile.mkdtemp(prefix="run-", dir=self._tmp))
                shutil.copytree(src, self._results, dirs_exist_ok=True)
            if old:
                shutil.rmtree(old, ignore_errors=True)
        else:
            src, copy = self._history.files(run), None
            if src:
                copy = Path(tempfile.mkdtemp(prefix="study-", dir=self._tmp))
                shutil.copytree(src, copy, dirs_exist_ok=True)
            self._took(r["key"], r["result"], copy)
        return r

    def run_picture(self, run, data):
        self._history.picture(run, data)

    def run_change(self, run, name=None, keep=None):
        self._history.change(run, name, keep)
        return self.runs()

    def run_remove(self, runs):
        self._history.remove(runs)
        return self.runs()

    def report_save(self, html, name="report"):
        path = self._dialogs.save_file(re.sub(r"[^\w .-]+", "", name).strip() + ".html", ("Report (*.html)",))
        if not path:
            return None
        path = path if Path(path).suffix.lower() in (".html", ".htm") else str(path) + ".html"
        Path(path).write_text(html, encoding="utf-8")
        return dict(path=path)

    def study_progress(self):
        return list(self._lab.progress)

    def study_stop(self):
        self._lab.stop()

    def study_file(self, key, field):
        from .studies import catalog
        return self._dialogs.open_file((next(f["kind"] for f in catalog()[key].fields if f["key"] == field and f["type"] == "file"),))

    def study_save(self, key):
        from .studies import save
        folder = self._dialogs.choose_folder() if key in self._studies else None
        if not folder:
            return None
        dest = _free(Path(folder) / f"propagon-{key}")
        return dict(path=str(dest), files=len(save(self._studies[key][0], dest, self._studies[key][1])))

    # the city library
    def cities(self):
        return self.library.cities()

    def city_state(self):
        return self.library.state()

    def city_choose(self, what):
        return self.library.choose(what)

    def city_get(self, names):
        return self.library.get(names)

    def city_cancel(self):
        return self.library.cancel()

    def city_remove(self, name):
        return self.library.remove(name)

    def city_view(self, name, carrier=None, site=-1):
        try:
            return self._lab.run("city", name=name, carrier=carrier, site=site)
        except Stopped:
            return dict(stopped=True)

    def city_dataset(self, name, spec):
        folder = self._dialogs.choose_folder()
        if not folder:
            return None
        try:
            return self._lab.run("city-dataset", name=name, folder=str(_free(Path(folder) / f"{name}-channels")), spec=spec)
        except Stopped:
            return dict(stopped=True)

    def city_setup(self, name):
        return self._lab.run("city-setup", name=name, folder=str(self._maps))

    # Code: the examples and the user's programs
    def examples(self):
        return scripts.examples()

    def example(self, path):
        return scripts.example(path)

    def code_session(self):
        return dict(self._files.session(), home=str(Path.home()))

    def code_keep(self, tabs, active):
        self._files.keep(tabs, active)

    def code_folder(self, choose=True):
        """Open a project folder, or look again at the one that is open."""
        folder = self._dialogs.choose_folder() if choose else None
        if folder:
            self._files.open_folder(folder)
            self._close_console()
        return self._files.tree()

    def code_close_folder(self):
        self._close_console()
        return self._files.open_folder(None)

    def code_open(self):
        path = self._dialogs.open_file(CODE_TYPES)
        if not path:
            return None
        self._files.allow(path)
        return self._files.read(path)

    def code_read(self, path):
        return self._files.read(path)

    def code_new(self, name, folder=None):
        return self._files.create(folder, name)

    def code_save(self, text, path=None, name="program.py", time=None):
        if not path:
            path = self._dialogs.save_file(name, CODE_TYPES)
            if not path:
                return None
            path = path if Path(path).suffix else str(path) + ".py"
            self._files.allow(path)
        return self._files.write(path, text, time)

    # suggestions, documentation, problems
    def code_ask(self, question, **args):
        if question not in ("complete", "about", "signature", "hover", "define", "rename", "problems", "format", "warm"):
            raise ValueError("unknown question")
        root = self._files.root
        out = self._brain.ask(question, python=self._envs.python(), extra=[str(envs.home()), str(root) if root else ""], **args)
        if question == "define" and out and out["path"]:
            self._files.allow(out["path"], look=True)
        return out

    # environments
    def env_state(self):
        return self._envs.state()

    def env_select(self, name):
        self._close_console()
        return self._envs.select(name)

    def env_create(self, name, python="3.13", extras=(), packages=""):
        return self._envs.create(name, python, extras, packages)

    def env_add(self):
        folder = self._dialogs.choose_folder()
        if folder:
            self._close_console()
            return self._envs.add(folder)
        return None

    def _release(self, name):
        """Windows doesn't change or delete files of an environment that is in use."""
        if self._script and self._script.running and self._envs.state()["selected"] == name:
            raise ValueError("a program is still running in this environment. Stop it first")
        if self._envs.state()["selected"] == name:
            self._close_console()
        self._brain.close()

    def env_install(self, name, packages):
        self._release(name)
        return self._envs.install(name, packages)

    def env_requirements(self, name):
        path = self._dialogs.open_file(("Package list (*.txt)",))
        if path:
            self._release(name)
            return self._envs.requirements(name, path)
        return None

    def env_uninstall(self, name, package):
        self._release(name)
        return self._envs.uninstall(name, package)

    def env_packages(self, name):
        return self._envs.packages(name)

    def env_save(self, name):
        path = self._dialogs.save_file("requirements.txt", ("Package list (*.txt)",))
        if path:
            Path(path).write_text(self._envs.freeze(name), encoding="utf-8")
        return dict(path=path) if path else None

    def env_remove(self, name):
        self._release(name)
        return self._envs.remove(name)

    def env_cancel(self):
        return self._envs.cancel()

    # running
    def code_run(self, name, code, args="", path=None, breaks=None):
        if self._script and self._script.running:
            raise ValueError("a program is already running")
        try:
            compile(code, name, "exec")            # shown at once, with its line
        except SyntaxError as e:
            raise ValueError(f"line {e.lineno}: {e.msg}") from None
        if path:
            self._files.read(path)                 # refuses what the user did not open
        new = scripts.Script(tempfile.mkdtemp(prefix="code-", dir=self._tmp), name, code, args, path, self._envs.python(), breaks)
        self._script, self._old = new, self._script
        if self._old:
            shutil.rmtree(self._old.box.parent, ignore_errors=True)
        return new.state()

    def code_state(self):
        return self._script.state() if self._script else None

    def code_answer(self, text, console=False):
        p = self._console if console else self._script
        if p and p.running:
            p.send(text=text)

    def code_go(self, how, breaks=None):
        if how not in ("go", "over", "into", "out"):
            raise ValueError("unknown step")
        if self._script and self._script.running:
            self._script.go(how, breaks)

    def code_look(self, level=None, code=None):
        """While the program waits: show another level of its calls, or evaluate ``code`` there."""
        if self._script and self._script.running:
            self._script.send(**(dict(level=int(level)) if code is None else dict(code=str(code))))

    def code_stop(self):
        if self._script:
            self._script.stop()
        return self.code_state()

    def code_picture(self, name, console=False):
        return (self._console if console else self._script).picture(name)

    def code_export(self):
        folder = self._dialogs.choose_folder() if self._script else None
        if not folder:
            return None
        dest = _free(Path(folder) / f"{self._script.file.stem}-results")
        for name, f in {"output.txt": self._script.log, self._script.file.name: self._script.file, **self._script.files()}.items():
            to = dest / name
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, to)
        return dict(path=str(dest), files=sum(f.is_file() for f in dest.rglob("*")))

    # the console
    def console_run(self, code, line=1, name="<console>"):
        if not self._console or not self._console.running:
            self._close_console()
            root = self._files.root
            self._console = scripts.Console(tempfile.mkdtemp(prefix="console-", dir=self._tmp), self._envs.python(), str(root) if root else None)
        self._console.code(code, line, name)
        return self._console.state()

    def console_state(self):
        return self._console.state() if self._console else None

    def console_interrupt(self):
        if self._console:
            self._console.interrupt()
        return self.console_state()

    def console_restart(self):
        self._close_console()

    def _close_console(self):
        if self._console:
            self._console.stop()
            shutil.rmtree(self._console.box.parent, ignore_errors=True)
            self._console = None

    # Twin: the calls of the studio's page, and the files that the window opens and saves for it
    def twin(self, name, args=None):
        return self._twin.call(name, args)

    def twin_file(self):
        return self._twin.ask("file")

    def twin_new(self, sample=False):
        return self._twin.ask("new", sample=bool(sample))

    def twin_setup(self, setup):
        return self._twin.ask("setup", setup=setup)

    def twin_open(self):
        path = self._dialogs.open_file(SITE_TYPES)
        return self._twin.ask("load", path=path) if path else None

    def twin_place(self, lat, lon, radius):
        return self._twin.ask("load", path=engine.download_map(lat, lon, radius, self._maps)["osm"], name=f"{float(lat):.4f}, {float(lon):.4f}")

    def twin_save(self, other=False):
        f, path = self._twin.ask("file"), None
        if other or not f["name"]:
            path = self._dialogs.save_file(f["name"] or f["suggested"], ("Propagon site (*.json)",))
            if not path:
                return None
            if Path(path).suffix.lower() != ".json":
                path = str(path) + ".json"
        return self._twin.ask("save", path=path)

    # datasets: folders that are filled part by part and can be continued
    def job_plan(self, spec):
        return jobs.plan(spec)

    def job_create(self, spec, name="propagon-dataset"):
        if self._job and self._job.running:
            raise ValueError("a dataset is already being made")
        jobs.plan(spec)                            # say what is wrong before asking for a folder
        folder = self._dialogs.choose_folder()
        if not folder:
            return None
        self._job = jobs.Job(jobs.create(spec, _free(Path(folder) / Path(name).name)))
        return self._job.state()

    def job_open(self):
        if self._job and self._job.running:
            raise ValueError("a dataset is already being made")
        folder = self._dialogs.choose_folder()
        if not folder:
            return None
        self._job = jobs.Job(folder)
        return self._job.state()

    def job_continue(self):
        if self._job and not self._job.running:
            self._job = jobs.Job(self._job.folder)
        return self.job_state()

    def job_stop(self):
        if self._job:
            self._job.stop()
        return self.job_state()

    def job_state(self):
        return self._job.state() if self._job else None

    def export(self, name="propagon-results"):
        if not self._results:
            raise ValueError("there are no results to save yet")
        folder = self._dialogs.choose_folder()
        if not folder:
            return None
        dest = _free(Path(folder) / Path(name).name)
        shutil.copytree(self._results, dest)
        return dict(path=str(dest), files=sum(f.is_file() for f in dest.rglob("*")))


def _free(path: Path) -> Path:
    """``path``, or the same with a number: never write over an earlier folder."""
    n, free = 1, path
    while free.exists():
        n += 1
        free = path.with_name(f"{path.name}-{n}")
    return free


class Call:
    """One call of the window, in a thread of its own. Runs, downloads and open file
    dialogs can take longer than a request may, so the page asks again until it is done."""

    def __init__(self, fn, args):
        self._fn, self._args, self.answer = fn, args, None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            self.answer = dict(result=self._fn(**self._args))
        except Exception as e:
            traceback.print_exc()
            text = str(e) or type(e).__name__
            self.answer = dict(error=text[0].upper() + text[1:] + ("" if text.endswith((".", "!", "?")) else "."))

    def wait(self, seconds):
        self._thread.join(seconds)
        return self.answer


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, api: Api, port: int = 0):
        self.api, self.token, self.calls = api, secrets.token_urlsafe(24), {}
        super().__init__(("127.0.0.1", port), Handler)

    def server_bind(self):
        # without HTTPServer's reverse name lookup, which can take half a minute on macOS
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/?t={self.token}"

    def start(self):
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body: bytes, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind + ("; charset=utf-8" if kind.startswith(("text/", "application/json")) else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        # 'unsafe-eval': pywebview reaches the page through eval
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self' 'unsafe-eval'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _own_host(self) -> bool:                   # refuses other host names (DNS rebinding)
        return self.headers.get("Host") == "127.0.0.1:%d" % self.server.server_address[1]

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if not self._own_host():
            return self._send(403, b"{}")
        if path == "/":
            if not secrets.compare_digest(query, "t=" + self.server.token):
                return self._send(403, b"{}")
            page = (UI / "index.html").read_text(encoding="utf-8").replace("{{token}}", self.server.token).replace("{{look}}", system.look(self.server.api._state))
            return self._send(200, page.encode(), "text/html")
        root = STUDIO if path.startswith("/twin/") else UI
        f = (root / path.removeprefix("/twin/").lstrip("/")).resolve()
        if root not in f.parents or not f.is_file():
            return self._send(404, b"{}")
        kind = TYPES.get(f.suffix) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        self._send(200, f.read_bytes(), kind)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        name = self.path.removeprefix("/api/")
        if not self._own_host() or not secrets.compare_digest(self.headers.get("X-Propagon-Token", ""), self.server.token):
            return self._send(403, b'{"error": "not allowed"}')
        args, calls = json.loads(body or b"{}"), self.server.calls
        if name == "wait":
            key = args.get("call")
            call = calls.get(key)
        else:
            fn = None if name.startswith("_") or name in ("shutdown", "is_dirty", "is_busy", "library") else getattr(self.server.api, name, None)
            key, call = secrets.token_hex(8), Call(fn, args) if callable(fn) else None
        if call is None:
            return self._send(404, b'{"error": "unknown call"}')
        out = call.wait(ANSWER_WITHIN)
        if out is None:
            calls[key] = call
            out = dict(pending=key)
        else:
            calls.pop(key, None)
        self._send(200, json.dumps(out, allow_nan=False).encode())
