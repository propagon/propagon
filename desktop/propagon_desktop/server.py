"""The local web server behind the window.

It listens on 127.0.0.1 only, on a free port, and answers calls that carry the
secret token of this window; other programs and web pages cannot use it.
"""
from __future__ import annotations

import json
import mimetypes
import secrets
import shutil
import socketserver
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import propagon

from . import engine, jobs
from .worker import Runner, Stopped

UI = Path(__file__).resolve().parent / "ui"
TYPES = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".woff2": "font/woff2"}
SETUP_TYPES = ("Propagon setup (*.toml;*.json;*.zip)",)
MAP_TYPES = ("Maps (*.geojson;*.json;*.osm;*.xml;*.obj;*.ply)",)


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

    def __init__(self, dialogs: Dialogs, open_path: str | None = None, maps_dir=None):
        self._dialogs, self._open_path = dialogs, open_path
        self._maps = Path(maps_dir or Path.home() / "Documents" / "Propagon" / "Maps")
        self._tmp = Path(tempfile.mkdtemp(prefix="propagon-"))
        self._results = None
        self._runner = Runner()
        self.is_dirty = False
        self._job = None

    @property
    def is_busy(self) -> bool:
        """True while a dataset is being made."""
        return bool(self._job and self._job.running)

    def shutdown(self):
        if self.is_busy:
            self._job.stop()
        self._runner.close()
        shutil.rmtree(self._tmp, ignore_errors=True)

    def hello(self):
        p, self._open_path = self._open_path, None
        return dict(version=propagon.__version__, sample=engine.sample_scene(), open=p)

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

    def place(self, lat, lon, radius):
        return engine.download_map(lat, lon, radius, self._maps)

    def run(self, setup):
        out = Path(tempfile.mkdtemp(prefix="run-", dir=self._tmp))
        try:
            r = self._runner.run(setup, out)
        except BaseException as e:
            shutil.rmtree(out, ignore_errors=True)
            if isinstance(e, Stopped):
                return dict(stopped=True)
            raise
        if self._results:
            shutil.rmtree(self._results, ignore_errors=True)
        self._results = out
        return r

    def stop(self):
        self._runner.stop()

    # datasets: folders that are filled part by part and can be continued
    def job_plan(self, spec):
        return jobs.plan(spec)

    def job_create(self, spec, name="propagon-dataset"):
        if self.is_busy:
            raise ValueError("a dataset is already being made")
        jobs.plan(spec)                            # say what is wrong before asking for a folder
        folder = self._dialogs.choose_folder()
        if not folder:
            return None
        self._job = jobs.Job(jobs.create(spec, _free(Path(folder) / Path(name).name)))
        return self._job.state()

    def job_open(self):
        if self.is_busy:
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
            page = (UI / "index.html").read_text(encoding="utf-8").replace("{{token}}", self.server.token)
            return self._send(200, page.encode(), "text/html")
        f = (UI / path.lstrip("/")).resolve()
        if UI not in f.parents or not f.is_file():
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
            fn = None if name.startswith("_") or name in ("shutdown", "is_dirty", "is_busy") else getattr(self.server.api, name, None)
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
