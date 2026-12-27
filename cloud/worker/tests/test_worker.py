"""The worker against a small stand-in for the server:  PYTHONPATH=cloud/worker:desktop:bot python -m pytest cloud/worker/tests"""
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from propagon_worker import __main__ as worker
from propagon_worker.catalog import catalog
from propagon_worker.client import Server

TX, RX = [dict(position=[0, 0, 10])], dict(positions=[[30, 5, 1.5]])
SETUP = dict(simulation=dict(model="raytrace", fc=28e9), scene=dict(city_grid=dict(n_x=2, n_y=2)), transmitters=TX, receivers=RX)
LIMITS = dict(seconds=60, memoryMb=3000, cores=1, fileMb=50)


@pytest.fixture
def run():
    """Runs one job with a real worker; returns the answer, the files and the calls that the server got."""
    calls, files, state = [], {}, dict(cancel=False)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            self.send(json.dumps(dict(cancel=state["cancel"])).encode())

        def do_PUT(self):
            files[self.path.split("name=")[1].replace("%2F", "/")] = self.rfile.read(int(self.headers["Content-Length"]))
            self.send(b"{}")

        def send(self, data):
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def go(spec, cancel=False, **limits):
        state["cancel"] = cancel
        w = worker.Worker(Server(f"http://127.0.0.1:{srv.server_port}", "secret-token", "w"), 1)
        w.work(dict(type="run", id="1", spec=spec, limits={**LIMITS, **limits}))
        return next(b for p, b in calls if p.endswith("/finish")), files
    yield go
    srv.shutdown()


def test_catalog_has_costs_for_every_study():
    c = catalog()
    json.dumps(c, allow_nan=False)
    assert {s["key"] for s in c["studies"]} == set(c["costs"]["studies"])
    for s in c["studies"]:
        assert set(c["costs"]["studies"][s["key"]]["fields"]) <= {f["key"] for f in s["fields"]}, s["key"]
    assert c["costs"]["channel"]["rays"]["link"] > 0


def test_run_keeps_a_setup_that_runs_anywhere(run, tmp_path):
    answer, files = run(dict(setup=dict(SETUP, scene=dict(map="chicago", center=[41.8685, -87.6244], radius_m=160))))
    assert answer["status"] == "done" and answer["usedMb"] > 50 and answer["free"] is False
    for name in ("setup.toml", "chicago_south_loop.geojson"):
        (tmp_path / name).write_bytes(files[name])
    again = subprocess.run([sys.executable, "-m", "propagon", "run", "setup.toml"], cwd=tmp_path, capture_output=True, text=True)
    assert again.returncode == 0, again.stderr
    assert json.loads(files["result.json"])["summary"]


def test_too_much_time(run):
    key = next(k for k, c in catalog()["costs"]["studies"].items() if c["seconds"] > 20)
    s = next(s for s in catalog()["studies"] if s["key"] == key)
    t = time.monotonic()
    answer, files = run(dict(study=key, values={f["key"]: f["value"] for f in s["fields"]}), seconds=3)
    assert answer["status"] == "failed" and "limit" in answer["error"] and "free" not in answer
    assert not files and time.monotonic() - t < 10


def test_too_much_memory_costs_nothing(run):
    answer, _ = run(dict(setup=SETUP), memoryMb=60)
    assert answer["status"] == "failed" and answer["free"] and "memory" in answer["error"].lower()


def test_wrong_settings_are_explained(run):
    answer, _ = run(dict(setup=dict(SETUP, simulation=dict(model="raytrace", fc=-1))))
    assert answer["status"] == "failed" and answer["free"] and answer["error"]


def test_stop(run):
    answer, files = run(dict(setup=SETUP), cancel=True)
    assert answer["status"] == "cancelled" and not files


def test_simulations_never_see_the_token(monkeypatch):
    monkeypatch.setenv("WORKER_TOKEN", "secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    assert "secret" not in worker.environment(2).values()


def test_ends_without_work(monkeypatch):
    monkeypatch.setattr(worker, "IDLE", 0.001)

    class Empty:
        def post(self, *a, **k): return {}
    t = threading.Thread(target=worker.Worker(Empty(), 1).loop, daemon=True)
    t.start()
    t.join(5)
    assert not t.is_alive()


class Page:
    """A server that has the given jobs for a notebook."""
    def __init__(self, jobs): self.jobs, self.answers, self.files = list(jobs), [], []

    def post(self, path, **b):
        if path == "/claim":
            return self.jobs.pop(0) if self.jobs else {}
        if path.endswith("/finish"):
            self.answers.append(b)
        return dict(cancel=False)

    def put_file(self, job, path, name): self.files.append(name)


def test_notebook_runs_what_waits_and_ends(monkeypatch, tmp_path, capsys):
    from propagon_worker import notebook
    job = dict(type="run", id="1", number=1, title="../My: street", page="https://x/e/1", spec=dict(setup=SETUP), needMb=300)
    page = Page([dict(job, limits=dict(LIMITS)), dict(job, id="2", limits=dict(LIMITS, fileMb=1e-5)), dict(job, id="3", needMb=1e6, limits=dict(LIMITS))])
    monkeypatch.setattr(notebook, "Server", lambda *a: page)
    assert notebook.run("https://x#pgn_abc", keep=str(tmp_path / "drive")) == 2
    first, second, third = page.answers
    assert first["status"] == second["status"] == "done" and "result.json" in page.files
    assert third["status"] == "failed" and "High-RAM" in third["error"]                 # it would end the whole notebook
    kept = [p.relative_to(tmp_path) for p in tmp_path.rglob("result.json")]
    assert kept and all(p.parts[0] == "drive" and ".." not in p.parts for p in kept)     # a title never leads out of the folder
    text = capsys.readouterr().out
    assert "https://x/e/1" in text and "Too large for your page" in text and "pgn_abc" not in text


def test_notebook_wants_a_connection_code():
    from propagon_worker import notebook
    with pytest.raises(SystemExit, match="connection code"):
        notebook.run("hello")


def test_notebook_file_is_complete():
    import ast
    from pathlib import Path
    nb = json.loads((Path(__file__).parents[2] / "colab" / "propagon_cloud.ipynb").read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse(c["source"])
            assert not c["outputs"]


@pytest.mark.parametrize("version, fits", [("9.1.0", False), ("9.0.10", False), ("9.1.1", True), ("9.2.0", True), ("10.0.0", True)])
def test_an_old_propagon_is_refused(monkeypatch, version, fits):
    import propagon
    monkeypatch.setattr(propagon, "__version__", version)
    if fits:
        worker.Worker(None, 1)
    else:
        with pytest.raises(SystemExit, match="9.1.1 or newer"):
            worker.Worker(None, 1)
