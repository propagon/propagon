"""Use your page on Propagon Cloud from Python or a terminal. One file, needs only Python 3.10.

Make an API token on your account page, then::

    export PROPAGON_CLOUD_URL=https://...        # the address of the website
    export PROPAGON_CLOUD_TOKEN=pgn_...

    python propagon_cloud.py list
    python propagon_cloud.py run setup.toml --out results       # simulate on the server, get the files
    python propagon_cloud.py upload results --title "My drive"  # keep results made on this computer
    python propagon_cloud.py download RUN results
    python propagon_cloud.py export everything.zip

In Python::

    from propagon_cloud import Cloud
    cloud = Cloud()
    run = cloud.wait(cloud.start(cloud.study("Codes", "codes")))
    cloud.download(run["id"], "results")
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path


class CloudError(Exception):
    def __init__(self, status: int, body: dict):
        text = body.get("message", "The server gave no reason")
        super().__init__("; ".join(text) if isinstance(text, list) else text)
        self.status, self.body = status, body


class Cloud:
    def __init__(self, url: str | None = None, token: str | None = None):
        self.url = (url or os.environ["PROPAGON_CLOUD_URL"]).rstrip("/") + "/api"
        self._token = token or os.environ["PROPAGON_CLOUD_TOKEN"]

    def _open(self, method, path, data=None, kind="application/json", size=None):
        head = {"Authorization": f"Bearer {self._token}"}
        if data is not None:
            head["Content-Type"] = kind
        if size is not None:
            head["Content-Length"] = str(size)
        try:
            return urllib.request.urlopen(urllib.request.Request(self.url + path, data=data, method=method, headers=head), timeout=600)
        except urllib.error.HTTPError as e:
            try:
                body = json.load(e)
            except ValueError:
                body = {"message": f"HTTP {e.code}"}
            raise CloudError(e.code, body) from None

    def call(self, method: str, path: str, body=None):
        with self._open(method, path, None if body is None else json.dumps(body).encode()) as r:
            return json.load(r)

    # ---- experiments
    def experiments(self, search="") -> list[dict]:
        out, page = [], 0
        while True:
            r = self.call("GET", "/experiments?" + urllib.parse.urlencode({"search": search, "page": page}))
            out, page = out + r["items"], page + 1
            if len(out) >= r["total"] or not r["items"]:
                return out

    def setup(self, path, title: str | None = None) -> str:
        """An experiment from a setup file; a map file that it names is uploaded too. Returns its id."""
        path = Path(path)
        body = {"title": title or path.stem, "text": path.read_text(encoding="utf-8")}
        try:
            return self.call("POST", "/experiments/setup-file", body)["id"]
        except CloudError as e:
            if e.body.get("code") != "map_needed":
                raise
            return self.call("POST", "/experiments/setup-file", {**body, "map": self.map(path.parent / e.body["file"])})["id"]

    def study(self, title: str, study: str, **values) -> str:
        """An experiment with one of the link or system studies (``cloud.call("GET", "/catalog")`` lists them)."""
        return self.call("POST", "/experiments", {"title": title, "kind": "study", "spec": {"study": study, "values": values}})["id"]

    def map(self, path) -> str:
        path = Path(path)
        with open(path, "rb") as f, self._open("POST", "/maps?" + urllib.parse.urlencode({"name": path.name}), f, "application/octet-stream", path.stat().st_size) as r:
            return json.load(r)["id"]

    # ---- runs
    def start(self, experiment: str) -> str:
        return self.call("POST", f"/experiments/{experiment}/runs")["id"]

    def wait(self, run: str, show=None) -> dict:
        while True:
            r = self.call("GET", f"/runs/{run}")
            if show:
                show(r)
            if r["status"] not in ("queued", "running"):
                if r["status"] != "done":
                    raise RuntimeError(r["error"] or f"the run was {r['status']}")
                return r
            time.sleep(1)

    def download(self, run: str, folder) -> list[str]:
        """The files of a run, in ``folder``."""
        with self._open("GET", f"/runs/{run}/download") as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        z.extractall(folder)
        return z.namelist()

    def upload(self, folder, title: str | None = None, experiment: str | None = None, kpis: dict | None = None) -> str:
        """Stores a folder of results, or one file, made on this computer. Returns the id of the experiment."""
        folder = Path(folder)
        files = [folder] if folder.is_file() else sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith("."))
        if not files:
            raise ValueError(f"{folder} has no files")
        experiment = experiment or self.call("POST", "/experiments", {"title": title or folder.resolve().stem, "kind": "upload"})["id"]
        run = self.call("POST", f"/experiments/{experiment}/uploads")["id"]
        for p in files:
            name = p.name if folder.is_file() else p.relative_to(folder).as_posix()
            with open(p, "rb") as f:
                self._open("PUT", f"/runs/{run}/files?" + urllib.parse.urlencode({"name": name}), f, "application/octet-stream", p.stat().st_size).close()
        self.call("POST", f"/runs/{run}/finish", {"kpis": [[k, str(v)] for k, v in (kpis or {}).items()]})
        return experiment

    def export(self, path):
        """Everything you have stored, as one ZIP file."""
        with self._open("GET", "/export") as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="propagon_cloud.py", description="Your page on Propagon Cloud, from a terminal.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="your experiments")
    p.add_argument("search", nargs="?", default="")
    p = sub.add_parser("run", help="simulate a setup file on the server")
    p.add_argument("setup")
    p.add_argument("--title")
    p.add_argument("--out", help="folder for the results")
    p = sub.add_parser("upload", help="store results made on this computer")
    p.add_argument("folder")
    p.add_argument("--title")
    p.add_argument("--experiment", help="add them to this experiment")
    p = sub.add_parser("download", help="get the files of a run")
    p.add_argument("run")
    p.add_argument("folder")
    p = sub.add_parser("export", help="get everything as one ZIP file")
    p.add_argument("path")
    a = ap.parse_args(argv)
    try:
        cloud = Cloud()
        if a.cmd == "list":
            for e in cloud.experiments(a.search):
                print(e["id"], f"{e['runCount']:3d} runs ", e["title"])
        elif a.cmd == "run":
            run = cloud.start(cloud.setup(a.setup, a.title))
            r = cloud.wait(run, lambda r: print(f"\r{r['status']} {100 * r['progress']:.0f} %   ", end="", file=sys.stderr))
            print(file=sys.stderr)
            for k, v in r["kpis"]:
                print(f"{k}: {v}")
            if a.out:
                print(f"{len(cloud.download(run, a.out))} files in {a.out}")
        elif a.cmd == "upload":
            print(cloud.upload(a.folder, a.title, a.experiment))
        elif a.cmd == "download":
            print(f"{len(cloud.download(a.run, a.folder))} files in {a.folder}")
        else:
            cloud.export(a.path)
    except KeyError as e:
        print(f"{e.args[0]} is not set", file=sys.stderr)
        return 1
    except (CloudError, RuntimeError, OSError, ValueError) as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
