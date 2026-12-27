"""The calls to the server; only the standard library."""
from __future__ import annotations

import json
import os
import shutil
import urllib.error
import urllib.parse
import urllib.request


class Lost(Exception):
    """The server gave this job to another worker, or its owner deleted it."""


class Server:
    def __init__(self, url: str, token: str, worker: str, base: str = "/api/internal"):
        self.url, self.worker = url.rstrip("/") + base, worker
        self._head = {"Authorization": f"Bearer {token}"}

    def _open(self, method, path, data=None, head=None, timeout=30):
        r = urllib.request.Request(self.url + path, data=data, method=method, headers={**self._head, **(head or {})})
        try:
            return urllib.request.urlopen(r, timeout=timeout)
        except urllib.error.HTTPError as e:
            text = e.read(2000).decode(errors="replace")
            if e.code in (404, 409):
                raise Lost(text) from None
            try:
                text = json.loads(text)["message"]
            except (ValueError, KeyError, TypeError):
                pass
            raise RuntimeError(f"{text} ({e.code})" if e.code >= 500 else str(text)) from None

    def post(self, path, **body) -> dict:
        data = json.dumps(dict(body, worker=self.worker), allow_nan=False).encode()
        with self._open("POST", path, data, {"Content-Type": "application/json"}) as r:
            return json.load(r)

    def get_map(self, job: dict, folder: str) -> str:
        """Downloads the map of a job; returns its name in ``folder``."""
        with self._open("GET", f"/{job['type']}/{job['id']}/map?worker={urllib.parse.quote(self.worker)}", timeout=120) as r:
            # only the ending of the name is kept: it says how to read the file
            ending = os.path.splitext(urllib.parse.unquote(r.headers["X-Name"]))[1].lower()
            name = "map" + (ending if ending in (".geojson", ".json", ".osm", ".xml", ".obj", ".ply") else ".dat")
            with open(os.path.join(folder, name), "wb") as f:
                shutil.copyfileobj(r, f)
        return name

    def put_file(self, job: dict, path: str, name: str):
        q = urllib.parse.urlencode({"worker": self.worker, "name": name})
        with open(path, "rb") as f:
            self._open("PUT", f"/{job['type']}/{job['id']}/files?{q}", f, {
                "Content-Type": "application/octet-stream", "Content-Length": str(os.path.getsize(path))}, timeout=600).close()
