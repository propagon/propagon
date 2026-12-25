"""Goes through the whole server as a user would, over nginx:  python scripts/check.py

It needs the server of `./start.sh` on this computer. It invites two people with example.com addresses, runs three
simulations, tries what must not work, and deletes both accounts at the end."""
import hashlib
import http.cookiejar
import io
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
URL = next(x.split("=", 1)[1].strip() for x in (HERE / ".env").read_text().splitlines() if x.startswith("PUBLIC_URL="))
PASSWORD = "a long passphrase"
say = lambda *a: print(*a, flush=True)                  # noqa: E731


def compose(*a):
    return subprocess.run(["docker", "compose", *a], cwd=HERE, capture_output=True, text=True, check=True).stdout


class Person:
    def __init__(self, email):
        self.email, jar = email, http.cookiejar.CookieJar()
        self.web = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor(jar))

    def call(self, method, path, body=None, status=None, plain=False):
        raw = isinstance(body, bytes)
        r = urllib.request.Request(URL + path, method=method, data=body if raw or body is None else json.dumps(body).encode(),
                                   headers={"Origin": URL, "Content-Type": "application/octet-stream" if raw else "application/json"})
        try:
            with self.web.open(r, timeout=60) as a:
                code, data = a.status, a.read()
        except urllib.error.HTTPError as e:
            code, data = e.code, e.read()
        assert code == status if status else code < 300, f"{method} {path}: {code} {data[:300]}"
        return json.loads(data) if data[:1] in (b"{", b"[") and not plain else data

    def join(self):
        link = re.search(r"/welcome#(\S+)", compose("exec", "-T", "api", "npm", "run", "-s", "cli", "invite", self.email)).group(1)
        self.call("POST", "/api/auth/link/use", dict(token=link, password=PASSWORD, name="Check"))
        return self

    def run(self, title, kind, spec, **start):
        e = self.call("POST", "/api/experiments", dict(title=title, kind=kind, spec=spec))["id"]
        guess = self.call("POST", "/api/estimate", dict(kind=kind, spec=spec))["estimate"]
        r, t = self.call("POST", f"/api/experiments/{e}/runs", start)["id"], time.time()
        while (x := self.call("GET", f"/api/runs/{r}"))["status"] in ("queued", "running"):
            assert time.time() - t < 300, x
            time.sleep(0.5)
        assert x["status"] == "done", x
        say(f"{title}: {time.time() - t:.1f} s, {x['usedMb']} MB", f"(expected {guess['machines'][0]['time'][0]:.0f} to {guess['machines'][0]['time'][1]:.0f} s, {guess['work']['memoryMb']:.0f} MB)" if guess else "", x["kpis"][:1])
        return e, x


def main():
    stamp = int(time.time())
    a, b = Person(f"a{stamp}@example.com").join(), Person(f"b{stamp}@example.com").join()
    try:
        cat = a.call("GET", "/api/catalog")
        study = next(s for s in cat["studies"] if s["key"] == "ofdm") if any(s["key"] == "ofdm" for s in cat["studies"]) else cat["studies"][1]
        tx = [dict(position=[12, -20, 10])]
        a.run("3GPP links", "channel", dict(setup=dict(simulation=dict(model="3gpp", fc=28e9, scenario="UMi"), transmitters=tx, receivers=dict(positions=[[40, 60, 1.5]]))))
        e, r = a.run("Coverage", "channel", dict(setup=dict(simulation=dict(model="coverage", fc=3.5e9), scene=dict(map="chicago"), transmitters=tx, receivers=dict(grid=dict(x=[-150, 150, 40], y=[-150, 150, 40])))))
        a.run(study["title"], "study", dict(study=study["key"], values={f["key"]: f["value"] for f in study["fields"]}))
        for f in r["files"]:                       # through X-Accel-Redirect
            data = a.call("GET", f"/api/runs/{r['id']}/files/{f['id']}", plain=True)
            assert hashlib.sha256(data).hexdigest() == f["sha256"], f
        names = zipfile.ZipFile(io.BytesIO(a.call("GET", "/api/export"))).namelist()
        assert any(n == "Coverage/run 1/result.json" for n in names), names
        up = a.call("POST", "/api/experiments", dict(title="Uploaded", kind="upload"))["id"]
        run = a.call("POST", f"/api/experiments/{up}/uploads")["id"]
        a.call("PUT", f"/api/runs/{run}/files?name=big.bin", bytes(30_000_000))
        a.call("POST", f"/api/runs/{run}/finish", {})
        geo = json.dumps(dict(type="FeatureCollection", features=[dict(type="Feature", properties=dict(height=20), geometry=dict(type="Polygon", coordinates=[[[4.35, 50.84], [4.3505, 50.84], [4.3505, 50.8405], [4.35, 50.8405], [4.35, 50.84]]]))])).encode()
        m = a.call("POST", "/api/maps?name=house.geojson", geo)["id"]
        while (x := a.call("GET", f"/api/maps/{m}"))["status"] in ("queued", "running"):
            time.sleep(0.3)
        assert x["status"] == "done" and len(x["outline"]["buildings"]) == 1, x
        say("downloads, archive, upload and map: fine")

        f = r["files"][0]["id"]
        for path in (f"/api/experiments/{e}", f"/api/runs/{r['id']}", f"/api/runs/{r['id']}/files/{f}", f"/api/runs/{r['id']}/download", f"/api/maps/{m}"):
            b.call("GET", path, status=404)
        Person("").call("GET", "/api/experiments", status=401)
        for path in ("/api/internal/claim", "/api/internal/hello"):
            a.call("POST", path, dict(worker="x"), status=403)
        a.call("GET", "/_files/x", status=404)
        shell = 'python -c "import socket; socket.create_connection((\'db\', 5432), 3)"'
        assert subprocess.run(["docker", "compose", "exec", "-T", "worker", "sh", "-c", shell], cwd=HERE, capture_output=True).returncode, "the worker reaches the database"
        say("other people, workers' calls, files and database: closed")
    finally:
        for p in (a, b):
            p.call("DELETE", "/api/account", dict(password=PASSWORD))
    say("all is well")


if __name__ == "__main__":
    sys.exit(main())
