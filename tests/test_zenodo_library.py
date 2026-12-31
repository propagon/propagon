"""tools/zenodo_library.py: joining indexes, packing zips, and the Zenodo calls
against a small stand-in server (no network)."""
import hashlib
import importlib
import json
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
zl = importlib.import_module("zenodo_library")

TOKEN = "secret-token-for-the-test"


def _entry(name, data, continent, **kw):
    return dict(name=name, file=f"{name}.pgs", bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                continent=continent, **kw)


def _library(tmp_path):
    files = {"alpha": b"a" * 300, "bravo": b"b" * 500, "charlie": b"c" * 400, "delta": b"d" * 100}
    cont = {"alpha": "Europe", "bravo": "Europe", "charlie": "Europe", "delta": "North America"}
    (tmp_path / "w").mkdir()
    for n, d in files.items():
        (tmp_path / "w" / f"{n}.pgs").write_bytes(d)
    scen = {n: _entry(n, d, cont[n]) for n, d in files.items()}
    return files, scen


def test_parts_keep_alphabetical_order_and_size(tmp_path):
    _, scen = _library(tmp_path)
    parts = zl.plan_parts(scen, "atlas-9", part_bytes=800)
    assert parts == {"atlas-9-europe-part1.zip": ["alpha", "bravo"], "atlas-9-europe-part2.zip": ["charlie"],
                     "atlas-9-north-america-part1.zip": ["delta"]}


def test_pack_checks_files_and_resumes(tmp_path):
    files, scen = _library(tmp_path)
    idx = tmp_path / "library_atlas-9.json"
    idx.write_text(json.dumps(dict(library="atlas-9", scenarios=scen)))
    out = tmp_path / "zen"
    parts = zl.pack(str(idx), [str(tmp_path / "w")], str(out), "atlas-9", part_gb=800e-9)
    assert sorted(p.name for p in out.iterdir()) == sorted(list(parts) + ["library_atlas-9.json", "zenodo_parts.json"])
    with zipfile.ZipFile(out / "atlas-9-europe-part1.zip") as z:
        assert z.read("bravo.pgs") == files["bravo"]
    assert json.loads((out / "zenodo_parts.json").read_text()) == parts
    stamp = (out / "atlas-9-europe-part1.zip").stat().st_mtime_ns
    zl.pack(str(idx), [str(tmp_path / "w")], str(out), "atlas-9", part_gb=800e-9)          # resumes: kept
    assert (out / "atlas-9-europe-part1.zip").stat().st_mtime_ns == stamp
    (tmp_path / "w" / "delta.pgs").write_bytes(b"x" * 100)                                 # same size, other bytes
    with pytest.raises(SystemExit, match="delta"):
        zl.pack(str(idx), [str(tmp_path / "w")], str(out), "atlas-9")


def test_join_adds_names_addresses_and_height_credits(tmp_path):
    _, scen = _library(tmp_path)
    one, two = dict(list(scen.items())[:2]), dict(list(scen.items())[2:])
    one["alpha"]["height_sources"] = {"eubucco-0.1": 0.5, "assumed": 0.5}
    two["delta"]["height_sources"] = {"plateau-2023": 0.9, "open-buildings-2023": 0.0, "height": 0.1}
    for i, part in enumerate((one, two)):
        (tmp_path / f"i{i}.json").write_text(json.dumps({"scenarios": part}))
    (tmp_path / "t.json").write_text(json.dumps(dict(library="atlas-2", license="ODbL-1.0", title="old",
                                                     attribution=["Buildings: map"], scenarios={})))
    doc = zl.join(str(tmp_path / "t.json"), [str(tmp_path / "i0.json"), str(tmp_path / "i1.json")], "atlas-9",
                  "New title", doi="10.5281/zenodo.9", built_with="propagon 9.3.0")
    assert doc["library"] == "atlas-9" and doc["n_scenarios"] == 4 and doc["license"] == "ODbL-1.0"
    assert doc["base_url"] == "https://github.com/propagon/propagon/releases/download/atlas-9"
    assert doc["index_url"].endswith("/atlas-9/library_atlas-9.json") and doc["built_with"] == "propagon 9.3.0"
    assert doc["attribution"][0] == "Buildings: map"
    assert any("EUBUCCO" in a for a in doc["attribution"]) and any("PLATEAU" in a for a in doc["attribution"])
    assert not any("Google" in a for a in doc["attribution"])                 # used by no building
    assert doc["total_bytes"] == sum(e["bytes"] for e in scen.values())
    with pytest.raises(SystemExit, match="more than one"):
        zl.join(str(tmp_path / "t.json"), [str(tmp_path / "i0.json")] * 2, "atlas-9", "t")


class _Fake(BaseHTTPRequestHandler):
    """Enough of Zenodo's REST API for the tool."""
    state: dict = {}

    def log_message(self, *a):
        pass

    def _send(self, code, doc=None):
        raw = json.dumps(doc or {}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n)

    def _auth(self):
        s = self.state
        s["auth"].add(self.headers.get("Authorization"))
        return self.headers.get("Authorization") == f"Bearer {TOKEN}"

    def do_POST(self):
        s, p = self.state, self.path
        if not self._auth():
            return self._send(403)
        self._body_raw = self._body()
        if p == "/api/records/100/versions":
            s["drafts"] += 1
            return self._send(201, {"id": "900"})
        if p == "/api/deposit/depositions":
            assert json.loads(self._body_raw) == {}
            s["drafts"] += 1
            s["dep"] = dict(access_right="open", prereserve_doi={"doi": "10.5281/zenodo.900", "recid": 900})
            return self._send(201, dict(id=900, state="unsubmitted", submitted=False, metadata=s["dep"]))
        if p.startswith("/api/deposit/depositions/800/actions/"):
            r, act = s["pub"], p.rsplit("/", 1)[1]
            s["acts"].append(act)
            if act == "publish":
                r["dep"] = r["new"]
            r.update(state="inprogress" if act == "edit" else "done", new=dict(r["dep"]))
            return self._send(201, dict(id=800, metadata=r["dep"]))
        if p == "/api/records/900/draft/files":
            for e in json.loads(self._body_raw):
                s["pending"].add(e["key"])
            return self._send(201, {})
        if p.startswith("/api/records/900/draft/files/") and p.endswith("/commit"):
            key = p.split("/")[-2]
            v = s["files"][key]
            return self._send(200, dict(key=key, size=len(v), checksum="md5:" + hashlib.md5(v).hexdigest()))
        if p == "/api/records/900/draft/pids/doi":
            s["doc"]["pids"] = {"doi": {"identifier": "10.5281/zenodo.900", "provider": "datacite"}}
            return self._send(201, s["doc"])
        return self._send(404)

    def do_DELETE(self):
        s, p = self.state, self.path
        if not self._auth():
            return self._send(403)
        key = p.rsplit("/", 1)[1]
        s["files"].pop(key, None)
        s["deleted"].append(key)
        return self._send(204)

    def do_GET(self):
        s, p = self.state, self.path
        if not self._auth():
            return self._send(403)
        if p == "/api/records/900/draft":
            return self._send(200, s["doc"])
        if p == "/api/deposit/depositions/800":
            return self._send(200, dict(id=800, state=s["pub"]["state"], submitted=True, metadata=s["pub"]["new"]))
        if p in ("/api/records/800", "/api/records/800/draft"):
            md = s["pub"]["dep" if "draft" not in p else "new"]
            return self._send(200, dict(metadata=dict(title=md["title"], description=md["description"], rights=[md["license"]],
                                                      additional_descriptions=[{"description": md["method"]}]),
                                        pids={"doi": {"identifier": md["doi"]}}, access={"record": "public"}))
        if p == "/api/files/bkt":
            return self._send(200, {"quota_size": s["quota"], "size": sum(len(v) for v in s["files"].values())})
        if p == "/api/records/900/draft/files":
            return self._send(200, {"entries": [dict(key=k, size=len(v), status="completed",
                                                     checksum="md5:" + hashlib.md5(v).hexdigest())
                                                for k, v in s["files"].items()]})
        if p == "/api/deposit/depositions/900":
            links = {"html": "https://zenodo.example/deposit/900"}
            if s["bucket"]:
                links["bucket"] = f"http://127.0.0.1:{s['port']}/api/files/bkt"
            return self._send(200, dict(id=900, state="unsubmitted", submitted=False, links=links, metadata=s["dep"]))
        return self._send(404)

    def do_PUT(self):
        s, p = self.state, self.path
        if not self._auth():
            return self._send(403)
        body = self._body()
        if p == "/api/deposit/depositions/800":
            s["pub"]["new"] = json.loads(body)["metadata"]
            return self._send(200, {})
        if p == "/api/deposit/depositions/900":
            md = json.loads(body)["metadata"]
            if "prereserve_doi" in md or isinstance(md.get("license"), dict):
                return self._send(500, {"message": "internal error"})
            s["dep"] = md
            return self._send(200, {"metadata": md})
        if p.startswith("/api/records/900/draft/files/") and p.endswith("/content"):
            key = p.split("/")[-2]
            assert key in s["pending"]
            s["puts"].append(key)
            s["files"][key] = body
            return self._send(200, {})
        if p.startswith("/api/files/bkt/"):
            key = p.rsplit("/", 1)[1]
            s["puts"].append(key)
            if sum(len(v) for k, v in s["files"].items() if k != key) + len(body) > s["quota"]:
                return self._send(400, {"message": "Bucket quota exceeded."})
            if key in s["fail_once"]:
                s["fail_once"].remove(key)
                return self._send(500, {"message": "try again"})
            s["files"][key] = body
            return self._send(201, dict(key=key, size=len(body), checksum="md5:" + hashlib.md5(body).hexdigest()))
        return self._send(404)


@pytest.fixture()
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    _Fake.state = dict(port=srv.server_address[1], drafts=0, files={}, puts=[], fail_once=set(), auth=set(),
                       bucket=True, pending=set(), deleted=[], quota=10 ** 9,
                       dep=dict(title="old", version=None, upload_type="dataset", license={"id": "odc-odbl"},
                                publication_date="2026-12-28", creators=[{"name": "Jalali, Jalal"}],
                                prereserve_doi={"doi": "10.5281/zenodo.900", "recid": 900}),
                       doc={"id": "900", "metadata": {"title": "old", "version": "atlas-2",
                                                      "rights": [{"id": "odc-odbl"}]},
                            "access": {"record": "public"}, "files": {"enabled": True},
                            "links": {"self_html": "https://zenodo.example/uploads/900"}})
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield _Fake.state, f"http://127.0.0.1:{srv.server_address[1]}/api"
    srv.shutdown()


def test_new_version_sets_fields_without_showing_the_token(server, tmp_path, capsys):
    state, api = server
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps(dict(title="Propagon Atlas 608", version="atlas-3", description="<p>new</p>",
                                    keywords=["6G", "ray tracing"],
                                    related=[dict(identifier="https://x/atlas-3", relation="isIdenticalTo",
                                                  resource_type="dataset", scheme="url", note="dropped")])))
    tok = tmp_path / "tok"
    tok.write_text(TOKEN + "\n")
    assert zl.main(["new-version", "--api", api, "--token-file", str(tok), "--record", "100",
                    "--metadata", str(meta)]) == 0
    md = state["dep"]
    assert (md["title"], md["version"], md["description"]) == ("Propagon Atlas 608", "atlas-3", "<p>new</p>")
    assert md["keywords"] == ["6G", "ray tracing"] and md["related_identifiers"] == [
        dict(identifier="https://x/atlas-3", relation="isIdenticalTo", resource_type="dataset", scheme="url")]
    assert md["license"] == "odc-odbl" and md["publication_date"] == "2026-12-28"       # the rest is kept
    assert md["creators"] == [{"name": "Jalali, Jalal"}] and state["drafts"] == 1
    out = capsys.readouterr().out
    assert "draft 900 made" in out and "https://zenodo.example/deposit/900" in out and "10.5281/zenodo.900" in out
    assert TOKEN not in out and TOKEN not in repr(zl.Zenodo(TOKEN, api))
    assert zl.main(["show", "--api", api, "--token-file", str(tok), "--draft", "900"]) == 0
    assert "bucket yes" in capsys.readouterr().out
    state["doc"]["files"] = [dict(key="a.zip", filesize=300), dict(key="zenodo_parts.json", filesize=20)]
    assert zl.main(["show", "--api", api, "--token-file", str(tok), "--draft", "900"]) == 0    # files as a list
    assert '"count": 2, "bytes": 320' in capsys.readouterr().out
    assert zl.doi_of({"id": 25701175, "metadata": {}}) == "10.5281/zenodo.25701175"


def test_upload_retries_skips_what_is_there_and_sends_changed_files(server, tmp_path, monkeypatch):
    state, api = server
    monkeypatch.setenv("ZENODO_TOKEN", TOKEN)
    d = tmp_path / "zen"
    d.mkdir()
    (d / "a.zip").write_bytes(b"1" * 2000)
    (d / "b.zip").write_bytes(b"2" * 1000)
    (d / "zenodo_parts.json").write_text("{}")
    (d / "c.zip.part").write_bytes(b"not finished")                            # left out
    state["fail_once"].add("a.zip")
    z = zl.Zenodo(TOKEN, api)
    assert zl.upload(z, "900", str(d), jobs=2, wait=0.01) == 0
    assert sorted(state["files"]) == ["a.zip", "b.zip", "zenodo_parts.json"]
    assert state["puts"].count("a.zip") == 2 and state["auth"] == {f"Bearer {TOKEN}"}
    n = len(state["puts"])
    assert zl.upload(z, "900", str(d), jobs=2) == 0 and len(state["puts"]) == n        # nothing to send again
    (d / "b.zip").write_bytes(b"3" * 1000)                                      # same size, other bytes
    assert zl.status(z, "900", str(d)) == 1
    assert zl.upload(z, "900", str(d), jobs=1) == 0 and state["puts"][-1] == "b.zip"
    assert state["files"]["b.zip"] == b"3" * 1000 and zl.status(z, "900", str(d)) == 0


def test_upload_without_a_bucket_and_when_the_draft_is_full(server, tmp_path):
    state, api = server
    d = tmp_path / "zen"
    d.mkdir()
    (d / "a.zip").write_bytes(b"1" * 2000)
    (d / "b.zip").write_bytes(b"2" * 1000)
    z = zl.Zenodo(TOKEN, api)
    state["quota"] = 2500
    assert zl.upload(z, "900", str(d), jobs=1, wait=0.01) == 1                  # a.zip fits, b.zip does not
    assert z.quota(z.bucket("900")) == (2500, 2000)
    assert sorted(state["files"]) == ["a.zip"] and state["puts"].count("b.zip") == 1   # not tried again
    state["bucket"] = False                                                     # the three steps instead
    (d / "a.zip").write_bytes(b"4" * 2000)
    assert zl.upload(z, "900", str(d), jobs=1, wait=0.01) == 0
    assert state["files"]["a.zip"] == b"4" * 2000 and state["deleted"] == ["a.zip"]
    assert zl.status(z, "900", str(d)) == 0


def test_new_record_and_its_doi_in_the_index(server, tmp_path, capsys):
    state, api = server
    tok = tmp_path / "tok"
    tok.write_text(TOKEN)
    text = Path(zl.__file__).parent / "zenodo" / "sat-1.json"
    assert zl.main(["new-record", "--api", api, "--token-file", str(tok), "--metadata", str(text)]) == 0
    want, md = json.loads(text.read_text(encoding="utf-8")), state["dep"]
    assert state["drafts"] == 1 and "prereserve_doi" not in md
    assert {k: md[k] for k in zl.FIELDS} == {k: want[k] for k in zl.FIELDS} and md["license"] == "odc-odbl"
    assert md["related_identifiers"] == want["related"] and set(want) == {*zl.FIELDS, "related"}
    out = capsys.readouterr().out
    assert "draft 900 made as a new record" in out and "DOI 10.5281/zenodo.900" in out and TOKEN not in out
    _, scen = _library(tmp_path)
    idx = tmp_path / "library_sky-9.json"
    idx.write_text(json.dumps(dict(library="sky-9", doi=None, scenarios=scen), indent=1) + "\n")
    find = [str(tmp_path / "w")]
    zl.pack(str(idx), find, str(tmp_path / "a"), "sky-9")
    assert (tmp_path / "a" / idx.name).read_bytes() == idx.read_bytes()
    zl.pack(str(idx), find, str(tmp_path / "b"), "sky-9", doi="10.5281/zenodo.900")
    assert (tmp_path / "b" / idx.name).read_text() == idx.read_text().replace("null", '"10.5281/zenodo.900"')


def test_correct_changes_only_the_named_fields(server, tmp_path, capsys, monkeypatch):
    state, api = server
    monkeypatch.setenv("ZENODO_TOKEN", TOKEN)
    old = dict(title="Library", description="old", method="made with 1.0", license="odc-odbl", doi="10.5281/zenodo.800")
    state.update(acts=[], pub=dict(dep=old, new=dict(old), state="done"))
    pub, meta = state["pub"], tmp_path / "m.json"

    def run(*more, **fields):
        meta.write_text(json.dumps(fields))
        state["acts"].clear()
        assert zl.main(["correct", "--api", api, "--record", "800", "--metadata", str(meta), *more]) == 0
        return state["acts"], capsys.readouterr().out

    text = dict(title="Library", description="new", method="made with 2.0")
    acts, out = run(**text)
    assert acts == ["edit"] and "changes additional_descriptions, description\n" in out and "not public yet" in out
    assert pub["dep"] == old and pub["new"] == dict(old, **text)
    acts, out = run("--publish", **text)                                        # goes on with the same edit
    assert acts == ["publish"] and "is public" in out and pub["dep"] == dict(old, **text)
    acts, out = run("--publish", **text)
    assert acts == ["edit", "discard"] and "has these texts already" in out
    pub.update(state="inprogress", new=dict(pub["dep"], title="Somebody's new title"))
    with pytest.raises(SystemExit, match="open edit that also changes title"):  # not ours to throw away
        run("--publish", description="newer")
    assert not state["acts"] and pub["new"]["title"] == "Somebody's new title"
    pub.update(state="done", new=dict(pub["dep"]))
    fields = zl.deposit_metadata
    monkeypatch.setattr(zl, "deposit_metadata", lambda md, m: dict(fields(md, m), license="cc-by-4.0"))
    with pytest.raises(SystemExit, match="left as it is: rights would change too"):
        run("--publish", description="newer")
    assert state["acts"] == ["edit", "discard"] and pub["dep"] == dict(old, **text)


def test_split_cuts_the_zips_that_the_draft_lacks(server, tmp_path, monkeypatch):
    state, api = server
    monkeypatch.setenv("ZENODO_TOKEN", TOKEN)
    files, scen = _library(tmp_path)
    idx = tmp_path / "library_atlas-9.json"
    idx.write_text(json.dumps(dict(library="atlas-9", scenarios=scen)))
    out, aside = tmp_path / "zen", tmp_path / "big"
    parts = zl.pack(str(idx), [str(tmp_path / "w")], str(out), "atlas-9", part_gb=1300e-9)
    assert parts == {"atlas-9-europe-part1.zip": ["alpha", "bravo", "charlie"], "atlas-9-north-america-part1.zip": ["delta"]}
    cut = ["split", "--api", api, "--draft", "900", "--dir", str(out), "--aside", str(aside), "--part-gb", "800e-9"]
    europe = (out / "atlas-9-europe-part1.zip").read_bytes()
    state["files"]["atlas-9-europe-part1.zip"] = europe                       # complete on the draft: kept
    assert zl.main(cut) == 0 and json.loads((out / "zenodo_parts.json").read_text()) == parts
    state["files"]["atlas-9-europe-part1.zip"] = europe[:-1]                  # broken off: cut, unless skipped
    assert zl.main(cut + ["--skip", "atlas-9-europe-part1.zip"]) == 0 and not aside.exists()
    assert zl.main(cut) == 0
    new = json.loads((out / "zenodo_parts.json").read_text())
    assert new == {"atlas-9-europe-part1a.zip": ["alpha", "bravo"], "atlas-9-europe-part1b.zip": ["charlie"],
                   "atlas-9-north-america-part1.zip": ["delta"]}
    for zname, names in new.items():
        with zipfile.ZipFile(out / zname) as z:
            assert z.testzip() is None and {n: z.read(f"{n}.pgs") for n in names} == {n: files[n] for n in names}
    assert sorted(p.name for p in out.iterdir()) == sorted(list(new) + ["library_atlas-9.json", "zenodo_parts.json"])
    assert [p.name for p in aside.iterdir()] == ["atlas-9-europe-part1.zip"]
    assert zl.main(cut) == 0 and json.loads((out / "zenodo_parts.json").read_text()) == new       # nothing more to cut
