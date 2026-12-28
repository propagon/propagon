"""Community places in the scenario library (9.1): the upload check, the index entry, search and load."""
import hashlib
import io
import json
import warnings
import zipfile

import numpy as np
import pytest

import propagon as pg
from propagon import atlas
from propagon.atlas import community
from propagon.config import main

warnings.filterwarnings("ignore", message=".*extrapolated.*")

ORCID = "0000-0002-1825-0097"          # the example iD of ORCID's documentation


@pytest.fixture(scope="module")
def upload(tmp_path_factory):
    sc = pg.city_grid(2, 2, block=40.0, street=20.0)
    sc.add_object(pg.objects.car(position=(5.0, -30.0, 0.0), velocity=(10.0, 0, 0)))
    bs = np.array([[-45.0, -45.0, 60.0], [45.0, 45.0, 55.0]])
    g = atlas.user_grid(sc, 50.0, spacing=10.0)
    s = atlas.trace_scenario("unit-town", sc, {"bs": atlas.DeviceSet("bs", bs, "bs")},
                             {"grid": g, "bs": atlas.DeviceSet("bs", bs, "bs")}, [3.5e9, 28e9],
                             pairs=[("bs", "grid"), ("bs", "bs")], max_depth=2, scattering=False, max_paths=16,
                             meta=dict(city="Testville", country="Nowhere", continent="Europe", environment="urban"))
    return s.save(tmp_path_factory.mktemp("community") / "unit-town")


def _record(path, licence="cc-by-4.0", creator="Doe, Jane", orcid=ORCID, md5=None, key="unit-town.pgs"):
    data = open(path, "rb").read()
    return {"id": 4242, "doi": "10.5281/zenodo.4242", "access": {"record": "public", "files": "public"},
            "metadata": {"license": {"id": licence}, "creators": [{"name": creator, "orcid": orcid,
                                                                   "affiliation": "Test University"}]},
            "files": [{"key": key, "size": len(data), "checksum": "md5:" + (md5 or hashlib.md5(data).hexdigest())}]}


def _entry(path, **kw):
    rec = kw.pop("record", None) or _record(path)
    return community.community_entry(path, 4242, record=rec, lat=0.0003, lon=0.0004, **kw), rec


def _rewrite(src, dst, change=None, add=None, drop=(), fix=True, manifest=None):
    """A copy of a scenario file with members changed, added or left out (checksums made to match)."""
    change, add = dict(change or {}), dict(add or {})
    with zipfile.ZipFile(src) as z:
        man = json.loads(z.read("manifest.json"))
        members = {n: z.read(n) for n in z.namelist() if n != "manifest.json" and n not in drop}
    for n, f in change.items():
        a = np.lib.format.read_array(io.BytesIO(members[n + ".npy"]))
        buf = io.BytesIO()
        np.lib.format.write_array(buf, f(a), allow_pickle=True)
        members[n + ".npy"] = buf.getvalue()
        if fix:
            man["checksums"][n] = hashlib.sha256(buf.getvalue()).hexdigest()
    if manifest:
        manifest(man)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in {**members, **add}.items():
            z.writestr(n, b)
        z.writestr("manifest.json", json.dumps(man))
    return str(dst)


def _failed(rep):
    return {c["check"]: c["detail"] for c in rep["checks"] if not c["ok"]}


def test_a_good_file_passes_every_check(upload):
    rep = community.check_upload(upload, links=50, seed=1)
    assert rep["ok"], community.format_report(rep)
    assert [c["check"] for c in rep["checks"]] == ["Format", "Contents", "Traced again"]
    r = rep["retrace"]
    assert r["links"] == 50 and r["worst_db"] == 0.0 and r["same_type"] == 50 and r["seed"] == 1
    assert set(r["carriers_ghz"]) <= {3.5, 28.0}
    assert "All checks passed." in community.format_report(rep)


def test_links_edited_by_hand_fail_the_second_trace(upload, tmp_path):
    bad = _rewrite(upload, tmp_path / "louder.pgs", {"paths/bs/grid/28GHz/a": lambda a: a * 1.5,
                                                     "paths/bs/grid/3.5GHz/a": lambda a: a * 1.5,
                                                     "paths/bs/bs/28GHz/a": lambda a: a * 1.5,
                                                     "paths/bs/bs/3.5GHz/a": lambda a: a * 1.5})
    rep = community.check_upload(bad, links=20, seed=2)
    assert not rep["ok"] and set(_failed(rep)) == {"Traced again"}
    assert rep["retrace"]["worst_db"] == pytest.approx(20 * np.log10(1.5), abs=1e-3)
    # the second trace needs the version that made the file
    old = _rewrite(upload, tmp_path / "old.pgs", manifest=lambda m: m.update(created_by="propagon 8.0.0"))
    rep = community.check_upload(old, links=5)
    assert "pip install propagon==8.0.0" in _failed(rep)["Traced again"]
    # versions whose ray tracer gives the same paths check each other's files
    same = _rewrite(upload, tmp_path / "same.pgs", manifest=lambda m: m.update(created_by=f"propagon {community.SAME_PATHS}"))
    assert community.check_upload(same, links=5, seed=3)["ok"]


def test_the_second_trace_tries_the_walls_of_the_whole_group(tmp_path):
    # Receiver A sees the low wall only by way of the ground. B sees it directly, and as both are
    # traced together, the wall is also tried with the ground for A. Alone, A would miss that path.
    s = pg.Scene()
    s.add_building([[10, -3], [12, -3], [12, 3], [10, 3]], height=3.0)
    for i in range(70):                     # far away, but too many faces to try every pair of them
        x, y = 300 + 12 * (i % 10), 300 + 12 * (i // 10)
        s.add_building([[x, y], [x + 6, y], [x + 6, y + 6], [x, y + 6]], height=5.0)
    tx, rx = np.array([[0.0, 0.0, 10.0]]), np.array([[7.0, 0.0, 1.5], [8.5, 0.0, 1.5]])
    sc = atlas.trace_scenario("low-wall", s, {"bs": atlas.DeviceSet("bs", tx, "bs")},
                              {"grid": atlas.DeviceSet("grid", rx, "ue")}, [28e9], max_depth=2, n_rays=0,
                              diffraction=False, scattering=False,
                              meta=dict(city="Testville", country="Nowhere", continent="Europe", environment="urban"))
    path = sc.save(tmp_path / "low-wall")
    assert atlas.load(path).meta["rx_chunk"] == 500
    alone = sc.make_tracer().trace(tx[0], rx[:1], 28e9)
    assert int(np.sum(alone.valid[0])) == 2 and np.diff(sc.link_arrays("bs", "grid", 28e9)["offsets"])[0] == 3
    rep = community.check_upload(path, links=1, seed=1)               # seed 1 picks A alone
    assert rep["ok"], _failed(rep)
    assert rep["retrace"]["links"] == 1 and rep["retrace"]["worst_db"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("how, words", [
    ("extra", "members other than manifest.json"),
    ("climb", "unsafe member names"),
    ("pickle", "cannot read it"),
    ("checksum", "cannot read it"),
    ("unlisted", "without a checksum"),
    ("version", "format version 99"),
])
def test_files_that_are_not_plain_scenarios_fail_the_format_check(upload, tmp_path, how, words):
    dst = tmp_path / f"{how}.pgs"
    if how == "extra":
        _rewrite(upload, dst, add={"run_me.py": b"print('hi')"})
    elif how == "climb":
        _rewrite(upload, dst, add={"../escape.npy": b"x"})
    elif how == "pickle":
        _rewrite(upload, dst, {"paths/bs/grid/28GHz/delay": lambda a: np.array([object()] * len(a), object)})
    elif how == "checksum":
        _rewrite(upload, dst, {"paths/bs/grid/28GHz/delay": lambda a: a + 1e-9}, fix=False)
    elif how == "unlisted":
        _rewrite(upload, dst, manifest=lambda m: m["checksums"].pop("paths/bs/grid/28GHz/delay"))
    else:
        _rewrite(upload, dst, manifest=lambda m: m.update(format_version=99))
    rep = community.check_upload(dst, links=5, seed=0)
    assert not rep["ok"]
    assert words in _failed(rep)["Format"]
    assert [c["check"] for c in rep["checks"]] == ["Format"]          # nothing else runs on such a file


def test_contents_that_cannot_be_right_fail(upload, tmp_path):
    nan = _rewrite(upload, tmp_path / "nan.pgs", {"paths/bs/grid/28GHz/delay": lambda a: np.where(np.arange(len(a)) == 3,
                                                                                              np.nan, a)})
    rep = community.check_upload(nan, links=5, seed=0)
    assert "delays that are negative or not finite" in _failed(rep)["Contents"]
    far = _rewrite(upload, tmp_path / "far.pgs", {"devices/rx/grid/positions": lambda a: a + [5000.0, 0, 0]})
    assert "devices outside the scene" in _failed(community.check_upload(far, links=5, seed=0))["Contents"]
    off = _rewrite(upload, tmp_path / "off.pgs", {"paths/bs/grid/28GHz/offsets": lambda a: a[::-1].copy()})
    assert "offsets do not match" in _failed(community.check_upload(off, links=5, seed=0))["Contents"]


def test_the_entry_written_by_submit_passes_and_each_mistake_is_named(upload, tmp_path):
    e, rec = _entry(upload)
    assert e["name"] == "unit-town" and e["zenodo"] == 4242 and e["doi"] == "10.5281/zenodo.4242"
    assert e["url"] == "https://zenodo.org/records/4242/files/unit-town.pgs?download=1"
    assert e["license"] == "CC-BY-4.0" and e["credit"] == {"name": "Doe, Jane", "orcid": ORCID,
                                                           "affiliation": "Test University"}
    assert e["main_link"] == ["bs", "grid"] and e["users"] == e["rx_sets"]["grid"] and e["propagon"] == pg.__version__
    rep = community.check_upload(upload, e, links=10, seed=0, record=rec)
    assert rep["ok"], community.format_report(rep)
    assert "no map box" in rep["checks"][-1]["detail"]

    def fails(change=None, record=None):
        x = json.loads(json.dumps(e))
        (change or (lambda x: None))(x)
        r = community.check_upload(upload, x, retrace=False, record=record or rec)
        return _failed(r).get("Entry", "")

    assert "taken by a library place" in fails(lambda x: x.update(name="aba"))
    assert "lower-case letters" in fails(lambda x: x.update(name="Unit Town"))
    assert "not an ORCID" in fails(lambda x: x["credit"].update(orcid="0000-0002-1825-0098"))
    assert "n_paths does not match" in fails(lambda x: x.update(n_paths=x["n_paths"] + 1))
    assert "bytes and sha256" in fails(lambda x: x.update(sha256="0" * 64))
    assert "fields that an entry does not have" in fails(lambda x: x.update(script="<b>"))
    assert "continent" in fails(lambda x: x.update(continent="Atlantis"))
    assert "is not a creator" in fails(record=_record(upload, creator="Roe, Richard"))
    assert "is not this file" in fails(record=_record(upload, md5="0" * 32))
    assert "Zenodo record 4242 has 'cc0-1.0'" in fails(record=_record(upload, licence="cc0-1.0"))
    # map data from OpenStreetMap stays under the ODbL
    osm = _rewrite(upload, tmp_path / "unit-town.pgs", manifest=lambda m: m["meta"].update(
        attribution=["Buildings: OpenStreetMap contributors (ODbL 1.0)"]))
    e2, rec2 = _entry(osm)
    assert "is under the ODbL" in _failed(community.check_upload(osm, e2, retrace=False, record=rec2))["Entry"]
    e3, rec3 = _entry(osm, record=_record(osm, licence="odc-odbl"))
    assert community.check_upload(osm, e3, retrace=False, record=rec3)["ok"]


def test_orcid_check_digits():
    assert community.orcid_ok(ORCID) and community.orcid_ok("0000-0002-3609-6775")
    assert community.orcid_ok("0000-0002-9079-593X")
    assert not community.orcid_ok("0000-0002-1825-0098") and not community.orcid_ok("orcid")


def test_community_places_in_search_and_load(upload, tmp_path, monkeypatch):
    monkeypatch.setenv("PROPAGON_ATLAS_CACHE", str(tmp_path / "cache"))
    e, _ = _entry(upload)
    e["url"] = (tmp_path / "zenodo.pgs").as_uri()
    (tmp_path / "zenodo.pgs").write_bytes(open(upload, "rb").read())
    index = tmp_path / "community.json"
    community.add_to_index(e, index)
    doc = json.loads(index.read_text())
    assert doc["format"] == "propagon-community" and list(doc["scenarios"]) == ["unit-town"]
    with pytest.raises(ValueError, match="already lists"):
        community.add_to_index(e, index)
    monkeypatch.setenv("PROPAGON_COMMUNITY_URL", index.as_uri())
    found = atlas.search(library="community")
    assert [r["name"] for r in found] == ["community/unit-town"] and found[0]["library"] == "community"
    assert atlas.search("testville", community=True)[0]["name"] == "community/unit-town"
    assert all(r["library"] != "community" for r in atlas.search(continent="Europe"))
    assert atlas.search(library="community", min_users=10**6) == []
    sc = atlas.load("community/unit-town")
    assert sc.name == "unit-town" and sc.summary()["n_paths"] == e["n_paths"]
    assert (tmp_path / "cache" / "community" / "unit-town.pgs").exists()
    sc.close()                                  # Windows keeps an open file from being deleted
    # a damaged download is refused
    (tmp_path / "cache" / "community" / "unit-town.pgs").unlink()
    (tmp_path / "zenodo.pgs").write_bytes(b"not the file")
    with pytest.raises(IOError, match="checksum"):
        atlas.load("community/unit-town")
    (tmp_path / "zenodo.pgs").write_bytes(open(upload, "rb").read())
    # replaced: still loads, with a warning; withdrawn: loading names the reason
    doc["scenarios"]["unit-town"].update(status="replaced", replaced_by="unit-town-2")
    index.write_text(json.dumps(doc))
    community.community_index(refresh=True)
    with pytest.warns(UserWarning, match="replaced by community/unit-town-2"):
        atlas.load("community/unit-town").close()
    doc["scenarios"]["unit-town"].update(status="withdrawn", reason="the licence of the map data was wrong")
    index.write_text(json.dumps(doc))
    community.community_index(refresh=True)
    assert atlas.search(library="community") == []
    with pytest.raises(LookupError, match="withdrawn: the licence of the map data was wrong"):
        atlas.load("community/unit-town")
    with pytest.raises(KeyError, match="no community place"):
        atlas.load("community/nowhere")


def test_command_line_check_and_submit(upload, tmp_path, monkeypatch, capsys):
    report = tmp_path / "report.json"
    assert main(["atlas", "check", upload, "--links", "8", "--seed", "4", "--json", str(report)]) == 0
    assert "All checks passed." in capsys.readouterr().out
    assert json.loads(report.read_text())["retrace"]["links"] == 8
    rec = _record(upload)
    monkeypatch.setattr(community, "zenodo_record", lambda n, timeout=60.0: rec)
    out, into = tmp_path / "entry.json", tmp_path / "community.json"
    assert main(["atlas", "submit", upload, "--zenodo", "4242", "--lat", "0.0003", "--lon", "0.0004", "--links", "8",
                 "--github", "jane-doe", "--out", str(out), "--into", str(into)]) == 0
    text = capsys.readouterr().out
    assert "All checks passed." in text and "open a pull request" in text
    e = json.loads(out.read_text())
    assert e["credit"]["github"] == "jane-doe" and json.loads(into.read_text())["scenarios"]["unit-town"]["sha256"] == e["sha256"]
    assert main(["atlas", "check", upload, "--entry", str(out), "--links", "4"]) == 0
    # a mistake stops submit before any entry is written
    assert main(["atlas", "submit", upload, "--zenodo", "4242", "--continent", "Atlantis", "--lat", "0", "--lon", "0",
                 "--out", str(tmp_path / "no.json")]) == 1
    assert not (tmp_path / "no.json").exists()
