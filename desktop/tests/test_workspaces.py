"""The Link, System, Cities and Code workspaces without the window."""
import json
import sys
import time
from pathlib import Path

import pytest

DESKTOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DESKTOP))
from propagon_desktop import library, server, studies  # noqa: E402
from propagon_desktop.studies import pool  # noqa: E402

FAST = dict(blocks=10, drops=2, frames=10, slots=60, n=2000, rows=2, errors=5)
SMALL = dict(noma={"users": "4", "snr": "-4, 2"}, streets={"seconds": 0.5, "vehicles": 6, "people": 4}, dataset={"n": 20}, benchmark={"m_beam-spatial": ""})
CATALOG = studies.catalog()


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("PROPAGON_ATLAS_CACHE", str(tmp_path / "atlas"))

    class Fixed(server.Dialogs):
        def open_file(self, types):
            return str(tmp_path / "mine.py")

        def save_file(self, name, types):
            return str(tmp_path / name)

        def choose_folder(self):
            return str(tmp_path)
    a = server.Api(Fixed(), maps_dir=tmp_path / "maps", state_dir=tmp_path)
    yield a
    a.shutdown()


@pytest.mark.parametrize("key", list(CATALOG))
def test_every_study_runs(key):
    values = {f["key"]: max(FAST[f["key"]], f["min"] or 0) for f in CATALOG[key].fields if f["type"] == "number" and f["key"] in FAST} | SMALL.get(key, {})
    r = json.loads(json.dumps(pool.run(key, values, cores=2), allow_nan=False))
    assert r["charts"] and r["settings"].keys() <= {f["key"] for f in CATALOG[key].fields}
    for c in r["charts"]:
        if c["kind"] == "frames":
            assert len(c["frames"]) == len(c["names"]) >= 1 and c["frames"][0].startswith("data:image/jpeg")
            continue
        rows = c["z"] if c["kind"] == "heat" else [s["y"] for s in c["series"]]
        assert any(v is not None for row in rows for v in row), c["title"]
        if c["kind"] == "bars":
            assert any(v for row in rows for v in row), c["title"]
    assert all(len(row) == len(t["head"]) for t in r["tables"] for row in t["rows"])


def test_study_gives_the_same_numbers_on_any_number_of_cores():
    a, b = (pool.run("modulation", {"drops": 2}, cores=n) for n in (1, 3))
    assert json.dumps(a["charts"]) == json.dumps(b["charts"])


def test_study_uses_the_map_of_the_channel_workspace(api):
    setup = {"scene": {"city_grid": {"n_x": 2, "n_y": 2, "block": 60, "street": 20}}, "transmitters": [{"position": [0, 0, 20]}]}
    r = api.study("city", {"map": "mine", "slots": 60, "users": 8}, setup=setup)
    assert dict(r["kpis"])["Cells"] in ("1", 1, "3", 3)
    saved = api.study_save("city")
    assert saved["files"] >= 2 and Path(saved["path"]).exists()


def test_sweep_compares_the_runs_of_one_setting():
    r = pool.run("webpage", {"sweep": {"field": "km", "values": "4000, 0"}}, cores=1)
    alone = pool.run("webpage", {"km": 4000}, cores=1)
    assert r["tables"][0]["rows"][0] == ["4000 km", *(v for _, v in alone["kpis"])]
    time_of = next(c for c in r["charts"] if c["title"] == "Page complete")
    assert time_of["series"][0]["x"] == [0, 4000] and time_of["series"][0]["y"][0] < time_of["series"][0]["y"][1]
    assert [s["name"] for s in next(c for c in r["charts"] if c["title"] == "Parts that have arrived")["series"]] == ["4000 km", "0 km"]
    http = pool.run("webpage", {"km": 4000, "sweep": {"field": "http"}}, cores=1)
    assert len(http["tables"][0]["rows"]) == 2 and any(c["kind"] == "bars" for c in http["charts"])
    for bad in ({"field": "km", "values": "5"}, {"field": "km", "values": "x"}, {"field": "km", "values": "0, 90000"}, {"field": "nothing"}):
        with pytest.raises(ValueError):
            pool.run("webpage", {"sweep": bad}, cores=1)


def test_study_saves_a_capture_for_wireshark(api):
    api.study("connect", {})
    folder = Path(api.study_save("connect")["path"])
    assert (folder / "connections.pcap").read_bytes()[:4] in (b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4", b"\x0a\x0d\x0d\x0a", b"\x4d\x3c\xb2\xa1")


@pytest.fixture
def small_benchmarks(tmp_path, monkeypatch):
    """The first samples of every benchmark file, so that nothing is downloaded."""
    import shutil

    from propagon.benchmarks import core
    small, files = Path(__file__).parents[2] / "tests" / "data" / "benchmarks", {}
    (tmp_path / "bench").mkdir()
    for f in small.glob("*.npz"):
        for split in core.SPLITS:
            to = tmp_path / "bench" / f"{f.stem}_{split}.npz"
            shutil.copy(f, to)
            files[to.name] = dict(bytes=to.stat().st_size, sha256=core._sha(to), n=0)
    published = core.index()
    monkeypatch.setenv(core.ENV_DIR, str(tmp_path / "bench"))
    monkeypatch.setattr(core, "index", lambda: dict(published, files=files))


@pytest.mark.parametrize("task", ["radio-map", "csi-compression", "csi-prediction", "beam-spatial", "beam-temporal", "positioning", "materials", "measured-rss"])
def test_benchmark_runs_a_method_and_ranks_own_predictions(task, small_benchmarks, tmp_path):
    from propagon import benchmarks
    method = next(k for k, v in benchmarks.baselines(task).items())
    out = tmp_path / "out"
    out.mkdir()
    r = json.loads(json.dumps(pool.run("benchmark", {"task": task, f"m_{task}": method}, out=str(out)), allow_nan=False))
    assert len(r["charts"]) >= 2 and set(r["files"]) == {"start.py", f"{task}_test.npz", f"{task}_shift.npz"}
    compile((out / "start.py").read_text(encoding="utf-8"), "start.py", "exec")
    own = {k: str(out / f"{task}_{k}.npz") for k in ("test", "shift")}
    mine = pool.run("benchmark", {"task": task, f"m_{task}": "", **own})
    assert dict(mine["kpis"])["Yours, same kind of data"] == dict(r["kpis"])["This run, same kind of data"] and "Your place" in dict(mine["kpis"])
    if task != "positioning":
        with pytest.raises(ValueError, match="do not fit"):
            pool.run("benchmark", {"task": "positioning", **own})


def test_benchmark_says_what_is_wrong_with_the_files(tmp_path):
    (tmp_path / "a.npz").write_text("nothing")
    for own, match in (({"test": str(tmp_path / "a.npz")}, "both files"), ({"test": str(tmp_path / "b.npz")}, "not there")):
        with pytest.raises(ValueError, match=match):
            pool.run("benchmark", own)


def test_dataset_and_its_file_come_back_from_the_history(api):
    import numpy as np
    r = api.study("dataset", {"scenario": "38.901/UMi", "n": 12, "sc": 4})
    band = next(c for c in r["charts"] if c["title"].startswith("Gain over the band"))["series"][0]
    assert band["x"] == [-50, -25, 0, 25]
    api._studies.clear()
    api.run_open(r["run"])
    folder = Path(api.study_save("dataset")["path"])
    d = np.load(folder / "38.901_UMi.npz")
    assert d["H"].shape[:2] == (12, 4) and np.isfinite(d["H"]).all()
    with pytest.raises(Exception, match="GB"):
        api.study("dataset", {"n": 1000000})


def test_study_refuses_bad_settings_in_plain_words(api):
    with pytest.raises(Exception, match="SNR"):
        api.study("coded", {"snr": "abc"})


def test_study_stops_at_once(api):
    import threading
    got = []
    t = threading.Thread(target=lambda: got.append(api.study("coded", {"blocks": 100000, "errors": 100000})))
    t.start()
    time.sleep(4)
    assert api.is_busy
    api.study_stop()
    t.join(10)
    assert got and got[0]["stopped"] and not api.is_busy


def test_choice_of_the_installer_is_taken_once(tmp_path, monkeypatch):
    monkeypatch.setenv("PROPAGON_ATLAS_CACHE", str(tmp_path / "atlas"))
    asked = []
    monkeypatch.setattr(library.Library, "get", lambda self, names: asked.append(names))
    fresh = library.Library(tmp_path)
    fresh.start()
    assert fresh.state()["first"] and not asked
    for word, n in (("starter", len(library.STARTER)), ("all", 100)):
        (tmp_path / "library-choice.txt").write_text(word)
        lib = library.Library(tmp_path)
        lib.start()
        assert len(asked.pop()) == n and not lib.state()["first"] and not (tmp_path / "library-choice.txt").exists()
    assert not library.Library(tmp_path).state()["first"], "the question comes only once"


def test_catalog_of_cities_matches_the_atlas(api):
    c = api.cities()
    assert len(c["cities"]) == 100 and set(c["starter"]) <= {e["name"] for e in c["cities"]}
    assert c["starter_bytes"] < 2e8 < c["total"] and not c["have"]
