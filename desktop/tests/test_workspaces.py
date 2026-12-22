"""The Link, System, Cities and Code workspaces without the window."""
import json
import sys
import time
from pathlib import Path

import pytest

DESKTOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DESKTOP))
from propagon_desktop import library, scripts, server, studies  # noqa: E402
from propagon_desktop.studies import pool  # noqa: E402

FAST = dict(blocks=10, drops=2, frames=10, slots=60, n=2000, rows=2, errors=5)
SMALL = dict(noma={"users": "4", "snr": "-4, 2"})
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


def wait(api):
    while api.code_state()["running"]:
        time.sleep(0.2)
    return api.code_state()


def test_program_with_processes_and_a_figure(api):
    api.code_run("t.py", "import multiprocessing as mp, sys\nimport matplotlib.pyplot as plt\ndef f(x): return x * x\n"
                 "if __name__ == '__main__':\n    print(mp.get_context('spawn').Pool(2).map(f, range(4)), sys.argv[1:], 'é')\n    plt.plot([1, 2]); plt.show()\n", "--quick 3")
    s = wait(api)
    assert not s["failed"] and "[0, 1, 4, 9] ['--quick', '3'] é" in s["text"], s
    assert s["pictures"] == ["figure_1.png"] and api.code_picture("figure_1.png").startswith("data:image/png")


def test_program_errors_and_stop(api):
    with pytest.raises(ValueError, match="line 1"):
        api.code_run("t.py", "print(", "")
    api.code_run("t.py", "1 / 0", "")
    s = wait(api)
    assert s["failed"] and "ZeroDivisionError" in s["text"]
    api.code_run("t.py", "import time\ntime.sleep(100)", "")
    assert api.code_stop()["stopped"]


def test_examples_are_listed_and_run_in_their_place(api):
    ex = api.examples()
    assert sum(bool(e["needs"]) for e in ex) == 4
    assert len(ex) == len([p for p in (DESKTOP.parent / "examples").rglob("*.py")]) and all(e["about"] for e in ex)
    with pytest.raises(ValueError):
        scripts.example("../setup.py")
    e = next(e for e in ex if e["path"].startswith("11_"))         # reads a map from tests/data
    api.code_run("examples/" + e["path"], api.example(e["path"]), e["args"])
    s = wait(api)
    assert not s["failed"], s["text"][-800:]


def test_save_and_open_a_program(api):
    r = api.code_save("print(1)\n", None, "mine.py")
    assert r["name"] == "mine.py" and api.code_open()["code"] == "print(1)\n"


@pytest.mark.parametrize("how", [["-m", "json.tool", "--help"], ["-c", "import sys; print('usage', sys.argv)", "a"], ["part.py", "a"]])
def test_app_stands_in_for_python(tmp_path, how):
    """A program in the packaged app that starts sys.executable must not open a second window."""
    import subprocess
    (tmp_path / "part.py").write_text("import sys\nprint('usage', sys.argv[1:])\n")
    r = subprocess.run([sys.executable, str(DESKTOP / "launch.py"), *how], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "usage" in r.stdout, r.stderr
