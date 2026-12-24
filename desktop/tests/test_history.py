"""Finished runs are kept, found again after a restart, and the oldest go first."""
import json

import pytest

from propagon_desktop import history
from propagon_desktop.history import History
from propagon_desktop.server import Api, Dialogs
from propagon_desktop.studies import GROUPS, SECTIONS, catalog

RESULT = dict(seconds=1.5, version="1", kpis=[["links", "4"]], charts=[])
SETUP = {"simulation": {"model": "raytrace", "fc": 28e9}, "scene": {"city_grid": {"n_x": 2, "n_y": 2}},
         "transmitters": [{"position": [0, 0, 10]}], "receivers": {"positions": [[0, 30, 1.5], [40, 40, 1.5]]}}


def test_kept_run_comes_back_after_a_restart(tmp_path):
    h = History(tmp_path)
    run = h.add("link", "coded", "Error rate", {"snr": "0:2:10"}, RESULT)
    h.change(run, name="  mine ", keep=True)
    h.picture(run, "data:image/jpeg;base64,AAAA")
    h.picture(run, "javascript:alert(1)")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "about.json").write_text("{")
    again = History(tmp_path)
    assert [(a["id"], a["name"], a["keep"]) for a in again.list()] == [(run, "mine", True)]
    r = again.get(run)
    assert r["settings"] == {"snr": "0:2:10"} and r["result"] == RESULT and r["picture"].endswith("AAAA")
    again.remove([run, "../.."])
    assert not again.list() and not (tmp_path / run).exists() and tmp_path.exists()
    with pytest.raises(ValueError):
        again.get("../..")


def test_oldest_runs_go_first_but_kept_ones_stay(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "MOST_RUNS", 3)
    h = History(tmp_path)
    ids = []
    for i in range(6):
        ids.append(h.add("link", "coded", str(i), {}, RESULT))
        h._load()[ids[-1]]["time"] = i
        if i == 0:
            h.change(ids[0], keep=True)
    assert {a["id"] for a in h.list()} == {ids[0], *ids[-3:]}


def test_run_and_study_are_kept_with_their_files(tmp_path):
    class Fixed(Dialogs):
        def save_file(self, name, types):
            return str(tmp_path / name)

        def choose_folder(self):
            return str(tmp_path)
    api = Api(Fixed(), maps_dir=tmp_path / "maps", state_dir=tmp_path / "state")
    try:
        r = api.run(SETUP)
        s = api.study("modulation", {"drops": 2}, cores=1)
        assert [a["id"] for a in api.runs()] == [s["run"], r["run"]]
        assert r["kpis"][0] == ["links", "2"] and [c["title"] for c in r["charts"]] == ["Path loss", "Delay spread"]
        json.dumps(r, allow_nan=False)
        api._results = None
        back = api.run_open(r["run"])
        assert back["settings"] == SETUP and back["result"]["links"] == r["links"] and back["files"]
        assert api.export()["files"] >= 1
        api._studies.clear()
        api.run_open(s["run"])
        assert api.study_save("modulation")["files"] > 1
        assert api.report_save("<html>", "a/b: c")["path"].endswith("ab c.html")
    finally:
        api.shutdown()


def test_every_study_has_one_section():
    for g in GROUPS:
        keys = [k for s in SECTIONS[g].values() for k in s]
        assert sorted(keys) == sorted(k for k, s in catalog().items() if s.group == g)
