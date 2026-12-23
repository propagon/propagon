"""The Twin workspace without the window: the studio in its own process, and its files."""
import json
import socket
import sys
import time
from pathlib import Path

import pytest

DESKTOP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DESKTOP))
from propagon_desktop import engine, server  # noqa: E402


class Chosen(server.Dialogs):
    """The file that the user picks."""
    path = None

    def open_file(self, types):
        return str(self.path) if self.path else None

    def save_file(self, name, types):
        self.offered = name
        return str(self.path) if self.path else None


@pytest.fixture
def start(tmp_path):
    apis = []

    def make():
        apis.append(server.Api(Chosen(), maps_dir=tmp_path / "maps", state_dir=tmp_path / "state"))
        return apis[-1]
    yield make
    for a in apis:
        a.shutdown()


def ok(answer):
    assert "error" not in answer, answer
    return answer["ok"]


def test_site_comes_back_and_files_are_kept_apart(start, tmp_path):
    api, dialogs = (a := start()), a._dialogs
    doc = ok(api.twin("site"))["doc"]
    assert len(doc["building"]) == 81 and len(doc["cell"]) == 9 and "OpenStreetMap" in doc["settings"]["credit"]
    assert api.twin_file() == dict(name=None, suggested="Chicago, South Loop.json", unsaved=False)
    assert api.twin("nothing")["error"] and "nobody" in api.twin("apply", dict(ops=[dict(op="remove", what="cell", id="nobody")]))["error"]
    turn = dict(op="set", what="cell", id="A-1", value=dict(azimuth_deg=77))
    assert ok(api.twin("apply", dict(ops=[turn])))["undo"] and api.twin_file()["unsaved"]
    assert api.twin_save() is None and api.twin_file()["unsaved"]            # the dialog was cancelled
    api.shutdown()

    api = start()                                  # after a restart: the changed site, still unsaved
    dialogs = api._dialogs
    assert ok(api.twin("site"))["doc"]["cell"]["A-1"]["azimuth_deg"] == 77 and api.twin_file()["unsaved"]
    dialogs.path = tmp_path / "my site"
    assert api.twin_save()["saved"] == str(tmp_path / "my site.json") and dialogs.offered == "Chicago, South Loop.json"
    assert api.twin_file()["name"] == "my site.json" and not api.twin_file()["unsaved"]
    ok(api.twin("apply", dict(ops=[dict(turn, value=dict(azimuth_deg=80))])))
    dialogs.path = None
    api.twin_save()                                # to the same file, without a question
    assert json.loads((tmp_path / "my site.json").read_text(encoding="utf-8"))["cell"]["A-1"]["azimuth_deg"] == 80

    # a map gives a new site; saving it asks for a name and leaves the map alone
    osm = tmp_path / "place.json"
    osm.write_text(json.dumps(dict(elements=[dict(type="way", id=1, tags=dict(building="yes", height="20"), geometry=[
        dict(lat=41 + a, lon=-87 + b) for a, b in ((0, 0), (0, 3e-4), (3e-4, 3e-4), (3e-4, 0), (0, 0))])])), encoding="utf-8")
    before, dialogs.path = osm.read_bytes(), osm
    assert api.twin_open()["opened"] == "place.json" and len(ok(api.twin("site"))["doc"]["building"]) == 1
    dialogs.path = None
    assert api.twin_save() is None and osm.read_bytes() == before
    dialogs.path = tmp_path / "broken.json"
    dialogs.path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.json"):
        api.twin_open()
    assert len(ok(api.twin("site"))["doc"]["building"]) == 1
    api.twin_new()
    assert "building" not in ok(api.twin("site"))["doc"]
    api.twin_new(sample=True)
    assert len(ok(api.twin("site"))["doc"]["cell"]) == 9


def test_setup_becomes_a_site_and_follows_a_port(start):
    api = start()
    setup = dict(simulation=dict(fc=3.7e9, bandwidth=80e6), scene=engine.sample_scene(),
                 transmitters=[dict(position=[12, -20, 30]), dict(position=[60, 100, 25])])
    assert api.twin_setup(setup)["opened"] == "Chicago"
    doc = ok(api.twin("site"))["doc"]
    assert len(doc["cell"]) == 6 and doc["settings"]["fc"] == 3.7e9 and "Overture" in doc["settings"]["credit"]
    assert doc["cell"]["mast 2-1"]["position"] == [60, 100, 25] and doc["cell"]["mast 2-1"]["downtilt_deg"] == 8
    port = ok(api.twin("connect", dict(port=0)))["feed"]["port"]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as out:
        out.sendto(json.dumps(dict(time=time.time(), phone="a", position=[40, 60], levels={"mast 1-1": -80})).encode(), ("127.0.0.1", port))
    t0, s = time.time(), {}
    while not s.get("phones") and time.time() - t0 < 60:
        s = ok(api.twin("state"))
        time.sleep(0.1)
    assert s["phones"][0][0] == "a" and s["running"]


def test_process_that_died_starts_again_with_the_site(start):
    api = start()
    first = api.twin("apply", dict(ops=[dict(op="remove", what="cell", id="C-3")]))
    time.sleep(2.5)                                # kept within a second or so
    api._twin._proc.kill()
    api._twin._proc.join()
    again = api.twin("site")
    assert again["start"] == first["start"] + 1 and len(ok(again)["doc"]["cell"]) == 8 and api.twin_file()["unsaved"]
