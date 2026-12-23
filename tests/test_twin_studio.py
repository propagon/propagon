"""The studio: what the page of the 3D editor asks for, and the server between them."""
import asyncio
import base64
import http.client
import importlib.util
import json
import re
import time

import numpy as np
import pytest

from propagon.backend import get_backend, set_backend
from propagon.config import main
from propagon.twin import LiveTwin, Report, SiteModel, Studio, Track
from propagon.twin.feed import Inbox, read_reports
from propagon.twin.studio import page_file


def ok(answer):
    assert "error" not in answer, answer
    json.dumps(answer, allow_nan=False)                     # everything that leaves is plain JSON
    return answer["ok"]


def floats(text, dtype="<f4"):
    return np.frombuffer(base64.b64decode(text), dtype)


@pytest.fixture
def studio():
    s = Studio(threaded=False)
    s.new(city=True)
    yield s
    s.close()


def test_edit_undo_and_mistakes(studio):
    h = ok(studio.call("hello"))
    assert "concrete" in h["materials"] and h["kinds"]["bus"][0] > 10 and not h["server"]
    first = ok(studio.call("site"))
    r = ok(studio.call("apply", dict(ops=[dict(op="set", what="cell", id="west-1", value=dict(power_dbm=30))])))
    assert r["undo"] and not r["redo"] and r["edits"] == first["edits"] + 1
    assert ok(studio.call("state"))["cells"]["west-1"]["power_dbm"] == 30
    back = ok(studio.call("undo"))
    assert back["ops"][0]["value"] == dict(power_dbm=43) and back["redo"]
    assert ok(studio.call("site"))["doc"] == first["doc"]
    assert ok(studio.call("redo"))["ops"][0]["value"] == dict(power_dbm=30)
    for name, args in [("close", {}), ("__init__", {}), ("apply", {}), ("apply", dict(ops=[dict(op="set", what="cell", id="nobody", value={})])),
                       ("look", dict(phone="nobody")), ("run", dict(on=True)), ("practice_change", dict(cell="west-1", value={})),
                       ("reports", dict(lines="{}")), ("simulate", {})]:
        assert set(studio.call(name, args)) == {"error"}, name
    assert ok(studio.call("site"))["edits"] == back["edits"] + 1


def test_map_look_and_what_if(studio):
    m = ok(studio.call("map", dict(points=300)))
    t, n = studio.twin, m["nx"] * m["ny"]
    whole = t.predict(t._grid(None, m["spacing"])[0])
    assert n <= 300 and m["cells"] == whole.cells
    assert np.allclose(floats(m["level"]), whole.best_level, atol=1e-3, equal_nan=True)
    assert (floats(m["serving"], "<i2") == whole.serving).all()
    assert ok(studio.call("map", dict(points=300, cell="east-1")))["cell"] == "east-1"

    r = ok(studio.call("look", dict(point=[0, 0])))
    assert not r["indoor"] and r["cell"] == r["levels"][0]["cell"] and r["rate"] > 0
    assert r["paths"] and r["paths"][0]["points"][-1][:2] == [0, 0]
    assert ok(studio.call("look", dict(point=[40, 40])))["indoor"]

    w = ok(studio.call("what_if", dict(ops=[dict(op="set", what="cell", id="west-1", value=dict(on=False))], points=300)))
    assert set(w["table"]) >= {"covered", "sinr_p50", "rate_p5"} and len(floats(w["gain"])) == w["after"]["nx"] * w["after"]["ny"]
    assert np.nanmin(floats(w["gain"])) < -3
    assert t.site.things["cell"]["west-1"]["on"]            # only a question


def test_map_is_given_up_when_the_site_changes(studio, monkeypatch):
    real = LiveTwin.predict

    def predict(self, *a, **kw):                            # somebody edits while the first part is worked out
        monkeypatch.setattr(LiveTwin, "predict", real)
        studio.apply([dict(op="set", what="cell", id="west-1", value=dict(azimuth_deg=10))])
        return real(self, *a, **kw)
    monkeypatch.setattr(LiveTwin, "predict", predict)
    assert ok(studio.call("map", dict(points=2000)))["old"]


def test_calls_between_the_parts_of_a_map(studio):          # as in a browser, which has no threads for Python
    done = []

    async def ask(name, **args):
        r = ok(json.loads(await studio.call_async(name, json.dumps(args))))
        done.append(name)
        return r

    async def both():
        return await asyncio.gather(ask("map", points=300), ask("state"), ask("look", point=[0, 0]))
    m, s, r = asyncio.run(both())
    assert done == ["state", "look", "map"] and s["edits"] == m["edits"] and r["levels"]
    assert m == ok(studio.call("map", dict(points=300)))
    assert "error" in json.loads(asyncio.run(studio.call_async("map", '{"nonsense": 1}')))
    assert "error" in json.loads(asyncio.run(studio.call_async("nothing")))


def test_open_save_and_document(studio, tmp_path):
    text = ok(studio.call("document"))["text"]
    data = base64.b64encode(text.encode()).decode()
    assert ok(studio.call("save"))["saved"] is None         # there is no file yet: the page saves it itself
    before = studio.twin
    for name, bad in [("x.json", "{"), ("x.json", '{"propagon": "site", "cell": {"a": 1}}'), ("x.glb", "nothing"), ("x.xyz", "a")]:
        assert name in studio.call("open", dict(name=name, data=base64.b64encode(bad.encode()).decode()))["error"]
    assert studio.twin is before
    s = ok(studio.call("open", dict(name="../../city.json", data=data)))
    assert s["doc"] == json.loads(text) and not s["undo"]
    assert ok(studio.call("new"))["doc"].get("building", {}) == {}

    f = tmp_path / "site.json"
    f.write_text(text)
    s = Studio(LiveTwin(str(f), box := Inbox()), f)
    box.put(Track(time.time(), "bus 7", (0, 0, 0), kind="bus"))
    s.twin.step()
    s.apply([dict(op="add", what="object", id="van", value=dict(kind="van", position=[0, -60, 0]))])
    assert ok(s.call("save"))["saved"] == str(f)
    kept = SiteModel.load(f).things
    assert set(kept["object"]) == {"van"} and set(s.twin.site.things["object"]) == {"van", "bus 7"}


def test_reports_from_outside_and_what_a_phone_measured(studio):
    s = Studio(LiveTwin(studio.twin.site, Inbox()), threaded=False)
    lines = json.dumps(dict(time=time.time(), phone="a", position=[0, 0], levels={"west-1": -80, "east-2": -91.5})) + "\nnot a report\n"
    assert ok(s.call("reports", dict(lines=lines))) == dict(taken=1, of=2)
    ok(s.call("run", {}))
    st = ok(s.call("state"))
    assert st["wall"] and st["running"] and st["phones"][0][:3] == ["a", 0, 0] and st["phones"][0][5] == "west-1"
    seen = {q["cell"]: q["measured"] for q in ok(s.call("look", dict(phone="a")))["levels"]}
    assert seen["east-2"] == -91.5 and seen["west-2"] is None


def test_practice_network(studio, tmp_path):
    studio.record = tmp_path / "day.jsonl"
    studio.pause = 2.0                                      # without a thread: the time from call to call
    s = ok(studio.call("practice", dict(phones=12, vehicles=2, seed=3)))
    assert s["running"] and s["live"] and set(s["practice"]) == set(s["cells"])
    ok(studio.call("practice_change", dict(cell="west-2", value=dict(on=False))))
    events, revised, t0 = [], 0, time.time()
    while not any(e["kind"] == "silent" for e in events) and time.time() - t0 < 40:
        studio._last = None
        s = ok(studio.call("state", dict(events=len(events), revised=revised)))
        events = events[:s["new_events"][0]["i"]] + s["new_events"] if s["new_events"] else events
        revised = s["revised"]
    assert events and events[-1]["cell"] == "west-2" and not s["cells"]["west-2"]["on"]
    assert len(s["phones"]) == 12 and len(s["objects"]) == 2 and s["accuracy"]["n"] > 0
    u = ok(studio.call("simulate", dict(seconds=0.02)))
    assert len(u["users"]) == 12 and u["total"] >= u["median"] > 0
    ok(studio.call("run", dict(on=False)))
    now = studio.twin.now
    assert ok(studio.call("state"))["now"] == now           # the clock stands still
    assert {type(x) for x in read_reports(studio.record)} == {Report, Track}


def test_twin_goes_on_in_its_own_thread():
    s = Studio(pause=0.05)
    s.new(city=True)
    s.practice(phones=4, vehicles=1)
    t0 = time.time()
    while (s.state()["now"] or 0) < 0.2 and time.time() - t0 < 20:
        time.sleep(0.02)
    assert s.state()["now"] >= 0.2
    m = ok(s.call("map", dict(points=200)))                 # questions and edits find their turn
    assert m["nx"] * m["ny"] <= 200
    assert ok(s.call("apply", dict(ops=[dict(op="set", what="cell", id="west-1", value=dict(downtilt_deg=9))])))["undo"]
    assert s.net.site.things["cell"]["west-1"]["downtilt_deg"] == 9  # a change that everybody knows of
    s.close()
    assert not s.running and not s._thread.is_alive()


def test_server_answers_only_its_own_page(studio):
    url = studio.serve(browser=False, block=False)
    port, token = re.fullmatch(r"http://127\.0\.0\.1:(\d+)/\?t=(\S+)", url).groups()

    def ask(method, path, body=None, **head):
        c = http.client.HTTPConnection("127.0.0.1", int(port), timeout=20)
        c.request(method, path, body, {k.replace("_", "-"): v for k, v in head.items()})
        r = c.getresponse()
        text = r.read().decode()
        c.close()
        return r, text
    page, text = ask("GET", f"/?t={token}")
    assert page.status == 200 and token in text and "frame-ancestors 'none'" in page.getheader("Content-Security-Policy")
    assert ask("GET", "/studio.js")[0].status == 200
    assert ask("GET", "/")[0].status == ask("GET", "/?t=guess")[0].status == 403
    assert ask("GET", f"/?t={token}", Host="evil.example")[0].status == 403
    for path in ("/../studio.py", "/studio.py", "/data/studio.js", "/etc/passwd"):
        assert ask("GET", path)[0].status == 404
    assert json.loads(ask("POST", "/api/hello", "{}", X_Propagon_Token=token)[1])["ok"]["server"]
    for head in ({}, dict(X_Propagon_Token="guess"), dict(X_Propagon_Token="é"), dict(X_Propagon_Token=token, Host="evil.example")):
        assert ask("POST", "/api/hello", "{}", **{k: v.encode("latin-1") for k, v in head.items()})[0].status == 403
    assert ask("POST", "/api/hello", "[1]", X_Propagon_Token=token)[0].status == 400
    assert ask("POST", "/api/hello", "", X_Propagon_Token=token, Content_Length="999999999999")[0].status == 413
    assert "error" in json.loads(ask("POST", "/api/close", "{}", X_Propagon_Token=token)[1])


def test_page_needs_nothing_from_elsewhere():
    for name in ("studio.html", "studio.css", "view3d.js", "studio.js"):
        text = page_file(name).replace("http://www.w3.org/2000/svg", "")
        assert not re.search(r"https?://|@import|\beval\(|innerHTML", text), name


def test_commands_say_what_is_wrong(tmp_path, capsys):
    assert main(["edit", str(tmp_path / "nothing.osm"), "--no-browser"]) == 2
    f = tmp_path / "site.json"
    SiteModel(name="empty").save(f)
    assert main(["twin", str(f), "--practice", "3", "--no-browser"]) == 2
    (tmp_path / "bad.jsonl").write_text('{"phone": "a", "levels": {}}\n{"phone": 3\n')
    assert main(["twin", str(f), "--replay", str(tmp_path / "bad.jsonl"), "--no-browser"]) == 2
    said = capsys.readouterr().err
    assert "nothing.osm" in said and "place a cell first" in said and "bad.jsonl, line 2" in said


def test_command_chooses_the_backend(monkeypatch, capsys):
    used, before = [], get_backend()
    monkeypatch.setattr(Studio, "serve", lambda self, port, browser: used.append(get_backend().name))
    try:
        code = main(["edit", "--backend", "torch"])
    finally:
        set_backend(before.name, before.device, before.precision)
    if importlib.util.find_spec("torch"):
        assert (code, used) == (0, ["torch"])
    else:
        assert (code, used) == (2, []) and "pip install propagon[torch]" in capsys.readouterr().err
