"""The studio: what the page of the 3D editor asks for, and the server between them."""
import asyncio
import base64
import http.client
import importlib.util
import json
import re
import shutil
import socket
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest

from propagon.backend import get_backend, set_backend
from propagon.config import main
from propagon.coverage import Site
from propagon.multimodal import grid_streets
from propagon.multimodal.traffic import DIMENSIONS, _separation
from propagon.scene import city_grid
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


def test_a_map_is_never_overwritten(tmp_path):
    osm = tmp_path / "chicago.json"                         # what fetch_osm keeps: a map in a .json file
    osm.write_text(json.dumps(dict(elements=[
        dict(type="node", id=i, lat=41.8685 + a, lon=-87.6244 + b) for i, (a, b) in enumerate([(0, 0), (0, 3e-4), (2e-4, 3e-4), (2e-4, 0)], 1)]
        + [dict(type="way", id=9, nodes=[1, 2, 3, 4, 1], tags=dict(building="yes", height="12"))])))
    before = osm.read_text()
    s = Studio(str(osm))
    assert len(s.twin.site.things["building"]) == 1 and s.save()["saved"] is None and osm.read_text() == before
    assert "OpenStreetMap" in s.twin.site.settings["credit"]    # whom to name stays with the site
    f = tmp_path / "mine.json"
    assert s.save_as(f)["saved"] == str(f) and s.site()["file"] == "mine.json"
    s.apply([dict(op="settings", value=dict(name="Mine"))])
    assert s.save()["saved"] == str(f) and SiteModel.load(f).settings["name"] == "Mine" and SiteModel.load(f).file == f
    assert SiteModel.load(f).settings["credit"] == s.site()["doc"]["settings"]["credit"] != ""
    assert s.load(osm)["file"] is None and s.save()["saved"] is None and s.load(f)["file"] == "mine.json"
    assert Studio(LiveTwin(f)).path == f and SiteModel.load(osm).file is None and osm.read_text() == before
    (tmp_path / "city.geojson").write_text(json.dumps(dict(type="Feature", attribution="City of Somewhere", properties=dict(height=9),
        geometry=dict(type="Polygon", coordinates=[[[0, 0], [1e-4, 0], [1e-4, 1e-4], [0, 0]]]))))
    assert SiteModel.load(tmp_path / "city.geojson").settings["credit"] == "City of Somewhere"


def test_connect_a_recording_a_port_and_nobody(studio):
    say = [json.dumps(dict(time=50.0 + i, phone="a", position=[4 * i, 0], levels={"west-1": -80 - i, "east-2": -91})) for i in range(3)]
    say.insert(1, json.dumps(dict(time=50.5, name="bus 7", position=[0, 0, 0], kind="bus")))
    for bad, why in (("", "empty"), ("\n".join(say[:2] + ["{"]), "line 3")):
        assert why in studio.call("connect", dict(recording=bad))["error"]
    assert not studio.live and ok(studio.call("state"))["feed"] is None
    s = ok(studio.call("connect", dict(recording="\n".join(say))))
    assert s["running"] and s["live"] and s["feed"] == dict(kind="recording", over=False)
    studio.speed = 1000.0
    while s["running"]:
        s = ok(studio.call("state"))
    assert s["feed"]["over"] and s["now"] >= 52 and s["stats"]["used"] == 3 and s["cells"]["west-1"]["measurements"] == 3

    s = ok(studio.call("connect", dict(port=0)))            # what the recording taught and brought is gone
    port = s["feed"]["port"]
    assert s["feed"] == dict(kind="port", port=port, taken=0, unread=0) and s["wall"]
    assert not s["objects"] and s["cells"]["west-1"]["measurements"] == 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as out:
        out.sendto((say[0].replace("50.0", str(time.time())) + "\nnonsense\n").encode(), ("127.0.0.1", port))
    t0 = time.time()
    while not s["stats"]["used"] and time.time() - t0 < 20:
        s = ok(studio.call("state"))
    assert s["feed"]["taken"] == s["feed"]["unread"] == 1 and s["phones"][0][0] == "a"
    other = Studio(studio.twin.site.copy(), threaded=False)
    assert f"port {port} cannot be used" in other.call("connect", dict(port=port))["error"] and not other.live
    s = ok(studio.call("connect"))
    assert not s["live"] and not s["running"] and s["feed"] is None and s["cells"]["west-1"]["measurements"] == 0
    assert ok(other.call("connect", dict(port=port)))["feed"]["port"] == port  # it is free again
    other.close()
    assert "place a cell first" in Studio(threaded=False).call("connect", dict(port=0))["error"]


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


@pytest.fixture
def clock(monkeypatch):
    """The clock of a studio, on which only passes what a test adds: a computer that needs no time for its work."""
    now = [0.0]
    monkeypatch.setattr("propagon.twin.studio._time", SimpleNamespace(perf_counter=lambda: now[0], time=time.time, sleep=time.sleep))
    return now


def test_vehicles_of_the_network_are_not_part_of_the_site(clock):
    site = SiteModel.from_scene(city_grid(3, 3), [Site([0, 0, 40], 43, None, name="mast")], streets=grid_streets(3, 3))
    site.add("object", id="mine", kind="bus", position=[0, 70, 0])
    s = Studio(site, threaded=False)
    ok(s.call("practice", dict(phones=2, vehicles=5)))
    first = ok(s.call("state"))
    r = ok(s.call("site"))
    assert set(r["doc"]["object"]) == {"mine"} and len(first["objects"]) == 6
    assert len(r["kerbs"]) == 2 * len(r["doc"]["street"]) and np.shape(r["kerbs"][0]) == (2, 2)
    s.speed = 4.0
    for _ in range(2):                                      # two seconds on, twice, and the page missed the first answer
        clock[0] += 0.5
        r = ok(s.call("state", dict(since=first["now"])))
    now, ways = r["now"], r["ways"]
    assert now == pytest.approx(first["now"] + 4) and "o mine" not in ways and len([k for k in ways if k[0] == "p"]) == 2
    for name, *_ in first["objects"][1:]:
        t = np.array([p[0] for p in ways["o " + name]])     # every half second
        assert t[0] - first["now"] < 0.51 and np.all(np.diff(t) < 0.51) and now - 0.11 < t[-1] <= now
    assert not ok(s.call("state", dict(since=now + 1e3)))["ways"]
    s.close()


PLAY = """
// plays the answers of a studio to its page, without a browser, and writes down what is drawn
const fs = require("fs"), [file, ...page] = process.argv.slice(2), { site, kinds, answers, at } = JSON.parse(fs.readFileSync(file));
let wall = 0, next = [];
const drawn = [];
globalThis.document = { hidden: false };
globalThis.requestAnimationFrame = f => next.push(f);
Object.defineProperty(globalThis, "performance", { value: { now: () => wall }, configurable: true });
page.forEach(f => require(f));
const s = Object.assign(Object.create(PropagonStudio.Studio.prototype), {
  tracks: new Map(), events: [], edits: 0, layer: "none", kinds, el: { isConnected: true },
  doc: Object.assign({ building: {}, object: {}, mesh: {}, street: {} }, site, { cell: {} }),
  view: { lift: 0, dist: 1000, setThings: (boxes, phones) => drawn.push([wall / 1000, s.time, s.now.now - s.time, boxes.map(b => [b.id, b.x, b.y, b.heading, b.size]), phones.map(p => [p.id, p.x, p.y, p.alpha])]) },
});
for (const k of ["_panel", "_bar", "_live", "_events", "select", "say", "_mapLater"]) s[k] = () => {};
for (let k = 0; wall < (at[at.length - 1] + 0.5) * 1000; next.splice(0).forEach(f => f(wall))) {
  while (k < at.length && at[k] * 1000 <= wall) s._state(answers[k++]);
  wall += 50;
}
process.stdout.write(JSON.stringify(drawn));
"""


def play(studio, answers, at, folder):
    """What the page draws when the ``answers`` come ``at`` these times (s): the
    time, the moment that it shows, how late that is, vehicles and phones."""
    data = dict(site=ok(studio.call("site"))["doc"], kinds=ok(studio.call("hello"))["kinds"], answers=answers, at=at)
    (folder / "data.json").write_text(json.dumps(data))
    (folder / "play.js").write_text(PLAY, encoding="utf-8")
    for f in ("view3d.js", "studio.js"):
        (folder / f).write_text(page_file(f), encoding="utf-8")
    r = subprocess.run(["node", *(str(folder / f) for f in ("play.js", "data.json", "view3d.js", "studio.js"))], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the script of the page")
@pytest.mark.parametrize("speed", [1, 10])
def test_page_draws_vehicles_and_people_only_where_they_were(speed, clock, tmp_path):
    site = SiteModel.from_scene(city_grid(4, 4, seed=1), [Site([-80, 0, 32], 43, None, name="mast")])
    s = Studio(site, threaded=False, speed=speed)
    s.practice(phones=40, vehicles=12, seed=2)
    now, answers, places = None, [], {}
    for k in range(50):
        clock[0] = k / 2
        if k == 47:
            s.run(False)
        answers.append(ok(s.call("state", dict(since=now))))
        now = answers[-1]["now"]
        for n, way in answers[-1]["ways"].items():
            places.update({(n, round(t, 2)): (x, y) for t, x, y, *_ in way})
    drawn, before, turned, near = play(s, answers, [k / 2 for k in range(50)], tmp_path), {}, 0, 0
    walls = [np.array(b.footprint) for b in site.scene.buildings]
    middle = np.array([w.mean(0) for w in walls])
    for _, t, late, boxes, phones in drawn:
        assert 0 <= late < 2 + 1.6 * speed                  # no later than the phones report and the page asks
        people = np.array([p[1:3] for p in phones if p[3] == 1]).reshape(-1, 2)            # the pale ones are not heard now
        for n, x, y, heading, (length, width, _) in boxes:
            h = np.radians(heading)
            turn = np.array([[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]])
            c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / 2 * (length, width) @ turn + [x, y]
            gap = np.linalg.norm(np.maximum(np.abs((people - [x, y]) @ turn.T) - np.array(DIMENSIONS[n.split()[0]][:2]) / 2, 0), axis=1)
            assert np.all(gap > 0.4), (n, t, gap.min())     # nobody is drawn in front of a wheel
            near += np.sum(gap < 3)
            for i in np.flatnonzero(np.abs(middle - [x, y]).max(1) < 45):
                assert _separation(c, walls[i]) > 0, (n, t)
            if n in before and t > before[n][0]:            # it drives, and does not jump
                assert np.hypot(x - before[n][1], y - before[n][2]) < 17 * (t - before[n][0]) + 0.1, (n, t)
                turned += abs((heading - before[n][3] + 180) % 360 - 180)
            before[n] = (t, x, y, heading)
        for n, x, y, _ in phones:
            assert site.scene.inside(np.array([[x, y, 1.0]]))[0] < 0, (n, t)
    assert len(drawn) > 450 and turned > 60 and near > 100                             # around corners too, and close to people
    _, t, _, boxes, phones = drawn[-1]
    t = round(t, 2)
    assert t > now - 2.01 and len(boxes) > 8                                            # at the end, everybody is where they
    for k, things in (("o ", boxes), ("p ", phones)):                                   # were when the phones reported last
        assert things and all(places[k + b[0], t] == pytest.approx(b[1:3], abs=0.02) for b in things if k == "o " or b[3] == 1)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js to run the script of the page")
@pytest.mark.parametrize("speed, work", [(1, 0.2), (5, 0.3), (30, 0.3), (1, 1.6)])
def test_page_moves_everybody_evenly_on_a_slow_computer(speed, work, clock, tmp_path):
    s = Studio(SiteModel.from_scene(city_grid(3, 3), [Site([0, 0, 40], 43, None, name="mast")]), threaded=False, speed=speed)
    s.practice(phones=3, vehicles=1)
    step = s.twin.step

    def slow(now):                                          # ``work`` seconds for one of the network, when the phones report
        rounds = now // 2 - (s.twin.now or 0.0) // 2
        step(now)
        clock[0] += 0.02 + 2 * work * rounds
    s.twin.step = slow
    now, answers, at = None, [], []
    while clock[0] < 40:
        answers.append(ok(s.call("state", dict(since=now))))
        at.append(clock[0])
        now = answers[-1]["now"]
        clock[0] += 0.05 if answers[-1]["hurry"] else 0.5
    wall, t = np.array([d[:2] for d in play(s, answers, at, tmp_path)]).T
    pace = np.diff(np.interp(np.arange(10, 40), wall, t))    # from second to second, once the page knows how fast this computer is
    assert pace.mean() == pytest.approx(min(speed, 1 / work), rel=0.25) and np.all(np.abs(pace / pace.mean() - 1) < 0.3)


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
