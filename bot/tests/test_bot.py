"""The bot against a stand-in for Telegram's server and for the map server. Nothing here uses the internet.

Run with ``python -m pytest bot/tests`` from the repository."""
import io
import json
import os
import random
import sys
import threading
import time
import zipfile
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pytest

pytest.importorskip("matplotlib")
Image = pytest.importorskip("PIL.Image")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from propagon_bot import __main__ as entry  # noqa: E402
from propagon_bot import jobs, limits, quick, sims, texts, tiles  # noqa: E402
from propagon_bot.app import Bot, distance, news, signal_text  # noqa: E402
from propagon_bot.search import Docs  # noqa: E402
from propagon_bot.telegram import Telegram, TelegramError  # noqa: E402

TOKEN = "123:TEST-token"
PLACE = (41.8685, -87.6244)
ROWS = [dict(k="topic", t="Reconfigurable surfaces (RIS)", u="docs/ris/", a=["ris", "intelligent surface"], s="Guides",
             h="A RIS is a panel of elements that reflect with a chosen phase.", w="Panels that steer waves.",
             l=[["demo", "Live demo: RIS focus", "demos/#ris"]]),
        dict(k="topic", t="Overview", u="docs/", s="Getting started", w="What Propagon is and where to start."),
        dict(k="topic", t="Install", u="docs/install/", a=["pip"], s="Getting started", w="Install with pip."),
        dict(k="api", t="propagon.ris.RIS", u="docs/api/propagon.ris/", s="API reference", d="A RIS panel.")]


def overpass_answer():
    """The Chicago block of the test data in the format of an Overpass server."""
    src = json.loads((ROOT.parent / "tests" / "data" / "chicago_1130_s_michigan.geojson").read_text())
    out = []
    for i, f in enumerate(src["features"]):
        g = f["geometry"]
        rings = [g["coordinates"][0]] if g["type"] == "Polygon" else [p[0] for p in g["coordinates"]]
        tags = {k: str(v) for k, v in f["properties"].items() if v is not None}
        out += [dict(type="way", id=100 * i + k, nodes=[], tags={"building": "yes", **tags},
                     geometry=[dict(lat=c[1], lon=c[0]) for c in r]) for k, r in enumerate(rings)]
    return json.dumps(dict(elements=out))


class Fake(ThreadingHTTPServer):
    """Records every call; files and the map are served too."""

    def __init__(self):
        self.calls, self.files, self.fail, self.maps, self.n = [], {}, [], [], 100
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), FakeHandler)
        threading.Thread(target=self.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server_port}"

    def of(self, method):
        with self.lock:
            return [a for m, a in self.calls if m == method]

    def wait(self, method, n=1, seconds=90):
        end = time.time() + seconds
        while time.time() < end:
            if len(self.of(method)) >= n:
                return self.of(method)
            time.sleep(0.05)
        raise AssertionError(f"no {method}; got {[(m, a.get('text')) for m, a in self.calls]}")


class FakeHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, data):
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send(200, self.server.files[self.path.rsplit("/", 1)[1]])

    def do_POST(self):
        body, s = self.rfile.read(int(self.headers["Content-Length"])), self.server
        path = urlparse(self.path).path
        if path == "/map":
            s.maps.append(body.decode())
            return self._send(200, overpass_answer().encode())
        token, method = path.removeprefix("/bot").rsplit("/", 1)
        assert token == TOKEN
        kind = self.headers["Content-Type"]
        if kind.startswith("multipart"):
            msg = BytesParser().parsebytes(b"Content-Type: " + kind.encode() + b"\r\n\r\n" + body)
            args = {}
            for p in msg.get_payload():
                v = p.get_payload(decode=True)
                args[p.get_param("name", header="content-disposition")] = v if p.get_filename() else v.decode()
        else:
            args = json.loads(body)
        if s.fail:
            code, extra = s.fail.pop(0)
            return self._send(code, json.dumps(dict(ok=False, error_code=code, description="no", **extra)).encode())
        with s.lock:
            s.n += 1
            s.calls.append((method, args))
        r = {"getMe": dict(id=1, username="PropagonBot"), "getFile": dict(file_path="photos/" + str(args.get("file_id")))}
        self._send(200, json.dumps(dict(ok=True, result=r.get(method, dict(message_id=s.n)))).encode())


@pytest.fixture
def tg(tmp_path, monkeypatch):
    f = Fake()
    monkeypatch.setenv("BOT_OVERPASS_URL", f.url + "/map")
    monkeypatch.setenv("BOT_CACHE", str(tmp_path / "maps"))
    monkeypatch.setenv("PYTHONPATH", str(ROOT.parent))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    yield f
    f.shutdown()


@pytest.fixture
def bot(tg):
    b = Bot(Telegram(TOKEN, tg.url), docs=Docs(rows=ROWS))
    b.hello()
    yield b
    b.queue.close()


def msg(n=1, chat="private", user=7, **kw):
    return dict(message=dict(message_id=n, chat=dict(id=50, type=chat), **{"from": dict(id=user, is_bot=False)}, **kw))


def press(data, user=7):
    return dict(callback_query=dict(id="q", data=data, message=dict(message_id=9, chat=dict(id=50, type="private")),
                                    **{"from": dict(id=user)}))


def at(p, **kw):
    return dict(latitude=p[0], longitude=p[1], **kw)


# ---------------------------------------------------------------- commands and questions
def test_commands_and_questions(bot, tg):
    assert bot.name == "PropagonBot" and len(tg.of("setMyCommands")[0]["commands"]) == len(texts.COMMANDS)
    assert len(texts.ABOUT) <= 120 and len(texts.DESCRIPTION) <= 512                      # Telegram's limits
    for c, about in texts.COMMANDS:
        assert hasattr(bot, "do_" + c) and len(about) <= 256
    for t in ("/start", "/help", "/privacy", "/loss uma 3.5 500", "/ask how does a RIS work?", "what is a RIS",
              "/city chicago", "/jobs", "/cancel", "/nothing", "/sim banana", "/loss umi 500 100",
              "What is Propagon?"):
        bot.handle(msg(text=t))
    said = [a["text"] for a in tg.of("sendMessage")]
    hello = tg.of("sendPhoto")[0]
    assert "JuliaSpace" in hello["caption"] and hello["photo"][:3] == b"\xff\xd8\xff" and len(hello["caption"]) < 1024
    said.insert(0, "")                                             # /start answers with the picture
    assert len(said) == 13 and all(len(s) < 4096 for s in said)
    assert "@PropagonBot umi 28 150" in said[1]
    assert "UMa · 3.5 GHz · 500 m" in said[3]
    assert "docs/ris/" in said[4] and "RIS focus" in said[4] and said[4] == said[5]
    assert "chicago-loop" in said[6] and "0.5 to 100 GHz" in said[11]
    assert "Overview" in said[12]


def test_groups_and_flood(bot, tg):
    bot.handle(msg(chat="group", text="what is a RIS"))                                   # not meant for the bot
    bot.handle(msg(chat="group", text="/help@OtherBot"))
    bot.handle(msg(chat="group", location=at(PLACE)))
    assert not tg.of("sendMessage")
    bot.handle(msg(chat="group", text="@PropagonBot what is a RIS"))
    assert tg.of("sendMessage")[0]["reply_parameters"]["message_id"] == 1
    for _ in range(limits.MESSAGES_PER_MINUTE + 5):
        bot.handle(msg(text="/jobs", user=8))
    assert len(tg.of("sendMessage")) == limits.MESSAGES_PER_MINUTE + 1


def test_inline_and_quiz(bot, tg):
    for q in ("umi 28 150", "surface", "", "umi 28 1"):
        bot.handle(dict(inline_query=dict(id="1", query=q, **{"from": dict(id=7)})))
    a, b, c, d = [x["results"] for x in tg.of("answerInlineQuery")]
    assert "UMi, 28 GHz, 150 m" in a[0]["title"] and "RIS" in b[0]["title"] and c and "Out of range" in d[0]["title"]
    bot.handle(msg(text="/quiz"))
    p = tg.of("sendPoll")[0]
    assert p["type"] == "quiz" and len(p["options"]) == 4 and p["correct_option_ids"][0] in range(4)
    for k in range(200):
        q = quick.quiz_question(random.Random(k))
        assert len(q["question"]) <= 300 and len(q["why"]) <= 200 and len(set(q["options"])) == 4


def test_start_buttons(bot, tg):
    keys = [k for row in texts.START_KEYS for k in row]
    assert all(len(k.get("callback_data", "").encode()) <= 64 for k in keys)
    for k in ("near", "job", "quiz", "help", "message"):                                 # the last one is not a button
        bot.handle(press("go:" + k))
    near, job, helped = tg.of("sendMessage")
    assert near["reply_markup"]["keyboard"][0][0]["request_location"] and "SEND A JOB" in job["text"]
    assert "@PropagonBot" in helped["text"] and len(tg.of("sendPoll")) == 1 and len(tg.of("sendDocument")) == 1
    bot.handle(dict(callback_query=dict(id="q", data="go:near", message=dict(message_id=9, chat=dict(id=50, type="group")),
                                        **{"from": dict(id=7)})))
    assert "reply_markup" not in tg.of("sendMessage")[-1]                                 # not allowed in groups
    bot._welcome = "known"
    bot.handle(msg(text="/start"))
    assert tg.of("sendPhoto")[-1]["photo"] == "known"
    tg.fail = [(400, {})]
    bot.handle(msg(text="/start"))
    assert tg.of("sendPhoto")[-1]["photo"][:3] == b"\xff\xd8\xff"


def test_headlines():
    assert texts.head("Coverage · 3.5 GHz · 20 m") == "<b>COVERAGE · 3.5 GHz · 20 m</b>"
    assert texts.head("InF-DH <a>") == "<b>InF-DH &lt;A&gt;</b>" and texts.caps("UMi and RMa") == "UMi AND RMa"
    assert texts.stats(("1 %", "a & b")) == "<blockquote><b>1 %</b>  a &amp; b</blockquote>"


def test_numbers():
    assert quick.parse("uma 3.5 200") == ("UMa", 3.5, 200)
    assert quick.parse("umi, 28GHz, 1.5 km") == ("UMi", 28, 1500)
    assert quick.parse("how does fading work") is None and quick.parse("uma 1.2.3 5") is None
    r = quick.path_loss("UMi", 28.0, 100.0)                       # TR 38.901 Table 7.4.1-1 by hand
    d3 = (100 ** 2 + 8.5 ** 2) ** 0.5
    from math import log10
    assert r["los"] == pytest.approx(32.4 + 21 * log10(d3) + 20 * log10(28), abs=0.01)
    assert r["nlos"] == pytest.approx(35.3 * log10(d3) + 22.4 + 21.3 * log10(28), abs=0.01)


# ---------------------------------------------------------------- jobs
def test_coverage_link_and_channel(bot, tg):
    bot.handle(msg(location=at(PLACE)))
    keys = [b for row in tg.of("sendMessage")[0]["reply_markup"]["inline_keyboard"] for b in row]
    assert len(keys) == 4 and all(len(b["callback_data"].encode()) <= 64 for b in keys)
    bot.handle(press(keys[0]["callback_data"]))
    p = tg.wait("sendPhoto")[0]
    assert "COVERAGE · 3.5 GHz" in p["caption"] and p["photo"][:4] == b"\x89PNG"
    assert "41.868" in tg.maps[0] and "41.8685" not in tg.maps[0]                         # the exact place stays here

    first = dict(message_id=1, chat=dict(id=50, type="private"), location=at((41.8685, -87.6238)))
    bot.handle(msg(2, location=at((41.8695, -87.6241)), reply_to_message=first))
    keys = tg.of("sendMessage")[-1]["reply_markup"]["inline_keyboard"][0]
    assert keys[0]["callback_data"].startswith("ln:") and len(keys[0]["callback_data"].encode()) <= 64
    bot.handle(press(keys[0]["callback_data"]))
    assert "path loss" in tg.wait("sendPhoto", 2)[1]["caption"]
    assert tg.wait("sendDocument")[0]["document"].startswith(b"delay_ns")

    bot.handle(msg(3, text="/sim umi 28 120"))
    assert "import propagon as pg" in tg.wait("sendPhoto", 3)[2]["caption"]
    tg.wait("deleteMessage", 3)


def test_photo_and_picture_quiz(bot, tg):
    b = io.BytesIO()
    Image.radial_gradient("L").resize((400, 300)).convert("RGB").save(b, "JPEG")
    tg.files.update(big=b.getvalue())
    bot.handle(msg(photo=[dict(file_id="small", width=90), dict(file_id="big", width=400)]))
    assert "blocks" in tg.wait("sendPhoto")[0]["caption"]
    bot.handle(msg(text="/quiz path"))
    tg.wait("sendPoll")
    assert "%" in tg.of("sendPoll")[0]["explanation"] and len(tg.of("sendPhoto")) == 2


def test_setup_job(bot, tg):
    tg.files["f"] = texts.EXAMPLE.encode()
    bot.handle(msg(document=dict(file_id="f", file_name="setup.toml")))
    assert "JOB DONE" in tg.wait("sendPhoto")[0]["caption"]
    z = zipfile.ZipFile(io.BytesIO(tg.wait("sendDocument")[0]["document"]))
    assert {"results/summary.json", "results/coverage.npz"} <= set(z.namelist())
    tg.files["bad"] = b'[simulation]\nmodel="magic"\n'
    bot.handle(msg(document=dict(file_id="bad", file_name="x.toml")))
    end = time.time() + 30
    while time.time() < end and not any("simulation.model" in a["text"] for a in tg.of("sendMessage")):
        time.sleep(0.05)
    assert "simulation.model" in tg.of("sendMessage")[-1]["text"]


@pytest.mark.parametrize("change, why", [
    (("scenario = \"UMi\"", "scenario = \"/etc/passwd.json\""), "scenario"),
    (("location = [41.8685, -87.6244]", "osm = \"/etc/passwd\""), "does not work"),
    (("location = [41.8685, -87.6244]", "geojson = \"http://10.0.0.1/\""), "does not work"),
    (("41], y", "4000], y"), "links"),
    (("41], y", "nan], y"), "grid points"),
    (("radius_m = 200", "radius_m = 20000"), "radius_m"),
    (("[output]", "[raytrace]\nn_rays = 1000000000\n[output]"), "does not work"),
    (("[output]", "[raytrace]\nmax_depth = 9\n[output]"), "max_depth"),
    (("fc = 3.5e9", "fc = \"a\""), "read"),
    (("[scene]", "[hybrid]\nseed = 1\n[scene]"), "hybrid"),
    (("[simulation]", "simulation = 3\n[other]"), "")])
def test_setups_that_are_refused(change, why):
    assert change[0] in texts.EXAMPLE
    with pytest.raises(sims.Problem) as e:
        sims.check_setup(texts.EXAMPLE.replace(*change))
    assert why in str(e.value)


def test_queue_limits_and_the_token(tg, monkeypatch, tmp_path):
    (tmp_path / "propagon_bot").mkdir()
    done, q = [], jobs.Queue(1)

    def job(user, kind="channel", **args):
        return jobs.Job(user, 1, "t", kind, args or dict(scenario="UMi", ghz=3.5, metres=50, seed=1),
                        lambda j, r, d: done.append((j, r, Path(d, "log.txt").read_text())))
    try:
        monkeypatch.setattr(limits, "JOB_SECONDS", 0.2)
        q.add(job(1))
        q.add(job(1))
        with pytest.raises(jobs.Refused, match="already"):
            q.add(job(1))
        while len(done) < 2:
            time.sleep(0.05)
        assert "longer than" in done[0][1]["error"]
        monkeypatch.setattr(limits, "JOB_SECONDS", 60)
        q.add(job(2, "setup", text="x"))
        q.add(job(3))
        assert q.cancel(3) == 1 and not q.of(3)
        while len(done) < 3:
            time.sleep(0.05)
        assert "could not read" in done[2][1]["error"] and len(done) == 3
        q._hour = limits.Rate(1, 3600)
        q.add(job(4))
        with pytest.raises(jobs.Refused, match="in an hour"):
            q.add(job(4))
    finally:
        q.close()
    assert not [k for k in jobs.KEEP_ENV if "TOKEN" in k]


@pytest.mark.skipif(sys.platform != "linux", reason="memory limits need Linux")
def test_memory_limit(tg):
    done, q = [], jobs.Queue(1)
    old, limits.JOB_MEMORY_MB = limits.JOB_MEMORY_MB, 60
    try:
        q.add(jobs.Job(1, 1, "t", "coverage", dict(lat=PLACE[0], lon=PLACE[1]), lambda j, r, d: done.append(r)))
        while not done:
            time.sleep(0.05)
    finally:
        limits.JOB_MEMORY_MB = old
        q.close()
    assert "memory" in done[0]["error"]


# ---------------------------------------------------------------- live location
def test_live_location(bot, tg):
    m = msg(5, location=at(PLACE, live_period=900))["message"]
    bot.handle(dict(message=m))
    tg.wait("sendPhoto")
    end = time.time() + 20
    while time.time() < end and not any("YOUR SIGNAL" in a["text"] for a in tg.of("sendMessage")):
        time.sleep(0.05)
    assert any("YOUR SIGNAL" in a["text"] for a in tg.of("sendMessage"))
    s = next(iter(bot._live.values()))
    step = 60 / 111_320
    s["last"] = 0
    bot.handle(dict(edited_message=dict(m, location=at((PLACE[0] + step, PLACE[1] + step), live_period=900))))
    assert len(tg.of("editMessageText")) == 1
    bot.handle(dict(edited_message=dict(m, location=at((PLACE[0] + step, PLACE[1]), live_period=900))))
    assert len(tg.of("editMessageText")) == 1                                             # not more often than every 4 s
    bot.handle(dict(edited_message=dict(m, location=at((PLACE[0] + 5 * step, PLACE[1]), live_period=900))))
    tg.wait("sendPhoto", 2)                                                               # walked off the map: a new one
    bot.handle(dict(edited_message=dict(m, location=at(PLACE))))
    assert not bot._live


def tile(shapes, size=4096):
    """A map tile with one layer; ``shapes``: (rings in tile units, tags)."""
    import struct

    def num(v):
        out = b""
        while v > 127:
            out, v = out + bytes([v & 127 | 128]), v >> 7
        return out + bytes([v])

    def part(n, data):
        return num(n << 3 | 2) + num(len(data)) + data

    keys, values, body = [], [], b""
    for rings, tags in shapes:
        t, g, at = [], [], (0, 0)
        for k, v in tags.items():
            keys.append(k)
            values.append(num(7 << 3) + num(v) if isinstance(v, bool) else num(3 << 3 | 1) + struct.pack("<d", v))
            t += [len(keys) - 1, len(values) - 1]
        for r in rings:
            for k, p in enumerate(r):
                g += [9] if k == 0 else [(len(r) - 1) << 3 | 2] if k == 1 else []
                g += [(d << 1) ^ (d >> 31) for d in (p[0] - at[0], p[1] - at[1])]
                at = p
            g.append(15)
        body += part(2, part(2, b"".join(map(num, t))) + num(3 << 3) + num(3) + part(4, b"".join(map(num, g))))
    other = part(3, part(1, b"water"))
    return other + part(3, part(1, b"building") + body + b"".join(part(3, k.encode()) for k in keys)
                        + b"".join(part(4, v) for v in values) + num(5 << 3) + num(size))


def square(x, y, a):
    return [(x, y), (x + a, y), (x + a, y + a), (x, y + a)]


def test_map_tiles(tg, tmp_path, monkeypatch, capsys):
    import gzip
    import math

    import propagon as pg
    n = 2 ** 14
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * 6093.5 / n))))
    lon = 4206.0 / n * 360 - 180                                                          # on the edge of two tiles
    unit = 40_075_017 * math.cos(math.radians(lat)) / n / 4096                             # metres
    left = tile([([square(4056, 2000, 120)], dict(render_height=30.0))])                   # 80 units past the edge
    right = tile([([square(-40, 2000, 120)], dict(render_height=30.0)),
                  ([square(300, 2048, 40), square(310, 2058, 10)[::-1]], dict(render_height=5.0)),
                  ([square(100, 2048, 40)], dict(render_height=9.0, hide_3d=True)),
                  ([square(4000, 2048, 40)], dict(render_height=9.0))])
    tg.files.update({"planet": json.dumps(dict(tiles=[tg.url + "/planet/1/{z}-{x}-{y}"])).encode(),
                     "14-4205-6093": gzip.compress(left), "14-4206-6093": right})
    monkeypatch.delenv("BOT_OVERPASS_URL")
    monkeypatch.setenv("BOT_TILES_URL", tg.url + "/planet")
    s = pg.from_osm(sims._map_text(lat, lon, 100.0), origin=(lat, lon))
    b = sorted(s.buildings, key=lambda b: b.footprint[:, 0].min())
    assert not tg.maps and [round(q.top) for q in b] == [30, 30, 10]                       # 10 m where no height is mapped
    assert b[0].footprint[:, 0].min() == pytest.approx(-40 * unit, rel=0.01)
    assert b[0].footprint[:, 0].max() == pytest.approx(0, abs=0.01) == b[1].footprint[:, 0].min()
    assert b[1].footprint[:, 0].max() == pytest.approx(80 * unit, rel=0.01)
    assert b[1].footprint[:, 1].max() == pytest.approx(48 * unit, rel=0.01)                # north is up
    # the reserve: without tiles the Overpass server answers
    monkeypatch.setenv("BOT_TILES_URL", "http://127.0.0.1:9/planet")
    monkeypatch.setattr("propagon.scene.OVERPASS_MIRRORS", (tg.url + "/map",))
    assert "elements" in sims._map_text(*PLACE, 100.0) and len(tg.maps) == 1
    assert "map tiles" in capsys.readouterr().err
    tg.files["planet"] = json.dumps(dict(tiles=["file:///etc/{z}{x}{y}"])).encode()
    with pytest.raises(ValueError):
        tiles.fetch(*PLACE, 100.0, tg.url + "/planet")


def test_dense_town(tg, tmp_path, monkeypatch):
    monkeypatch.setattr(sims, "MAX_BUILDINGS", 24)          # 27 in the whole map
    s, radius = sims._scene(*PLACE, sims.RADIUS, shrink=True)
    assert 0 < s.n_buildings <= 24 and {b["building"] for b in s._blocks} == set(range(s.n_buildings))
    r = sims.coverage(str(tmp_path), *PLACE, live=True)
    assert "instead of 500 m" in r["text"] and 60 <= r["grid"]["half"] < 250


def test_signal_text():
    g = dict(lat=0.0, lon=0.0, ghz="3.5", half=20.0, rx=[[999.0, -80.0, -200.0]] * 3, los=[[0, 1, 0]] * 3,
             rate=[[0, 500.0, 0]] * 3, mast=[0, 0, 10], where="here")
    assert "-80 dBm" in signal_text(g, (0, 0)) and "500 Mbit/s" in signal_text(g, (0, 0))
    assert "No signal" in signal_text(g, (0, 20 / 111_320))
    assert "off the map" in signal_text(g, (0, 100 / 111_320))
    assert distance((60, 0), (60, 0.001))[0] == pytest.approx(55.66, abs=0.1)


# ---------------------------------------------------------------- connection
def test_client(tg):
    t = Telegram(TOKEN, tg.url)
    tg.fail = [(429, dict(parameters=dict(retry_after=0)))]
    assert t.call("sendMessage", chat_id=1, text="a")["message_id"]
    tg.fail = [(403, {})]
    with pytest.raises(TelegramError) as e:
        t.call("sendMessage", chat_id=1, text="a")
    assert e.value.code == 403 and TOKEN not in str(e.value)
    with pytest.raises(TelegramError) as e:
        Telegram(TOKEN, "http://127.0.0.1:9").call("getMe", tries=1)
    assert TOKEN not in str(e.value)
    with pytest.raises(ValueError):
        Telegram("")


def test_webhook(bot, tg):
    import urllib.error
    import urllib.request
    s = entry.server(bot, 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_port}"
    up = json.dumps(dict(update_id=1, **msg(text="/start"))).encode()
    try:
        assert urllib.request.urlopen(url + "/health").status == 200
        with pytest.raises(urllib.error.HTTPError, match="403"):
            urllib.request.urlopen(urllib.request.Request(url + "/telegram", data=up))
        for _ in range(2):                                                                # delivered twice, answered once
            urllib.request.urlopen(urllib.request.Request(
                url + "/telegram", data=up, headers={"X-Telegram-Bot-Api-Secret-Token": bot.tg.webhook_secret}))
        tg.wait("sendPhoto")
        time.sleep(0.3)
        assert len(tg.of("sendPhoto")) == 1
    finally:
        s.shutdown()


def test_announce(tg, tmp_path, monkeypatch):
    r = dict(tag_name="v9.0.0", name="Propagon 9.0.0", html_url="https://github.com/x", prerelease=False, draft=False,
             body="## New\n- **One** <b>&\n- [two](http://a)\n" + "- more\n" * 400)
    f = tmp_path / "e.json"
    real = entry.Telegram
    monkeypatch.setattr(entry, "Telegram", lambda t: real(t, tg.url))
    monkeypatch.setenv("TELEGRAM_CHANNEL", "@propagon")
    for tag in ("atlas-2", "v9.0.0"):
        f.write_text(json.dumps(dict(release=dict(r, tag_name=tag))))
        assert entry.main(["announce", str(f)]) == 0
    a = tg.of("sendMessage")
    assert len(a) == 1 and a[0]["chat_id"] == "@propagon" and "propagon==9.0.0" in a[0]["text"] and len(a[0]["text"]) < 2000
    assert "One &lt;b&gt;&amp;" in news(r) and "• two" in news(r)


def test_program_polls_and_stops(tg):
    import signal
    import subprocess
    env = dict(os.environ, TELEGRAM_API_SERVER=tg.url, PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT.parent))))
    env.pop("PORT", None)
    p = subprocess.Popen([sys.executable, "-m", "propagon_bot"], env=env, stderr=subprocess.PIPE)
    try:
        a = tg.wait("getUpdates")[0]
        assert a["timeout"] == 30 and "inline_query" in a["allowed_updates"]
    finally:
        p.send_signal(signal.SIGTERM)
        err = p.communicate(timeout=20)[1].decode()
    assert "@PropagonBot" in err and TOKEN not in err
