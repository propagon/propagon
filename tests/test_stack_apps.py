"""Applications over the protocol stacks: what they send, how long it takes,
and what the queues, handovers and other users do to them."""
import math
import shutil
import subprocess
from collections import Counter

import numpy as np
import pytest

from propagon.stack import (App, Call, ControlConfig, Download, DriveTest, Game, Internet, NrCell, Ping, ProtocolBench,
                            QueueConfig, RadioTrace, StackSimulation, TcpConfig, Upload, Video, WebPage, bearer_for,
                            ip_address, read_packet, web_page, write_ip_pcap)
from propagon.system import FrameConfig, sbfd_scenario
from propagon.system.traffic import Packets

NEAR = Internet(0, core_delay=0.0)                                    # the server stands at the base station


def bench(apps, duration=2.0, mbps=100, **kw):
    """One cell; a tenth of the blocks fails, and the rest of the downlink
    carries ``mbps`` Mbit/s."""
    bits = mbps * 1e6 * 0.5e-3 / 17 / (53 / 70) * 1.11                # 17 groups, 53 of 70 symbols
    return ProtocolBench(apps=apps, duration=duration, dl_bits=bits, ul_bits=bits, **kw).run()


# ------------------------------------------------------------------ transfers
def test_files_arrive_complete():
    a = Download(size=1_000_000, start=0.1)
    r = bench([a, Upload(size=200_000), Download(user=1, size=300_000)], n_users=2)
    down, up, other = (r.apps[k] for k in ("download", "upload", "download 2"))
    assert (down.received, up.received, other.received) == (1_000_000, 200_000, 300_000)
    assert 0.1 < down.finished < 0.6 and down.sender.state in ("FIN-WAIT-2", "TIME-WAIT")
    assert down.goodput() == pytest.approx(8e6 / (down.finished - 0.1))
    t, rate = down.rate(0.05)
    assert rate.sum() * 0.05 == pytest.approx(8e6) and t[0] == pytest.approx(0.125)
    assert not hasattr(a, "finished") and a.name is None              # the simulation ran a copy
    for app in r.apps.values():                                       # nothing is lost on the way
        for d in ("DL", "UL"):
            assert app.counts[d]["sent"] == app.counts[d]["arrived"] and app.loss(d) == 0
    assert r.summary()["apps"]["upload"]["retransmissions"] == 0


def test_a_speed_test_of_fixed_length():
    apps = [Download(until=1.0), Upload(user=1, start=0.2, until=0.8), Download(user=2, size=1000, until=1.0)]
    a, b, c = bench(apps, n_users=3).apps.values()
    for x, end in ((a, 1.0), (b, 0.8)):
        assert end < x.finished < end + 0.3 and x.received == x.sender.stream.end > 1e6
    assert c.finished < 0.3 and c.received == 1000


def test_the_radio_limits_the_download():
    for mbps in (10, 40):
        d = bench([Download()], duration=3.0, mbps=mbps, internet=NEAR).apps["download"]
        assert d.goodput(1.0, 3.0) == pytest.approx(mbps * 1e6 * 1306 / 1358, rel=0.03)           # TCP and IP headers
        # what is on the way is bounded by the window of the receiver
        assert d.sender.in_flight * d.sender.mss < d.receiver.cfg.receive_buffer


def test_round_trips():
    """The delays of core network and Internet add to those of the radio."""
    want = [2 * Internet(d).delay for d in (0, 1000, 4000)]
    got = [bench([Ping(interval=0.0503, count=30)], pattern="FDD", internet=Internet(d)).apps["ping"].rtt
           for d in (0, 1000, 4000)]
    assert all(np.isfinite(x).all() for x in got)
    radio = [np.mean(x) - w for x, w in zip(got, want)]
    assert radio == pytest.approx([radio[0]] * 3, abs=1e-3) and 0.004 < radio[0] < 0.02
    p = bench([Ping(internet=Internet(4000)), Ping()], pattern="FDD", internet=Internet(0)).apps
    assert np.mean(p["ping"].rtt[:-1]) - np.mean(p["ping 2"].rtt[:-1]) == pytest.approx(want[2] - want[0], abs=1.5e-3)


# ----------------------------------------------------------------------- web
def test_steps_of_a_page():
    """Name lookup, two handshakes, page, parsing, objects: one round trip
    each over a fast radio, when everything fits into the first windows."""
    far, core = Internet(4000), 0.005
    w = WebPage(main=5000, objects=[2000] * 5, parsing=0.1, thinking=0.05)
    r = bench([w, Ping(interval=0.0503)], pattern="FDD", internet=far, mbps=400).apps
    w, trip = r["web"], np.nanmean(r["ping"].rtt)
    page, first = w.rows[0], w.rows[1]
    assert page["found"] == pytest.approx(trip - 2 * (far.delay - core), abs=5e-3)
    assert page["open"] - page["found"] == pytest.approx(trip, abs=3e-3)
    assert page["secure"] - page["open"] == pytest.approx(trip, abs=7e-3)               # 517 bytes need two grants
    assert page["done"] - page["request"] == pytest.approx(trip + 0.05, abs=5e-3) and page["request"] == page["secure"]
    assert first["wanted"] == pytest.approx(page["done"] + 0.1) and page["first"] <= page["done"]
    assert w.load_time == pytest.approx(first["wanted"] + trip, abs=5e-3) == max(x["done"] for x in w.rows)
    assert [x["object"] for x in w.rows] == ["page"] + [f"object {i}" for i in range(1, 6)] and len(w.sessions) == 1
    assert 3 < w.mos < 5


def test_http_versions():
    """HTTP/1.1 needs more connections and still more time: six handshakes,
    and a round trip for every object after the first six."""
    page = dict(main=5000, objects=[2000] * 24, parsing=0.05)
    two, one = (bench([WebPage(http=h, **page)], pattern="FDD", internet=Internet(4000), mbps=400).apps["web"]
                for h in (2, 1))
    assert len(two.sessions) == 1 and len(one.sessions) == 6
    assert one.load_time > two.load_time + 0.15
    assert Counter(x["object"] for x in one.rows) == Counter(x["object"] for x in two.rows)
    seconds = bench([WebPage(pages=3, reading=0.3, main=2000, objects=[500] * 3)], duration=6.0).apps["web"]
    assert len(seconds.loads) == 3 and seconds.loads[1] < seconds.loads[0] - 0.05       # the connection is there
    assert len({x["page"] for x in seconds.rows}) == 3
    with pytest.raises(ValueError, match="http"):
        bench([WebPage(http=3)], duration=0.1)


def test_pages_of_the_3gpp_model():
    """R1-070674: main object 10,710 bytes on average, 5.64 embedded objects,
    at most 53 (its numbers are for the distributions before truncation)."""
    rng = np.random.default_rng(1)
    pages = [web_page(rng) for _ in range(20000)]
    main, n = np.array([m for m, _ in pages]), np.array([len(x) for _, x in pages])
    assert main.mean() == pytest.approx(10710, rel=0.1) and main.min() >= 100 and main.max() <= 2e6
    assert n.mean() == pytest.approx(5.64, rel=0.03) and n.max() == 53
    assert web_page(3) == web_page(3) != web_page(4)
    w = bench([WebPage(seed=5, reading=0.2, pages=2)], duration=6.0).apps["web"]
    assert len(w.loads) == 2 and np.isfinite(w.loads).all()
    unfinished = bench([WebPage(main=10 ** 7)], duration=0.5).apps["web"]
    assert math.isnan(unfinished.load_time) and unfinished.mos == 1.0


def test_a_page_on_a_phone_that_slept():
    """The connection setup of the radio comes on top."""
    page = WebPage(main=20000, objects=[5000] * 4, start=0.6)
    awake, slept = (bench([page], duration=3.0, control=c) for c in (None, ControlConfig()))
    c, = slept.connections()
    more = slept.apps["web"].load_time - awake.apps["web"].load_time
    assert c.kind == "setup" and 0.03 < c.first - c.asked < 0.15 and more == pytest.approx(c.first - c.asked, abs=0.03)


# --------------------------------------------------------------------- video
def test_video_takes_what_the_cell_carries():
    kw = dict(segment=1.0, enough=1.0, ahead=6.0, ladder=(("S", 0.4e6), ("M", 1.2e6), ("L", 2e6)))
    v = bench([Video(**kw)], duration=12.0, mbps=2).apps["video"]
    late = [s["rate"] for s in v.segments[4:]]
    assert np.mean([x == 1.2e6 for x in late]) > 0.8 and not v.stalls and 0.1 < v.startup < 1.0
    t = np.arange(0, 12, 0.01)
    assert v.buffer(t).min() >= 0 and v.buffer(t).max() < 6.0 + 1.01
    assert v.played(12.0) == pytest.approx(12.0 - v.startup)
    assert all(s["size"] == s["rate"] / 8 and s["done"] > s["asked"] for s in v.segments)
    slow = bench([Video(**kw)], duration=12.0, mbps=0.3).apps["video"]                  # less than the lowest rate
    assert len(slow.stalls) >= 2 and slow.average_rate == 0.4e6 and slow.switches == 0
    shown = slow.played(12.0) + slow.startup + sum(x for _, x in slow.stalls)
    assert shown == pytest.approx(12.0)
    short = bench([Video(length=3.5, **kw)], duration=6.0, mbps=5).apps["video"]
    assert len(short.segments) == 4 and short.played(6.0) == pytest.approx(3.5) and not short.stalls
    s = short.summary()
    assert s["stalls"] == 0 and s["segments"] == 4 and s["startup"] == short.startup


# --------------------------------------------------------------------- calls
def test_call():
    c = bench([Call(length=8.0)], duration=9.0, internet=Internet(1000)).apps["call"]
    for way in ("DL", "UL"):
        q, h = c.quality(way), c.heard(way)
        assert q["mos"] > 4.2 and q["lost"] == q["late"] == 0
        path = np.nanmax(h["arrived"] - h["sent"])
        assert Internet(1000).delay < path < Internet(1000).delay + 0.02
        assert q["delay"] < path + 0.052 + 0.03                       # codec 52 ms, playout buffer
        gaps = np.diff(h["sent"])
        assert set(np.round(gaps[h["speech"][1:]], 3)) >= {0.02} and gaps.max() == pytest.approx(0.16)
    assert c.summary()["UL"] == c.quality("UL")


def test_call_packets_and_loss():
    """33 bytes of EVS at 13.2 kbit/s, 6 bytes for silence, 12 of RTP; radio
    errors that nobody repairs lower the score."""
    call = Call(length=6.0, seed=2)
    r = bench([call], duration=7.0, stack=dict(capture=True))
    sizes = Counter(len(read_packet(p).payload) for _, _, p in r.driver.gateway.log)
    assert set(sizes) == {33 + 12, 6 + 12}
    bad = bench([Call(length=20.0, seed=2)], duration=21.0, bler=0.04, harq_max_tx=1).apps["call"].quality("DL")
    assert 0.015 < bad["lost"] < 0.08 and bad["mos"] < r.apps["call"].quality("DL")["mos"] - 0.2


def test_a_call_next_to_a_download():
    """On a bearer of its own the call does not notice; behind the download
    in the same queue it does."""
    def run(qos):
        return bench([Download(), Call(qos=qos, start=0.5, seed=1)], duration=5.0, mbps=8, scheduler="qos"
                     ).apps["call"].quality("DL")
    own, shared = run(1), run(9)
    assert own["mos"] > 4.2 and shared["mos"] < own["mos"] - 0.4 and shared["delay"] > own["delay"] + 0.05


# --------------------------------------------------------------------- games
def test_game():
    g = bench([Game(rate=20e6, internet=NEAR)], duration=2.5, mbps=60).apps["game"]
    q = g.quality()
    assert q["shown"] == 60 and q["up"] < 0.02 and q["down"] < 0.02 and q["mos"] > 4
    n = np.array([f[1] for f in g.frames[:100]])
    assert (n == 0).all() and len(g.frames) in (150, 151)
    # 20 Mbit/s do not fit through 10: the pictures come later and later
    q = bench([Game(rate=20e6)], duration=2.5, mbps=10).apps["game"].quality()
    assert q["shown"] < 40 and q["mos"] < 2.5
    # far away it is worse, and a slow game minds less
    far = bench([Game(rate=20e6, internet=Internet(8000))], duration=2.5, mbps=60).apps["game"]
    assert far.quality()["mos"] < 3.5 and far.quality(speed="low")["mos"] > far.quality()["mos"] + 0.2


# -------------------------------------------------------------------- queues
def test_queue_management_shortens_the_wait():
    """A ping behind a download in the same queue."""
    got = {}
    for name, cc, queue in (("endless", "cubic", None), ("limit", "cubic", QueueConfig(limit=100_000)),
                            ("codel", "cubic", QueueConfig(aqm="codel")), ("l4s", "l4s", QueueConfig(aqm="l4s"))):
        qos = bearer_for(9, queue=queue)
        r = bench([Download(qos=qos, tcp=TcpConfig(cc)), Ping(qos=qos, interval=0.0503, start=1.5)], duration=4.0,
                  mbps=16, scheduler="qos").apps
        got[name] = (r["download"].goodput(1.5, 4.0) / 1e6, 1e3 * np.nanmedian(r["ping"].rtt))
        assert (r["download"].loss("DL") > 0) == (name in ("limit", "codel"))
    assert all(rate > 0.85 * 16 for rate, _ in got.values()), got
    assert got["endless"][1] > 150 and got["limit"][1] < 60 and got["codel"][1] < 45 and got["l4s"][1] < 45, got


# --------------------------------------------------------- the other simulations
def test_apps_in_the_network_simulation():
    radio = dict(sbfd_scenario("InH-FR1", per_cell=1))
    lb = radio.pop("lb")
    apps = [WebPage(user=0, main=20000, objects=[5000] * 5), Call(user=1), Download(user=2, size=500_000), Ping(user=2)]
    r = StackSimulation(lb, n_slots=1600, frame=FrameConfig.tdd(), radio=radio, apps=apps, internet=Internet(200)).run()
    assert r.apps["download"].received == 500_000 and 0.1 < r.apps["web"].load_time < 0.6
    assert r.apps["call"].quality("UL")["lost"] == 0 and np.isfinite(r.apps["ping"].rtt[:3]).all()
    assert r.flows() == {} and 0 < r.overhead()["DL"]["headers"] < 0.05


def test_apps_on_the_move():
    """A handover interrupts a download and a call for less than 50 ms; the
    packets are forwarded, and TCP has nothing to repeat."""
    seconds = 5.0
    metres = np.linspace(180, 330, int(100 * seconds))
    trace = RadioTrace(np.stack([5 - 128.1 - 37.6 * np.log10(np.hypot(metres - x, 30) / 1000) for x in (0, 500)], 1))
    cells = [NrCell(pci=10, identity=0x100), NrCell(pci=20, identity=0x200)]
    apps = [Download(start=0.5, tcp=TcpConfig(receive_buffer=80_000)), Call(start=1.0), Ping(start=0.5, interval=0.02)]
    r = DriveTest(cells, duration=seconds, traces=[trace], seed=1, apps=apps,
                  control=ControlConfig(inactivity=math.inf)).run()
    move, = r.moves()
    assert move.kind == "handover" and move.interruption < 0.06
    d = r.apps["download"]
    assert d.sender.stats["retransmissions"] == d.sender.stats["timeouts"] == 0 and d.received > 5e6
    t = np.array([a for a, _ in d.arrivals])
    assert 0.03 < np.diff(t[t > 1.0]).max() < 0.1
    assert np.isfinite(r.apps["ping"].rtt[:-20]).all()


def test_apps_next_to_a_traffic_table():
    rng = np.random.default_rng(1)
    n = 200
    table = Packets(np.zeros(n, int), np.sort(rng.uniform(0, 0.8, n)), np.full(n, 8000.0), np.full(n, math.inf),
                    np.zeros(n, int), ["files"], "DL")
    r = bench([Ping(), Download(size=300_000, qos=8)], duration=1.5, traffic=table, flows={"files": 9})
    assert np.isfinite(r.packets("DL")["done"]).all() and r.apps["download"].received == 300_000
    assert len(r.driver.bearers) == 2 and np.isfinite(r.apps["ping"].rtt[:-1]).all()


# ------------------------------------------------------------- own apps, captures
def test_writing_an_app():
    class Sensor(App):
        kind = "sensor"

        def begin(self):
            self.got = []
            self.server.udp[1883] = lambda address, port, data: self.got.append((self.now, data))
            self.measure(0)

        def measure(self, n):
            self.phone.send_udp(1883, self.server.address, 1883, b"%d" % n)
            self.later(0.25, lambda: self.measure(n + 1))
    s = bench([Sensor(start=0.1, internet=NEAR)], duration=1.0).apps["sensor"]
    assert [int(x) for _, x in s.got] == [0, 1, 2, 3] and s.got[0][0] < 0.12 and s.summary() == {}
    with pytest.raises(NotImplementedError):
        bench([App()], duration=0.1)
    with pytest.raises(ValueError, match="no user 3"):
        bench([Ping(user=3)], duration=0.1)


def test_captures(tmp_path):
    r = bench([WebPage(main=5000, objects=[1000]), Ping(user=1, count=3), Call(user=1, length=0.5)], n_users=2,
              stack=dict(capture=True), duration=1.5)
    log = r.driver.gateway.log
    assert [t for t, _, _ in log] == sorted(t for t, _, _ in log)
    assert all(read_packet(p, check=True).valid and len(p) <= 1358 for _, _, p in log)
    n = {place: write_ip_pcap(tmp_path / f"{place}.pcap", r.driver, place) for place in ("phone", "server")}
    dns = sum(53 in (read_packet(p).sport, read_packet(p).dport) for _, _, p in log)
    assert n["phone"] + n["server"] == len(log) and n["phone"] == n["server"] + dns and dns == 2
    one = write_ip_pcap(tmp_path / "one.pcap", r.driver, user=1)
    assert 0 < one < n["phone"] and (tmp_path / "one.pcap").stat().st_size == 24 + sum(
        16 + len(p) for _, place, p in log if place == "phone" and ip_address("10.45.0.1") in (
            read_packet(p).src, read_packet(p).dst))
    with pytest.raises(ValueError, match="place"):
        write_ip_pcap(tmp_path / "x.pcap", r.driver, "roof")
    with pytest.raises(ValueError, match="no apps"):
        write_ip_pcap(tmp_path / "x.pcap", ProtocolBench(duration=0.01).run().driver)
    assert not bench([Ping()], duration=0.2, stack=dict(capture=False)).driver.gateway.log
    if shutil.which("tshark"):
        out = subprocess.run(["tshark", "-r", tmp_path / "phone.pcap", "-o", "ip.check_checksum:TRUE", "-o",
                              "tcp.check_checksum:TRUE", "-o", "udp.check_checksum:TRUE", "-T", "fields", "-e",
                              "_ws.col.Protocol", "-e", "_ws.expert.message", "-e", "tls.handshake.type", "-e",
                              "dns.qry.name"], capture_output=True, text=True, check=True).stdout.splitlines()
        rows = [x.split("\t") for x in out]
        assert len(rows) == n["phone"] and not any("alformed" in x or "incorrect" in x for x in out)
        assert {x[0] for x in rows} >= {"DNS", "TCP", "ICMP"}
        assert [x[2] for x in rows if x[2]] == ["1", "2"] and rows[0][3] == "web.example"
