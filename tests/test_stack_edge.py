"""Servers at the edge of the network: computing with queues, the way to a
site, what happens when the phone moves on (TS 23.548), and tasks that a phone
shares with a server (TR 22.874)."""
import math

import numpy as np
import pytest

from propagon.stack import (App, Computer, Download, DriveTest, EdgeNetwork, EdgeSite, EventClock, Game, Internet,
                            NrCell, Offload, Ping, Processor, ProtocolBench, RadioTrace, Split, Upload, Video, WebPage,
                            change_answer, change_command, edge_tables, icmp_echo, ip_address, ip_text,
                            network_splits, read_message, read_packet, read_session_message, replace_address,
                            tcp_packet, udp_packet)
from propagon.stack.ip import checksum
from propagon.stack.payloads import dns_read
from propagon.system.mec import mm1_sojourn

BETWEEN, NEAR = 0.010, 0.001
CELLS = [NrCell(pci=11 * (i + 1), identity=0x110 * (i + 1), fc=3.5e9, scs_khz=30, prbs=106) for i in range(2)]


def travel(*apps, duration=3.0, start=0.8, until=1.8, back=None, sites=None, stack=None, **net):
    """A phone goes from the cell of site "west" to that of site "east" (and
    ``back`` at this time)."""
    t = np.arange(round(100 * duration)) / 100
    f = np.clip((t - start) / (until - start), 0, 1)
    if back is not None:
        f -= np.clip((t - back) / (until - start), 0, 1)
    trace = RadioTrace(np.stack([-70 - 30 * f, -100 + 30 * f], 1))
    net = EdgeNetwork(sites or [EdgeSite("west", (0,), NEAR), EdgeSite("east", (1,), NEAR)],
                      **dict(dict(between=BETWEEN), **net))
    return DriveTest(CELLS, duration=duration, traces=[trace], load=0.0, apps=list(apps), internet=net, seed=1,
                     stack=stack or {}).run()


def bench(*apps, internet=None, duration=1.0, **kw):
    kw = dict(dict(dl_bits=5000.0, ul_bits=5000.0, bler=0.0), **kw)
    return ProtocolBench(apps=list(apps), internet=internet or EdgeNetwork([EdgeSite("here")]), duration=duration, **kw)


def median(ping, t0, t1):
    s, r = np.array(ping.sent), np.array(ping.rtt)
    return np.nanmedian(r[(s >= t0) & (s < t1)])


# --------------------------------------------------------------- computers
def queue(speed, workers, load, n=60_000, gap=1.0, seed=3, **kw):
    """Tasks at random times with random work; mean time until they are done."""
    clock, rng = EventClock(), np.random.default_rng(seed)
    c = Computer(clock, Processor(speed, workers, **kw), seed)
    times, work = np.cumsum(rng.exponential(gap, n)), rng.exponential(load * workers * gap * speed, n)

    def arrive(i):
        c.submit(work[i], lambda: None)
        if i + 1 < n:
            clock.at(times[i + 1], lambda: arrive(i + 1))
    clock.at(times[0], lambda: arrive(0))
    clock.run()
    a, _, b = np.array(c.log).T
    return np.mean((b - a)[n // 20:]), c.busy / clock.now / workers


def test_a_queue_has_the_delay_of_queueing_theory():
    delay, busy = queue(2.0, 1, 0.7)
    assert delay == pytest.approx(float(mm1_sojourn(1.0, 1 / 0.7)), rel=0.06) and busy == pytest.approx(0.7, rel=0.02)
    # three workers: Erlang's formula
    a, m = 2.1, 3
    wait = a**m / math.factorial(m) * m / (m - a)
    wait /= sum(a**k / math.factorial(k) for k in range(m)) + wait
    assert queue(1.0, m, 0.7)[0] == pytest.approx(0.7 * m + wait * 0.7 * m / (m - a), rel=0.06)


def test_tasks_of_others_make_a_task_wait():
    p = Processor(1e9, load=0.6, other=0.02)
    clock = EventClock()
    c, waits = Computer(clock, p, 5), []

    def ask():                                                        # never in the way of the others
        waits.append(c.waiting)
        clock.at(clock.now + 0.5, ask)
    ask()
    clock.run(10_000)
    assert np.mean(waits) == pytest.approx(0.6 / 0.4 * 0.02, rel=0.08)
    a, b, e = c.submit(2e6, lambda: None)
    assert b >= a and e - b == pytest.approx(0.002)
    assert Processor(1e9, overhead=0.003).time(1e6) == pytest.approx(0.004)
    for bad in (dict(speed=0), dict(workers=0), dict(load=1.0)):
        with pytest.raises(ValueError):
            Processor(**bad)


# --------------------------------------------------------------- addresses
def test_another_address_leaves_the_packet_valid():
    rng = np.random.default_rng(2)
    for _ in range(300):
        a, b, c, d = (int(x) for x in rng.integers(1, 1 << 32, 4))
        data, p, q = rng.bytes(int(rng.integers(0, 50))), int(rng.integers(1, 1 << 16)), int(rng.integers(1, 1 << 16))
        for make in (lambda x, y: tcp_packet(x, p, y, q, 77, 88, 16, 999, data),
                     lambda x, y: udp_packet(x, p, y, q, data), lambda x, y: icmp_echo(x, y, 5, 6, data)):
            assert replace_address(make(a, b), dst=c) == make(a, c)
            assert replace_address(make(a, b), src=d) == make(d, b)
            assert replace_address(make(a, b), c, d) == make(c, d)


# ------------------------------------------------------------ the way to a site
def test_a_site_near_the_cell_is_reached_faster():
    rtt = {}
    for name, net in (("edge", EdgeNetwork([EdgeSite("here", delay=0.001)])), ("cloud", Internet(500))):
        rtt[name] = bench(Ping(interval=0.02), internet=net).run().apps["ping"].summary()["median_ms"]
    assert rtt["cloud"] - rtt["edge"] == pytest.approx(2e3 * (Internet(500).delay - 0.001), abs=0.51)

    net = EdgeNetwork([EdgeSite("a", (0, 1), 0.001), EdgeSite("b", (2,), 0.002)],
                      between=lambda x, y: {("a", "b"): 0.004, ("b", "a"): 0.006}[x, y])
    assert [net.near(c) for c in (0, 1, 2, 9)] == [0, 0, 1, 0]
    assert (net.way(0, 0), net.way(2, 1)) == (0.001, 0.002)
    assert (net.way(0, 1), net.way(2, 0)) == (pytest.approx(0.005), pytest.approx(0.008))


def test_only_sensible_networks():
    with pytest.raises(ValueError, match="follow"):
        EdgeNetwork([EdgeSite("a")], follow="jump")
    for sites in ([], [EdgeSite("a"), EdgeSite("a")]):
        with pytest.raises(ValueError, match="different names"):
            EdgeNetwork(sites)


# --------------------------------------------------------------- moving on
@pytest.fixture(scope="module")
def moves():
    apps = [Ping(interval=0.01, start=0.3, size=100), Offload(size=5_000, work=5e9, period=0.05, start=0.3)]
    return {f: travel(*apps, follow=f, context=2.5e6) for f in ("stay", "rediscover", "replace")}


def test_the_way_is_short_again_when_the_server_follows(moves):
    before = {f: median(r.apps["ping"], 0.5, 0.8) for f, r in moves.items()}
    after = {f: median(r.apps["ping"], 2.2, 3.0) for f, r in moves.items()}
    assert max(before.values()) == min(before.values())
    assert after["stay"] - before["stay"] == pytest.approx(2 * BETWEEN, abs=0.0015)
    for f in ("rediscover", "replace"):
        assert after[f] == pytest.approx(before[f], abs=0.0015)
    assert not moves["stay"].apps["ping"].changes
    tasks = {f: np.median(r.apps["offload"].delays(2.2)) for f, r in moves.items()}
    assert tasks["stay"] - tasks["replace"] == pytest.approx(2 * BETWEEN, abs=0.002)
    assert tasks["rediscover"] == pytest.approx(tasks["replace"], abs=0.002)


def test_when_the_steps_of_a_change_happen(moves):
    copy = BETWEEN + 8 * 2.5e6 / 10e9
    for f in ("rediscover", "replace"):
        r = moves[f]
        (move,), (c,) = r.moves(), r.apps["ping"].changes
        assert (c.source, c.target) == ("west", "east")
        assert c.asked > move.arrived and c.opened - c.asked == pytest.approx(0.030)
        if f == "replace":                                            # after the last packet on the old way
            assert 0 <= c.stopped - c.opened <= NEAR + BETWEEN
            assert c.interruption == pytest.approx(copy) and c.ready == pytest.approx(c.stopped + copy)
        else:
            assert c.stopped is None and c.interruption == 0 and c.ready == pytest.approx(c.opened + copy)
        assert c.ready <= c.used < c.ready + 0.05


def test_the_phone_is_told_and_asks_for_the_new_server(moves):
    r = moves["rediscover"]
    news = [s for s in r.messages() if s.name.endswith("InformationTransfer")]
    assert [s.name for s in news] == ["dlInformationTransfer", "ulInformationTransfer"]
    command, answer = (read_session_message(read_message(f"{s.direction}-DCCH", s.data)[1]["dedicatedNAS-Message"])
                       for s in news)
    old, new = ip_address("198.19.0.0"), ip_address("198.19.4.0")     # one message for both apps
    assert command["name"] == "PDU session modification command"
    assert command["servers"] == [(old, old), (old + 1, old + 1)]
    assert answer["name"] == "PDU session modification complete" and answer["session"] == command["session"]
    assert [r.apps[n].server.address for n in ("ping", "offload")] == [new, new + 1]
    c = r.apps["ping"].changes[0]
    assert news[0].sent == pytest.approx(c.opened + 0.005, abs=1e-6) and news[0].received < c.used
    # with a server that takes the place of the old one nobody tells the phone anything
    r = moves["replace"]
    assert not [s for s in r.messages() if s.name.endswith("InformationTransfer")]
    assert r.apps["ping"].server.address == old


def test_the_new_address_is_visible_only_behind_the_network():
    r = travel(Download(start=0.5, size=30e6), Ping(start=0.5), follow="replace", stack=dict(capture=True))
    log = r.driver.gateway.log
    a, b = ip_address("198.19.0.0"), ip_address("198.19.4.0")
    ways = {p: [(t, q) for t, at, q in log if at == p and q[9] == 6] for p in ("phone", "server")}
    assert {read_packet(q).src for _, q in ways["phone"]} == {a, ip_address("10.45.0.0")}
    c = r.apps["download"].changes[0]
    for t, q in ways["server"]:
        p = read_packet(q)
        site = p.dst if p.src == ip_address("10.45.0.0") else p.src
        assert site == (b if t >= c.ready else a)
        assert checksum(q[:20]) == 0
        assert checksum(q[12:20] + bytes([0, 6]) + (len(q) - 20).to_bytes(2, "big") + q[20:]) == 0


@pytest.mark.parametrize("app", [Download, Upload])
def test_a_transfer_goes_on_while_its_server_moves(app):
    r = travel(app(start=0.5, size=3e6 if app is Upload else 25e6), follow="replace", context=20e6, duration=4.0)
    a = r.apps[app.kind]
    (c,) = a.changes
    assert a.start < c.asked < c.used < a.finished
    assert a.received == a.size and a.sender.stats["retransmissions"] == 0
    assert c.interruption == pytest.approx(BETWEEN + 0.016) and r.driver.gateway.paths[a.name].lost == 0


def test_without_a_buffer_packets_are_lost_and_repaired():
    r = travel(Download(start=0.5, size=25e6), Ping(interval=0.004, start=0.5), follow="replace", context=40e6,
               buffer=False, duration=4.0)
    a, p = r.apps["download"], r.apps["ping"]
    lost = r.driver.gateway.paths["ping"].lost
    assert lost >= 5 and a.received == a.size
    with_buffer = travel(Ping(interval=0.004, start=0.5), follow="replace", context=40e6, duration=4.0).apps["ping"]
    s = np.array(p.sent)
    gone = np.isnan(p.rtt) & (s > 1.0) & (s < 2.9)
    assert gone.sum() == lost
    assert not np.isnan(np.array(with_buffer.rtt)[gone]).any()


def test_open_connections_stay_with_the_old_server():
    page = WebPage(start=0.4, pages=30, reading=0.05, main=20_000, objects=[10_000], parsing=0.01)
    r = travel(Download(start=0.5, size=20e6), Video(start=0.4, segment=0.4, ahead=2.0, enough=0.8), page,
               Game(start=0.4, rate=3e6), follow="rediscover")
    old, new = (ip_address(f"198.19.{x}.0") for x in (0, 4))
    a = r.apps["download"]
    assert a.near.remote[0] == old and a.server.address == new and a.changes[0].used is None
    assert a.received == a.size
    v, w, g = r.apps["video"], r.apps["web"], r.apps["game"]
    assert [s.host.address - 1 for s in v.sessions.values()] == [old, new] and v._session.host is v.server
    assert not v.stalls and v.segments[-1]["asked"] > v.changes[0].used
    assert [s.host.address - 2 for s in w.sessions.values()] == [old, new] and w._sessions[0].host is w.server
    assert all(x["done"] is not None for x in w.rows[:-3])
    assert g.changes[0].used is not None and g.server.address == new + 3
    assert g.quality(2.2)["up"] == pytest.approx(g.quality(0.6, 0.9)["up"], abs=0.002)


def test_no_change_while_the_way_is_short_enough():
    far = travel(Ping(start=0.3), follow="replace", latency=0.012)
    assert not far.apps["ping"].changes
    assert travel(Ping(start=0.3), follow="replace", latency=0.010).apps["ping"].changes


def test_there_and_back():
    r = travel(Ping(interval=0.01, start=0.3), follow="replace", duration=4.5, back=2.2)
    c = r.apps["ping"].changes
    assert [(x.source, x.target) for x in c] == [("west", "east"), ("east", "west")]
    assert median(r.apps["ping"], 4.0, 4.5) == pytest.approx(median(r.apps["ping"], 0.5, 0.8), abs=0.0015)
    # an app that begins after the first move is at home in the east
    r = travel(Ping(start=2.0), follow="rediscover")
    assert not r.apps["ping"].changes and ip_text(r.apps["ping"].server.address) == "198.19.4.0"


def test_an_operator_can_move_a_server_to_a_free_computer():
    busy, free = Processor(1e11, load=0.9, other=0.05), Processor(1e11)
    net = EdgeNetwork([EdgeSite("full", computer=busy), EdgeSite("free", (1,), computer=free)], between=0.002)
    app = Offload(size=2_000, work=1e8, period=0.02)
    r = bench(app, internet=net, duration=4.0,
              actions=[(2.0, lambda b: b.relocate("offload", "free"))]).run()
    a = r.apps["offload"]
    before, after = a.parts(0.3, 2.0), a.parts(2.2, 3.9)
    assert before["queue"] > 0.1 and after["queue"] < 1e-9
    assert after["server"] == pytest.approx(0.001) and after["down"] - before["down"] == pytest.approx(0.002, abs=5e-4)
    with pytest.raises(ValueError, match="stay"):
        x = bench(app, internet=EdgeNetwork([EdgeSite("a"), EdgeSite("b", (1,))], follow="stay"),
                  actions=[(0.1, lambda b: b.relocate("offload", 1))])
        x.run()


# ------------------------------------------------------- messages of the core network
def test_messages_of_the_core_network():
    key = bytes(range(32))
    servers = [ip_address("198.19.0.7"), ip_address("10.1.2.3")]
    m = change_command(servers, 5, key, 300)
    # 0x003B with a length of 8: the range of IPv4 addresses (TS 24.008 Clause 10.5.6.3)
    assert m.hex().endswith("7b0017" "80" + "003b08" + 2 * "c6130007" + "003b08" + 2 * "0a010203" + "1205")
    got = read_session_message(m, key, 299)
    assert got == dict(name="PDU session modification command", session=5, count=300,
                       servers=[(a, a) for a in servers])
    assert read_session_message(change_command())["servers"] is None  # 0x003A: all of them
    a = change_answer(5, key, 2)
    assert read_session_message(a, key, 1) == dict(name="PDU session modification complete", session=5, count=2,
                                                   servers=[])
    for data, last in ((m[:-1] + b"\6", 299), (m, 700), (bytes(a[:2]) + bytes(4) + a[6:], 1)):
        with pytest.raises(ValueError, match="integrity"):
            read_session_message(data, key, last)
    with pytest.raises(ValueError, match="not a session"):
        read_session_message(bytes([0x7E, 0, 0x4C, 0x10]) + bytes(12))


def test_the_name_server_knows_the_new_server():
    r = travel(Ping(start=0.3), follow="rediscover", stack=dict(capture=True))
    answers = [dns_read(p.payload) for p in (read_packet(q) for _, at, q in r.driver.gateway.log if at == "phone")
               if p.protocol == 17 and p.sport == 53]
    assert [(name, ip_text(a)) for _, name, a in answers] == [("ping.example", "198.19.4.0")]


# --------------------------------------------------------------- tasks
def test_where_the_time_of_a_task_goes():
    p, chip = Processor(1e12, overhead=0.002), Processor(1e10)
    ways = [Split("half", 1e8, 20_000, 5e9)]
    r = bench(Offload(splits=ways, use="half", device=chip, period=0.1, start=0.1),
              internet=EdgeNetwork([EdgeSite("here", delay=0.004, computer=p)]), duration=1.5).run()
    a = r.apps["offload"]
    parts = a.parts(0.3)
    assert parts["phone"] == pytest.approx(0.010) and parts["queue"] == 0
    assert parts["server"] == pytest.approx(0.007) and 0.004 < parts["down"] < 0.007 and 0.006 < parts["up"] < 0.016
    assert sum(parts.values()) == pytest.approx(np.mean(a.delays(0.3)))
    q = a.quality(0.3)
    assert q["in_time"] == 1 and q["use"] == {"half": 1.0} and q["median"] <= q["p95"]
    begun = sum(x["started"] == x["started"] for x in a.rows)
    assert r.driver.gateway.computer(p).busy == pytest.approx(0.007 * begun)


def test_the_phone_alone_needs_no_network():
    r = bench(Offload(use="phone", work=3e8, period=0.02, device=Processor(1e10)), duration=0.5).run()
    a = r.apps["offload"]
    # 30 ms of work every 20 ms: every task waits longer than the one before
    d = a.delays()
    assert np.allclose(d[:16], 0.03 + 0.01 * np.arange(16)) and a.counts["UL"]["sent"] == 0
    r = bench(Offload(use="phone", work=3e8, period=0.02, device=Processor(1e10), window=1), duration=0.5).run()
    a = r.apps["offload"]
    assert [x["split"] for x in a.rows[:4]] == ["phone", None, "phone", None]
    assert a.quality()["in_time"] == pytest.approx(0.5, abs=0.06) and np.nanmax(a.delays()) == pytest.approx(0.03)


def test_packets_or_a_connection():
    r = bench(Offload(size=30_000, name="tls"), Offload(user=1, size=30_000, transport="udp", name="udp"),
              n_users=2, duration=2.0).run()
    tls, udp = (r.apps[n] for n in ("tls", "udp"))
    assert tls.quality(0.3)["in_time"] == udp.quality(0.3)["in_time"] == 1
    assert len(tls.sessions) == 1 and not udp.sessions
    up = udp.counts["UL"]
    assert up["sent"] - 1 == 25 * len(udp.rows)                       # 1,200 bytes each, and the name lookup
    # a lost packet costs a task, but it does not block the next ones for ever
    x = bench(Offload(size=30_000, transport="udp", window=2, qos=1), duration=5.0, bler=0.5, retx_gain=1.0).run()
    a = x.apps["offload"]
    sent = [r for r in a.rows if r["split"]]
    lost = [r for r in sent if r["done"] != r["done"]]
    assert 0 < len(lost) < len(sent) < len(a.rows) and len(a._going) <= 2
    assert max(np.diff([r["made"] for r in sent])) <= 1.0 + 0.1


def test_the_phone_finds_the_faster_way():
    job = dict(size=60_000, work=2e9, period=0.1, use="auto", device=Processor(2e10))
    fast = bench(Offload(**job), duration=3.0).run().apps["offload"].quality(0.5)
    slow = bench(Offload(**job), duration=3.0, ul_bits=200.0).run().apps["offload"].quality(0.5)
    assert fast["use"] == {"server": 1.0} and fast["median"] < 0.04
    assert slow["use"]["phone"] > 0.9 and slow["median"] == pytest.approx(0.1)
    # a server with much to do is no help either
    full = EdgeNetwork([EdgeSite("here", computer=Processor(1e12, load=0.95, other=0.05))])
    busy = bench(Offload(**job), duration=6.0, internet=full).run().apps["offload"].quality(0.5)
    assert busy["use"]["phone"] > 0.6
    # TCP needs some tasks until it is fast: the first one alone would not show that the server is better
    job = dict(splits=network_splits("AlexNet"), use="auto", period=0.1, device=Processor(1e10), window=1)
    for bits, way in ((14_700.0, "server"), (740.0, "phone")):        # 100 and 5 Mbit/s in the uplink
        a = bench(Offload(**job), duration=2.5, dl_bits=3000.0, ul_bits=bits).run().apps["offload"]
        assert [r["split"] for r in a.rows][:2] == ["phone", "pool5"]
        assert set(a.quality(1.0)["use"]) == {way} and (a.quality(1.0)["median"] < 0.045) == (way == "server")
    with pytest.raises(ValueError, match="use"):
        bench(Offload(use="cloud")).run()


def test_the_layers_of_two_neural_networks():
    said = edge_tables()["operations"]
    for name, points in (("AlexNet", 5), ("VGG-16", 7)):
        ways = network_splits(name)
        assert len(ways) == points and ways[0].name == "server" and ways[-1].name == "phone"
        assert ways[0].server == pytest.approx(said[name], rel=0.003)
        assert len({s.device + s.server for s in ways}) == 1
        assert all(np.diff([s.device for s in ways]) > 0)
    # arXiv 1506.02626 Tables 4 and 5 count two operations (multiply, add) for each of ours
    a, v = ({s.name: s for s in network_splits(n)} for n in ("AlexNet", "VGG-16"))
    assert 2 * a["pool1"].device == pytest.approx(211e6, rel=0.005)
    assert 2 * a["pool2"].device == pytest.approx((211 + 448) * 1e6, rel=0.005)
    assert 2 * a["pool5"].device == pytest.approx((211 + 448 + 299 + 224 + 150) * 1e6, rel=0.005)
    assert 2 * v["pool1"].device == pytest.approx(3.9e9, rel=0.02)
    assert 2 * v["pool5"].server == pytest.approx((206 + 34 + 8) * 1e6, rel=0.005)
    assert v["pool1"].size == 3e6 and a["pool5"].size == 20_000
    with pytest.raises(ValueError, match="AlexNet and VGG-16"):
        network_splits("LeNet")


@pytest.mark.parametrize("way, mbps", [("server", 36), ("pool1", 65), ("pool2", 41)])
def test_thirty_pictures_per_second_need_the_rate_of_the_study(way, mbps):
    """TR 22.874 Table 5.1.1-1: the uplink rate for 30 pictures per second."""
    assert dict((w.split()[1] if "after" in w else "server", r) for w, _, r in edge_tables()["splits"]["AlexNet"]
                if r)[way] == mbps
    splits, got = network_splits("AlexNet"), {}
    for rate in (0.9 * mbps, 1.25 * mbps):
        app = Offload(splits=splits, use=way, period=1 / 30, deadline=0.2, device=Processor(1e12), start=0.05)
        per_slot = 1e6 * rate * 2.5e-3 / 17                           # one uplink slot in five of 0.5 ms
        r = bench(app, duration=2.5, dl_bits=3000.0, ul_bits=per_slot).run()
        got[rate] = r.apps["offload"].quality(1.0)["in_time"]
    assert got[0.9 * mbps] < 0.2 and got[1.25 * mbps] == 1


def test_an_own_app_can_let_its_server_compute():
    class Count(App):
        kind = "count"
        computer = Processor(1e9)

        def begin(self):
            self.done = []
            self.server.udp[7000] = lambda a, p, data: self.compute(4e6, lambda: self.server.send_udp(7000, a, p, data))
            self.phone.udp[7001] = lambda *_: self.done.append(self.now)
            self.phone.send_udp(7001, self.server.address, 7000, bytes(100))

    a = bench(Count(), Ping(interval=0.0101), internet=Internet(0.0), duration=0.5).run().apps
    assert 0.004 < a["count"].done[0] < 0.004 + 0.03
