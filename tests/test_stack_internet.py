"""The way to the servers, queue management, message formats, and the quality
models of the ITU-T."""
import math
import random

import numpy as np
import pytest

from propagon.stack import (CODECS, BearerQueue, EventClock, Host, Internet, JitterBuffer, QueueConfig, TcpConfig, Wire,
                            burst_ratio, call_quality, gaming_quality, ip_address, read_packet, udp_packet, web_quality)
from propagon.stack.ip import CE, ECT0, ECT1
from propagon.stack.payloads import (dns_answer, dns_query, dns_read, rtp_packet, tls_client_hello, tls_records,
                                     tls_server_hello, tls_size)

A, B = ip_address("198.18.0.1"), ip_address("10.45.0.7")


# ----------------------------------------------------------------------- paths
def test_clock():
    c, seen = EventClock(), []
    c.at(2.0, lambda: seen.append(("b", c.now)))
    c.at(1.0, lambda: (seen.append(("a", c.now)), c.at(0.5, lambda: seen.append(("late", c.now)))))
    c.at(2.0, lambda: seen.append(("c", c.now)))
    c.run(3.0)
    assert seen == [("a", 1.0), ("late", 1.0), ("b", 2.0), ("c", 2.0)] and c.now == 3.0


def test_wire():
    clock, got = EventClock(), []

    def wire(**kw):
        got.clear()
        return Wire(clock, lambda p: got.append((clock.now, p)), **kw)
    w = wire(delay=0.01, rate=8e6, queue=3000)                        # 1000 bytes take 1 ms
    packets = [bytes([i]) * 1000 for i in range(5)]
    for p in packets:
        w.send(p)
    assert w.waiting == pytest.approx(0.003)
    clock.run(1.0)
    assert [t for t, _ in got] == pytest.approx([0.011, 0.012, 0.013]) and w.stats["dropped"] == 2
    w = wire(delay=0.01, jitter=0.005, seed=3)
    for i in range(4000):
        clock.at(1 + i * 1e-3, lambda i=i: w.send(i.to_bytes(4, "big")))
    clock.run(10.0)
    n = [int.from_bytes(p, "big") for _, p in got]
    late = np.array([t for t, _ in got]) - 1 - 1e-3 * np.arange(4000) - 0.01
    assert n == list(range(4000)) and late.min() >= 0 and 0.005 < late.mean() < 0.02          # nobody overtakes
    w = wire(loss=0.1, seed=4)
    for _ in range(5000):
        w.send(b"x")
    clock.run(11.0)
    assert len(got) == 5000 - w.stats["lost"] and w.stats["lost"] == pytest.approx(500, abs=65)
    w = wire(rate=8e6, mark=0.0015)
    for ecn in (1, 1, 1, 1, 0):
        w.send(udp_packet(A, 1, B, 2, bytes(972), ecn=ecn))
    clock.run(12.0)
    assert [read_packet(p, check=True).ecn for _, p in got] == [1, 1, CE, CE, 0]
    assert all(read_packet(p, check=True).valid for _, p in got) and w.stats["marked"] == 2


def test_distance_and_delay():
    """Length of a route by ITU-T G.826 Clause 7.2.1: 1.5 times the distance
    below 1000 km, 1500 km up to 1200 km, 1.25 times above; 5 us per km."""
    want = {0: 0, 500: 750, 999: 1498.5, 1000: 1500, 1100: 1500, 1200: 1500, 6000: 7500}
    assert {d: Internet(d).cable_km for d in want} == pytest.approx(want)
    assert Internet(6000, core_delay=0.01).delay == pytest.approx(0.0475)
    assert Internet(0, core_delay=0.0).delay == 0


def fetch(paths, size, request=100, thinking=0.0, server=None, client=None):
    """The transaction of ITU-T G.1030 Figure I.3: name lookup, connection,
    request, page. ``paths``: arguments of the wires (up, down) for the name
    server and for the web server."""
    clock, t = EventClock(), {}
    me, web, names = Host(clock, B, config=client), Host(clock, A, config=server), Host(clock, A + 1)
    (u0, d0), (u1, d1) = paths
    ways = {A + 1: Wire(clock, names.receive, **u0), A: Wire(clock, web.receive, **u1)}
    me.output = lambda p: ways[read_packet(p).dst].send(p)
    names.output, web.output = Wire(clock, me.receive, **d0).send, Wire(clock, me.receive, **d1).send
    names.udp[53] = lambda a, p, q: names.send_udp(53, a, p, dns_answer(q, A))
    got = []

    def answer(_):
        clock.at(clock.now + thinking, lambda: s[0].write(size))
    s = []
    web.listen(80, lambda e: (s.append(e), setattr(e, "on_data", answer)))

    def data(x):
        got.append(len(x))
        t["end"] = clock.now

    def found(a, p, message):
        assert dns_read(message)[2] == A
        t["dns"] = clock.now
        e = me.connect(A, 80, on_data=data, on_open=lambda: (t.update(open=clock.now), e.write(request)))
    port = me.port()
    me.udp[port] = found
    me.send_udp(port, A + 1, 53, dns_query(port, "www.example"))
    clock.run(20.0)
    assert sum(got) == size
    return t


def test_web_transaction_of_g_1030():
    """The example of ITU-T G.1030 Clause I.6: 26 ms for the name, 73 ms to
    open the connection, 1 Mbit through a link of 3 Mbit/s: 0.553 s. The
    Recommendation takes 75 % of the link for the rate of TCP; here every
    segment is simulated."""
    names, web = dict(delay=0.013), dict(delay=0.0365)
    t = fetch([(names, names), (web, dict(web, rate=3e6))], 125_000, thinking=0.010)
    assert t["dns"] == pytest.approx(0.026) and t["open"] == pytest.approx(0.099, abs=2e-4)
    assert t["end"] == pytest.approx(0.553, rel=0.05)


def test_rate_equation_of_rfc_5348():
    """Throughput of TCP with random losses, RFC 5348 Section 3.1 with
    b = 1 and t_RTO = 4 R (the equation of Padhye et al.). With many losses
    it is a little higher here, because selective acknowledgements avoid
    timeouts."""
    rtt = 0.04
    for p, seconds, low, high in ((0.003, 50.0, 0.9, 1.1), (0.01, 50.0, 0.9, 1.1), (0.03, 50.0, 1.0, 1.25)):
        got = []
        for seed in (1, 2):
            clock, s = EventClock(), []
            cfg = TcpConfig("reno")
            a, b = Host(clock, A, config=cfg), Host(clock, B, config=cfg)
            a.output = Wire(clock, b.receive, delay=rtt / 2, loss=p, seed=seed).send
            b.output = Wire(clock, a.receive, delay=rtt / 2).send
            a.listen(80, lambda e: (s.append(e), e.write(1 << 40)))
            b.connect(A, 80)
            clock.run(seconds)
            got.append(s[0].acknowledged / 1448 / seconds)
        want = 1 / (rtt * math.sqrt(2 * p / 3) + 4 * rtt * 3 * math.sqrt(3 * p / 8) * p * (1 + 32 * p * p))
        assert low < np.mean(got) / want < high, p


# ---------------------------------------------------------------------- queues
def drain(cfg, arrivals, service, ecn=0, header=1):
    """Packets that arrive at ``arrivals`` leave a queue every ``service``
    seconds; returns the times at which one was dropped or marked."""
    q, waiting, acted, out = BearerQueue(cfg, header), [], [], []
    k, now, size = 0, 0.0, 1000
    packet = b"\0" * header + udp_packet(A, 1, B, 2, bytes(size - 28), ecn=ecn)
    while k < len(arrivals) or waiting:
        now += service
        while k < len(arrivals) and arrivals[k] <= now:
            if q.admit(size, size * len(waiting)):
                waiting.append(arrivals[k])
            k += 1
        while waiting:
            t = waiting.pop(0)
            x = q.judge(packet, t, now, size * len(waiting))
            if x is None or x != packet:
                acted.append(now)
            if x is not None:
                assert x[:header] == packet[:header] and read_packet(x[header:], check=True).valid
                out.append(now - t)
                break
    return np.array(acted), out, q


def test_queue_limit():
    acted, out, q = drain(QueueConfig(limit=5000), np.zeros(20), 0.001)
    assert len(out) == 5 and q.stats["full"] == 15 and not len(acted)
    acted, out, q = drain(QueueConfig(), np.zeros(200), 0.001)
    assert len(out) == 200 and max(out) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="aqm"):
        QueueConfig(aqm="red")


@pytest.mark.parametrize("ecn", [0, ECT0])
def test_codel(ecn):
    """RFC 8289 Section 3.3: nothing happens in the first interval, then the
    drops follow each other after 100 ms / sqrt(n)."""
    burst = np.zeros(4000)                                            # a standing queue
    acted, out, q = drain(QueueConfig(aqm="codel"), burst, 0.001, ecn)
    assert acted[0] == pytest.approx(0.006 + 0.1, abs=0.003)
    n = np.arange(1, 13)
    assert np.diff(acted)[:12] == pytest.approx(0.1 / np.sqrt(n), abs=0.0021)
    assert (q.stats["marked"] > 0) == bool(ecn) and (q.stats["dropped"] > 0) == (not ecn)
    # short bursts pass
    acted, out, q = drain(QueueConfig(aqm="codel"), np.repeat(np.arange(0, 2, 0.1), 50), 0.001, ecn)
    assert not len(acted) and max(out) > 0.045


def test_l4s_marks():
    cfg = QueueConfig(aqm="l4s", ramp=(0.005, 0.015))
    q = BearerQueue(cfg, 0)
    p = udp_packet(A, 1, B, 2, b"x", ecn=ECT1)
    for wait, share in ((0.004, 0.0), (0.005, 0.0), (0.010, 0.5), (0.0125, 0.75), (0.015, 1.0), (0.1, 1.0)):
        n = sum(read_packet(q.judge(p, 0.0, wait, 10 ** 6)).ecn == CE for _ in range(2000))
        assert n / 2000 == pytest.approx(share, abs=0.04)
    # everybody else gets CoDel
    acted, _, q = drain(cfg, np.zeros(1000), 0.001, ecn=0)
    assert q.stats["dropped"] == len(acted) > 5 and q.stats["marked"] == 0


# -------------------------------------------------------------------- messages
def test_dns_messages():
    q = dns_query(0x1234, "web.example")
    assert q == bytes.fromhex("1234 0100 0001 0000 0000 0000") + b"\3web\7example\0" + b"\0\1\0\1"
    a = dns_answer(q, A)
    assert dns_read(q) == (0x1234, "web.example", None) and dns_read(a) == (0x1234, "web.example", A)
    assert a[2:4] == b"\x81\x80" and len(a) == len(q) + 16


def test_tls_messages():
    hello = tls_client_hello("web.example")
    assert len(hello) == 517 and hello[:3] == b"\x16\x03\x01" and b"web.example" in hello and b"\x02h2" in hello
    assert int.from_bytes(hello[3:5], "big") == 512 and int.from_bytes(hello[6:9], "big") == 508
    answer = tls_server_hello()
    assert len(answer) == 127 and answer[5] == 2
    for n in (1, 16384, 16385, 100_000):
        parts = list(tls_records(n))
        heads, sizes = parts[::2], parts[1::2]
        assert all(h[:3] == b"\x17\x03\x03" and int.from_bytes(h[3:], "big") == k for h, k in zip(heads, sizes))
        assert sum(sizes) + 5 * len(sizes) == tls_size(n) and max(sizes) <= 16384 + 256
    assert tls_size(16385) == 16385 + 44


def test_rtp_packets():
    p = rtp_packet(33, 65537, 2 ** 32 + 160, 7, kind=97, marker=True)
    assert p[:12] == bytes.fromhex("80 e1 0001 000000a0 00000007") and len(p) == 45


# --------------------------------------------------------------------- quality
def test_e_model():
    """G.107: 93.2 without impairments, and Table B.1 for the scores."""
    from propagon.stack.quality import Codec, _mos
    ideal = Codec("G.711", 64e3, "NB", 0, 4.3)
    assert call_quality(0.0, codec=ideal)["r"] == 93.2
    assert [_mos(r) for r in (90, 80, 70, 60, 50)] == pytest.approx([4.34, 4.03, 3.60, 3.10, 2.58], abs=0.007)
    # 100 ms do no harm, and more delay always does
    assert call_quality(0.1, codec=ideal)["r"] == 93.2
    r = [call_quality(t, codec=ideal)["r"] for t in (0.1, 0.15, 0.2, 0.3, 0.4, 0.6)]
    assert np.all(np.diff(r) < 0) and r[1] > 90 > 70 > r[4]
    # G.107 Eq. 7-27 and 7-28 written out
    x = math.log2(300 / 100)
    late = 25 * ((1 + x ** 6) ** (1 / 6) - 3 * (1 + (x / 3) ** 6) ** (1 / 6) + 2)
    assert call_quality(0.3, codec=ideal)["impairment"]["delay"] == pytest.approx(late)
    users = [call_quality(0.25, codec=ideal, users=u)["r"] for u in ("default", "medium", "low")]
    assert users[0] < users[1] < users[2]


def test_codecs_and_losses():
    c = CODECS["AMR 12.2"]
    assert (c.ie, c.bpl, c.delay) == (5, 10.0, 0.04)
    assert call_quality(0.05, 0.02, c)["impairment"]["codec"] == pytest.approx(5 + 90 * 2 / 12)     # G.107 Eq. 7-29
    evs = CODECS["EVS 13.2"]
    alone, bursts = (call_quality(0.05, 0.03, evs, burst=b)["impairment"]["codec"] for b in (1.0, 2.0))
    assert alone == pytest.approx(17.1 + (132 - 17.1) * 3 / 14.7)
    assert bursts == pytest.approx(17.1 + (132 - 17.1) * (3 + 1 / 3.28) / 14.7)                     # G.107.2 Eq. 7-10
    # more bandwidth sounds better on a common scale, and every codec is good on its own
    r = [call_quality(0.05, codec=c, scale="FB")["mos"] for c in ("AMR 12.2", "AMR-WB 23.05", "EVS 24.4")]
    assert r[0] < r[1] < r[2] and call_quality(0.05, codec="AMR 12.2")["mos"] > 4
    assert all(c.payload == math.ceil(c.rate * c.frame / 8) for c in CODECS.values() if c.name.startswith("EVS"))
    with pytest.raises(ValueError, match="narrow"):
        call_quality(0.1, codec="EVS 13.2", scale="NB")
    assert call_quality(0.1, loss=1.0, codec="EVS 13.2")["mos"] < 1.3


def test_burst_ratio():
    rng = np.random.default_rng(1)
    assert burst_ratio(rng.random(100_000) < 0.1) == pytest.approx(1.0, abs=0.03)
    assert burst_ratio(np.repeat(rng.random(30_000) < 0.1, 3)) == pytest.approx(3.0, abs=0.1)
    assert burst_ratio(np.zeros(5)) == burst_ratio(np.ones(5)) == 1.0


def test_web_quality():
    """G.1030 Eq. II-9: from 5 at the shortest time that people notice,
    0.005 Max + 0.24, to 1 at the longest that they expect."""
    for longest in (6, 15, 60):
        assert web_quality(0.005 * longest + 0.24, longest) == pytest.approx(5)
        assert web_quality(longest, longest) == pytest.approx(1)
        assert web_quality(math.sqrt((0.005 * longest + 0.24) * longest), longest) == pytest.approx(3)
    assert web_quality(0.0) == 5 and web_quality(1e9) == 1


def test_gaming_quality():
    best = gaming_quality(50e6, 0.0)
    assert best["mos"] > 4.1 and best["impairment"]["smoothness"] == pytest.approx(0, abs=4)
    mos = [gaming_quality(20e6, t)["mos"] for t in (0.0, 0.05, 0.1, 0.2, 0.4)]
    assert np.all(np.diff(mos) < 0) and mos[0] > 4 and mos[-1] < 2
    mos = [gaming_quality(r, 0.02)["mos"] for r in (2e6, 5e6, 10e6, 20e6, 40e6)]
    assert np.all(np.diff(mos) > 0)
    # Eq. 12: loss costs frames, the more the longer the delay, none below 16 ms
    assert gaming_quality(10e6, 0.01, loss=0.01) == gaming_quality(10e6, 0.01)
    x = 60 * math.exp(-(0.08526 + 0.00073 * 60 + 1.425e-4 * 10 * 60) * (0.09656 * 100 - 1.5) * 1.0)
    assert gaming_quality(10e6, 0.1, loss=0.01) == gaming_quality(10e6, 0.1, shown=x)
    # a slow game takes a delay better
    assert gaming_quality(20e6, 0.15, speed="low")["mos"] > gaming_quality(20e6, 0.15)["mos"] + 0.5


# --------------------------------------------------------------- jitter buffer
def test_jitter_buffer():
    t = 0.02 * np.arange(3000)
    buf = JitterBuffer()
    still = buf.play(t, t + 0.05) - t
    assert still[0] == pytest.approx(0.109) and still[-1] == pytest.approx(0.054)               # 4 ms of margin
    rng = np.random.default_rng(2)
    got = t + 0.05 + rng.uniform(0, 0.02, len(t))
    wait = buf.play(t, got) - t
    late = got > t + wait
    assert late[500:].mean() < 0.01 and wait[500:].mean() < 0.076
    # a delay that rises for good: it follows within a second and loses little
    got = t + np.where(t < 30, 0.05, 0.12)
    wait = buf.play(t, got) - t
    late = got > t + wait
    assert late.sum() < 10 and not late[(t > 31)].any() and wait[-1] == pytest.approx(0.124)
    # losses are no delays
    got = np.where(rng.random(len(t)) < 0.1, np.nan, t + 0.05)
    wait = buf.play(t, got) - t
    assert np.nanmax(wait[200:]) < 0.056
    assert np.isnan(buf.play(t[:5], np.full(5, np.nan))).all()
    first = buf.play(t[:5], [np.nan, 0.09, 0.08, 0.11, 0.13])
    assert np.isnan(first[0]) and first[2] == pytest.approx(0.04 + 0.04 + 0.059)                # the third came first


def test_random_losses_of_calls_score_as_planned():
    """Independent losses give a burst ratio near 1, and the score of the
    E-model for the loss."""
    rng = random.Random(1)
    lost = [rng.random() < 0.02 for _ in range(20000)]
    a, b = (call_quality(0.1, 0.02, "EVS 13.2", x)["mos"] for x in (burst_ratio(lost), 1.0))
    assert a == pytest.approx(b, abs=0.02)
