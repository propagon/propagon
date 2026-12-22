"""TCP and the IP packets: sequences and tables of the RFCs, transfers over
paths that lose, delay and reorder packets, and the congestion controls."""
import itertools
import math
import random
import struct

import numpy as np
import pytest

from propagon.stack import (AckSample, Cubic, EventClock, Host, Reno, Scalable, TcpConfig, TcpEndpoint, Wire,
                            icmp_echo, ip_address, ip_text, ipv4_packet, make_congestion, mark_congestion, read_packet,
                            tcp_packet, udp_packet)
from propagon.stack.ip import ACK, CE, CWR, ECE, ECT0, ECT1, FIN, PSH, RST, SYN, checksum

A, B = ip_address("198.18.0.1"), ip_address("10.45.0.7")


# --------------------------------------------------------------------- packets
def plain_sum(data: bytes) -> int:
    """The checksum word by word, as RFC 791 describes it."""
    s = sum(struct.unpack(f">{len(data) // 2}H", data[:len(data) // 2 * 2])) + (data[-1] << 8 if len(data) % 2 else 0)
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return ~s & 0xFFFF


def test_checksum_and_addresses():
    rng = random.Random(1)
    for n in (2, 3, 20, 33, 1318):
        x = rng.randbytes(n)
        assert checksum(x) == plain_sum(x)
    assert ip_text(ip_address("198.18.0.53")) == "198.18.0.53" and ip_address(5) == 5
    end = TcpEndpoint(EventClock(), None, ("198.18.0.1", 443), (B, 5))
    assert (end.local, end.remote) == ((A, 443), (B, 5))
    for bad in ("1.2.3", "1.2.3.256"):
        with pytest.raises(ValueError):
            ip_address(bad)


def test_packets_come_back_as_they_were():
    t = tcp_packet(A, 443, B, 50000, 2 ** 32 + 5, 77, SYN | ACK, 1000, b"", mss=1460, scale=7, sack_ok=True,
                   stamps=(9, 8), ident=3, ecn=ECT0)
    p = read_packet(t, check=True)
    assert (p.src, p.sport, p.dst, p.dport, p.seq, p.ack) == (A, 443, B, 50000, 5, 77)
    assert (p.flags, p.window) == (SYN | ACK, 1000)
    assert (p.mss, p.scale, p.sack_ok, p.stamps, p.ecn, p.valid) == (1460, 7, True, (9, 8), ECT0, True)
    q = read_packet(tcp_packet(A, 1, B, 2, 3, 4, ACK, 5, b"hello", stamps=(1, 2), sack=[(10, 20), (30, 40), (50, 60)]))
    assert q.sack == ((10, 20), (30, 40), (50, 60)) and q.payload == b"hello" and q.stamps == (1, 2)
    u = read_packet(udp_packet(A, 53, B, 9, b"odd"), check=True)
    assert (u.sport, u.dport, u.payload, u.valid) == (53, 9, b"odd", True)
    e = read_packet(icmp_echo(A, B, 7, 9, b"x" * 56, reply=True), check=True)
    assert (e.sport, e.dport, e.seq, len(e.payload), e.valid) == (0, 7, 9, 56, True)
    m = mark_congestion(udp_packet(A, 53, B, 9, b"odd", ecn=ECT1))
    assert read_packet(m, check=True).ecn == CE and read_packet(m, check=True).valid


def test_damaged_packets():
    good = tcp_packet(A, 1, B, 2, 3, 4, ACK, 5, b"hello", stamps=(1, 2))
    for i in (1, 13, 22, 25, len(good) - 1):
        bad = bytearray(good)
        bad[i] ^= 4
        assert not read_packet(bytes(bad), check=True).valid
    with pytest.raises(ValueError, match="40 bytes"):
        tcp_packet(A, 1, B, 2, 3, 4, ACK, 5, stamps=(1, 2), sack=[(1, 2)] * 4)
    fragment = bytearray(good)
    fragment[6] = 0x20
    short = ipv4_packet(A, B, 6, b"\0" * 12 + b"\xf0" + b"\0" * 7)                   # says that its header has 60 bytes
    option = ipv4_packet(A, B, 6, b"\0" * 12 + b"\x60" + b"\0" * 7 + b"\2\x20\0\0")
    for x in (b"", good[:30], b"\x60" + good[1:], bytes(fragment), short, option, ipv4_packet(A, B, 47, bytes(30))):
        with pytest.raises(ValueError):
            read_packet(x)


# ------------------------------------------------------------------ connections
class Tap:
    """Two hosts and two wires; ``keep(way, packet)`` may drop a packet."""

    def __init__(self, delay=0.02, keep=None, up=None, down=None, server=None, client=None):
        self.clock, self.log = EventClock(), []
        self.server, self.client = Host(self.clock, A, config=server), Host(self.clock, B, config=client)
        keep = keep or (lambda way, p: True)

        def tap(way, wire):
            def send(packet):
                p = read_packet(packet, check=True)
                assert p.valid
                self.log.append((self.clock.now, way, p))
                if keep(way, p):
                    wire.send(packet)
            return send
        self.up = Wire(self.clock, self.server.receive, **{"delay": delay, **(up or {})})
        self.down = Wire(self.clock, self.client.receive, **{"delay": delay, **(down or {})})
        self.client.output, self.server.output = tap("up", self.up), tap("down", self.down)

    def data(self, way="down"):
        return [(t, p) for t, w, p in self.log if w == way and p.payload]

    def fetch(self, data, until=60.0, close=True):
        """The client asks, the server sends ``data`` and closes."""
        got, ends = bytearray(), []

        def accept(e):
            ends.append(e)
            e.on_data = lambda _: (e.write(data), e.close() if close else None)
        self.server.listen(80, accept)
        c = self.client.connect(A, 80, on_data=got.extend, on_close=lambda: c.close())
        c.write(b"GET")
        self.clock.run(until)
        return got, ends[0] if ends else None, c


@pytest.mark.parametrize("cc", ["cubic", "reno", "bbr", "l4s"])
def test_every_byte_arrives_over_a_bad_path(cc):
    rng, data = random.Random(3), random.Random(4).randbytes(700_000)
    net = Tap(server=TcpConfig(cc), client=TcpConfig(cc), down=dict(rate=20e6, queue=60_000, mark=0.005))
    receive, lost, late = net.down.deliver, [], []

    def shuffle(packet):                                              # 2 % lost, 2 % overtaken, 1 % twice
        x = rng.random()
        if x < 0.02:
            lost.append(packet)
        elif x < 0.04:
            late.append(packet)
            net.clock.at(net.clock.now + 0.005, lambda: receive(packet))
        else:
            receive(packet)
            if x > 0.99:
                receive(packet)
    net.down.deliver = shuffle
    got, s, c = net.fetch(data)
    assert bytes(got) == data
    assert s.state == "TIME-WAIT" and c.state == "CLOSED" and s.acknowledged == len(data)
    lost = len(lost) + net.down.stats["dropped"]
    assert lost >= 5 and lost - 1 <= s.stats["retransmissions"] <= lost + len(late) + 2
    assert s.stats["timeouts"] <= 2 and s.in_flight == s.n_lost == s.n_sacked == 0


def test_sequence_numbers_wrap():
    net = Tap()
    net.server._number = 2 ** 32 - 64021 - 20000                      # the initial number is just below 2^32
    data = random.Random(1).randbytes(100_000)
    got, s, _ = net.fetch(data)
    assert bytes(got) == data and s.iss == 2 ** 32 - 20000
    assert {p.seq < 2 ** 31 for _, p in net.data()} == {True, False}


def test_open_and_close():
    net = Tap(delay=0.01, client=TcpConfig(mss=1318))
    got, s, c = net.fetch(b"x" * 100, until=0.5)
    first = [(w, p.flags, len(p.payload)) for _, w, p in net.log]
    assert first[:5] == [("up", SYN, 0), ("down", SYN | ACK, 0), ("up", ACK, 0), ("up", ACK | PSH, 3), ("down", ACK, 0)]
    assert [f for w, f, n in first if f & FIN] == [ACK | FIN, ACK | FIN]
    syn, answer = net.log[0][2], net.log[1][2]
    assert (syn.mss, answer.mss, syn.sack_ok, syn.scale) == (1318, 1460, True, 7)      # 6 MiB of buffer
    assert syn.window == 65535 and s.mss == c.mss == 1318 - 12                          # less the time stamps
    # one way is 10 ms: connected after 20, request at 30, all data at 40, closed at 60 ms
    times = {w: [t for t, x, p in net.log if x == w and p.payload] for w in ("up", "down")}
    assert times["up"] == [pytest.approx(0.02)] and times["down"] == [pytest.approx(0.03)]
    assert (s.state, c.state) == ("TIME-WAIT", "CLOSED")


def test_closing_in_other_orders():
    for lost, want in ((0, "CLOSED"), (1, "CLOSED")):                 # also when the first FIN gets lost
        fins = itertools.count()
        net = Tap(keep=lambda way, p: not (p.flags & FIN and next(fins) < lost))
        s = []
        net.server.listen(80, s.append)
        c = net.client.connect(A, 80)
        net.clock.run(0.1)
        c.write(b"last words")
        c.close()
        net.clock.run(0.2 + 2 * lost)
        assert c.state == "FIN-WAIT-2" and s[0].state == "CLOSE-WAIT"
        s[0].write(b"answer after the other side has closed")
        s[0].close()
        net.clock.run(5.0)
        assert s[0].state == want and c.state == "TIME-WAIT"
        assert c.stats["bytes_received"] == 38 and s[0].stats["bytes_received"] == 10
    net = Tap()                                                       # both at once
    s = []
    net.server.listen(80, s.append)
    c = net.client.connect(A, 80)
    net.clock.run(0.1)
    c.close(), s[0].close()
    assert c.state == s[0].state == "FIN-WAIT-1"
    net.clock.run(1.0)
    assert c.state == s[0].state == "TIME-WAIT"
    with pytest.raises(ValueError, match="closed for writing"):
        c.write(b"more")


def test_nobody_listens():
    net, closed = Tap(delay=0.01), []
    c = net.client.connect(A, 81, on_close=lambda: closed.append(net.clock.now))
    net.clock.run(5.0)
    assert c.state == "CLOSED" and closed == [pytest.approx(0.02)]
    assert [p.flags for _, w, p in net.log if w == "down"] == [RST | ACK]


def test_lost_connection_requests_are_repeated():
    """RFC 6298: the first timeout is 1 s and doubles; RFC 5681: a window of
    one segment after a lost SYN."""
    n = itertools.count()
    net = Tap(delay=0.01, keep=lambda way, p: not p.flags & SYN or next(n) >= 3)
    s = []
    net.server.listen(80, s.append)
    c = net.client.connect(A, 80)
    net.clock.run(10.0)
    syn = [t for t, w, p in net.log if w == "up" and p.flags & SYN]
    assert syn == pytest.approx([0, 1, 3, 7]) and c.state == "ESTABLISHED"
    assert c.cc.cwnd == 1 and s[0].cc.cwnd == 10


def test_retransmission_timer():
    """RFC 6298: RTTVAR = R / 2 after the first measurement; with the
    smallest variance of Linux the timer is at least 200 ms above SRTT, and
    it doubles when it expires."""
    for rtt, rto in ((0.02, 0.22), (0.3, 0.9)):
        alive = [True]
        net = Tap(delay=rtt / 2, keep=lambda way, p: alive[0] or way == "up")
        s = []
        net.server.listen(80, s.append)
        net.client.connect(A, 80)
        net.clock.run(5 * rtt)
        e = s[0]
        assert e.srtt == pytest.approx(rtt) and e.rto == pytest.approx(rto)
        alive[0] = False
        t0 = net.clock.now
        e.write(b"x")
        net.clock.run(t0 + 20 * rto)
        t = np.array([t - t0 for t, _ in net.data()])
        assert t[1] == pytest.approx(min(2 * rtt + 0.2, rto))         # tail loss probe
        gaps = np.diff(t[1:])
        assert gaps[:3] == pytest.approx([rto, 2 * rto, 4 * rto])
        assert e.stats["timeouts"] >= 3 and e.cc.cwnd == 1


# ----------------------------------------------------------------------- SACK
def receiver(first=5000):
    """An endpoint that waits for byte ``first`` + 1, and what it sends."""
    clock, out = EventClock(), []
    e = TcpEndpoint(clock, lambda p: out.append(read_packet(p)), (B, 9), (A, 80))
    e.listen()
    e.receive(read_packet(tcp_packet(A, 80, B, 9, first - 1, 0, SYN, 1000, mss=500, sack_ok=True)))
    e.receive(read_packet(tcp_packet(A, 80, B, 9, first, 1, ACK, 1000)))
    out.clear()

    def give(seq, n=500):
        e.receive(read_packet(tcp_packet(A, 80, B, 9, seq, 1, ACK, 1000, bytes(n))))
        p = out.pop()
        assert not out
        return p.ack, *p.sack
    return e, give


def test_selective_acknowledgements_of_rfc_2018():
    """The examples of RFC 2018 Section 7."""
    e, give = receiver()                                              # case 2: the first of eight is lost
    assert [give(5000 + 500 * i) for i in range(1, 8)] == [(5000, (5500, 6000 + 500 * i)) for i in range(7)]
    e, give = receiver()                                              # case 3: every other one is lost
    assert give(5000) == (5500,)
    assert give(6000) == (5500, (6000, 6500))
    assert give(7000) == (5500, (7000, 7500), (6000, 6500))
    assert give(8000) == (5500, (8000, 8500), (7000, 7500), (6000, 6500))
    assert give(6500) == (5500, (6000, 7500), (8000, 8500))
    assert give(5500) == (7500, (8000, 8500))
    assert e.stats["bytes_received"] == 2500


def test_duplicate_reports():
    """The first block of a report names a segment that came twice."""
    e, give = receiver()
    give(5000)
    assert give(5000) == (5500, (5000, 5500))
    give(6000)
    assert give(5000) == (5500, (5000, 5500), (6000, 6500))
    assert give(6000) == (5500, (6000, 6500), (6000, 6500))
    assert give(5500, 700) == (6500,)                                 # cut differently, overlaps with what is there
    assert e.stats["duplicates"] == 2 and e.stats["bytes_received"] == 1500


class Sender:
    """A sender whose acknowledgements the test writes itself, one
    millisecond apart: ``segments`` of 100 bytes are on the way."""

    def __init__(self, segments, cc="reno", cwnd=None, **cfg):
        self.clock, self.out = EventClock(), []
        self.e = e = TcpEndpoint(self.clock, lambda p: self.out.append(read_packet(p)), (A, 80), (B, 9),
                                 TcpConfig(cc, **cfg))
        e.connect()
        self.clock.run(0.05)
        self.window = 60000
        e.receive(read_packet(tcp_packet(B, 9, A, 80, 0, 1, SYN | ACK, self.window, mss=100, scale=0, sack_ok=True,
                                         ecn=0)))
        e.cc.cwnd = float(segments)
        e.write(1 << 20)
        e.cc.cwnd = float(cwnd or segments)
        self.sent = self.first = segments
        self.clock.run(0.1)
        self.out.clear()

    def ack(self, upto, *sack, **kw):
        """Everything before segment ``upto`` has arrived, and the segments
        (first, after the last) in ``sack``; returns the numbers of the
        segments that are sent now."""
        self.clock.run(self.clock.now + 0.001)
        self.e.receive(read_packet(tcp_packet(B, 9, A, 80, 1, 1 + 100 * upto, ACK, self.window,
                                              sack=[(1 + 100 * a, 1 + 100 * b) for a, b in sack], **kw)))
        out = [(p.seq - 1) // 100 for p in self.out if p.payload]
        self.out.clear()
        return out


def test_proportional_rate_reduction_of_rfc_6937():
    """The examples of RFC 6937 Section 3.1: 20 segments on the way, one or
    15 of them lost. N: a new segment, R: a repeated one. The rows of the
    RFC are not exact for the last acknowledgements of the first example
    (there "pipe" does not follow from "sent"), so 16 of 19 are compared."""
    s, row = Sender(20), ""
    for k in range(1, 20):
        sent = s.ack(0, (1, k + 1))
        assert len(sent) <= 1
        row += "-" if not sent else "R" if sent[0] < 20 else "N"
    assert row[:16] == "NNR-N-N-N-N-N-N-"
    assert s.e.phase == "recovery" and s.e.cc.ssthresh == s.e.in_flight == 10
    s, rows = Sender(20), []
    for k in range(15, 20):
        sent = s.ack(0, (15, k + 1))
        rows.append("".join("R" if x < 20 else "N" for x in sent))
    assert rows == ["N", "N", "R", "R", "R"]                          # the conservative bound, as losses go on


# ------------------------------------------------------------------ loss, delay
def losing(numbers, **kw):
    """A path that drops the data segments with these numbers."""
    k = itertools.count()
    return Tap(keep=lambda way, p: not (way == "down" and p.payload and next(k) in numbers), **kw)


def test_one_loss_costs_one_retransmission():
    net = losing({40}, delay=0.02, down=dict(rate=20e6), server=TcpConfig("reno", trace=True))
    got, s, _ = net.fetch(bytes(300_000), until=5.0)
    assert len(got) == 300_000 and s.stats["retransmissions"] == s.stats["recoveries"] == 1
    assert s.stats["timeouts"] == s.stats["probes"] == s.stats["undone"] == 0
    seq = [p.seq for _, p in net.data()]
    i = seq.index(seq[40], 41)                                        # one round trip later
    assert net.data()[i][0] - net.data()[40][0] < 0.05
    phases = [x[5] for x in s.trace]
    assert phases[0] == "open" and "recovery" in phases and phases[-1] == "open"
    before = max(x[1] for x in s.trace if x[5] == "open" and x[0] < net.data()[i][0])
    after = next(x[1] for x, y in zip(s.trace[1:], s.trace) if y[5] == "recovery" and x[5] == "open")
    assert after == pytest.approx(before / 2, abs=1.1)


def test_a_loss_at_the_end_is_repaired_by_a_probe():
    """RFC 8985 Section 7: without a probe the last segment would wait for
    the retransmission timer."""
    net = losing({6}, server=TcpConfig("reno"))                       # the last of seven segments
    got, s, _ = net.fetch(bytes(7 * 1448), until=0.42, close=False)
    assert len(got) == 7 * 1448 and s.stats["probes"] == 1 and s.stats["timeouts"] == 0
    window = s.cc.cwnd
    s.write(b"more")
    net.clock.run(2.0)                                                # the next answer shows that it was a loss
    assert s.stats["retransmissions"] == 1 and s.cc.cwnd == window / 2
    net = losing({5, 6}, server=TcpConfig("reno"))                    # the answer to the probe shows the other loss
    got, s, _ = net.fetch(bytes(7 * 1448), until=5.0, close=False)
    assert len(got) == 7 * 1448 and s.stats["probes"] == 1 and s.stats["timeouts"] == 0
    assert s.stats["retransmissions"] == 2
    net = losing({5, 6}, server=TcpConfig("reno"))                    # so does the end of the connection, and earlier
    got, s, _ = net.fetch(bytes(7 * 1448), until=5.0)
    assert len(got) == 7 * 1448 and s.stats["probes"] == s.stats["timeouts"] == 0
    assert net.log[-1][0] < 0.25 and s.state == "TIME-WAIT"


def test_reordering_is_no_loss():
    net = Tap(server=TcpConfig("reno"), delay=0.02, down=dict(rate=20e6))
    receive, k = net.down.deliver, itertools.count()

    def swap(packet):                                                 # from the 60th on every tenth comes 3 ms late
        n = next(k)
        if n > 60 and n % 10 == 0:
            net.clock.at(net.clock.now + 0.003, lambda: receive(packet))
        else:
            receive(packet)
    net.down.deliver = swap
    got, s, _ = net.fetch(bytes(600_000), until=5.0)
    assert len(got) == 600_000 and s.stats["recoveries"] <= 1 and s.stats["timeouts"] == 0
    assert s.stats["retransmissions"] <= 2


@pytest.mark.parametrize("cc", ["reno", "cubic", "bbr"])
def test_a_delay_spike_is_undone(cc):
    """All packets are 0.7 s late, as during a radio outage that RLC
    repairs: the timer expires, but the time stamps tell that nothing was
    lost."""
    net = Tap(server=TcpConfig(cc, trace=True), client=TcpConfig(receive_buffer=65000), down=dict(rate=10e6))
    send, held = net.down.send, []

    def hold(packet):
        if 0.6 < net.clock.now < 1.3:
            held.append(packet)
            if len(held) == 1:
                net.clock.at(1.3, lambda: [send(x) for x in held])
        else:
            send(packet)
    net.down.send = hold
    got, s, _ = net.fetch(bytes(2_500_000), until=8.0)
    assert len(got) == 2_500_000 and s.stats["timeouts"] >= 1 and s.stats["undone"] == 1
    before = [x[1] for x in s.trace if x[0] < 0.6][-1]
    after = next(x[1] for x in s.trace if x[0] > 1.34)
    assert after > (0.6 if cc == "bbr" else 0.9) * before


def test_closed_window():
    """A receiver without room: the sender probes the window, less and less
    often, and goes on when it opens."""
    s = Sender(10)
    s.window = 0
    assert s.ack(10) == []
    s.clock.run(s.clock.now + 3.0)
    probes = [p for p in s.out]
    assert len(probes) >= 3 and all(not p.payload and p.seq == 1 + 10 * 100 - 1 for p in probes)
    s.out.clear()
    s.window = 500
    assert s.ack(10) == [10, 11, 12, 13, 14]
    assert s.ack(12) == [15, 16]                                      # the window moves on


# ---------------------------------------------------------- congestion controls
def average_window(cc, p, rtt, epochs=30, skip=15):
    """Mean window (segments) when exactly every 1/p-th segment is lost."""
    cc.ssthresh = cc.cwnd = max(1.2 / math.sqrt(p), 1.05 * (rtt / p) ** 0.75)
    now, total, rounds = 0.0, 0, 0
    for k in range(epochs):
        left = 1 / p
        while left > 0:
            w, got = int(cc.cwnd), 0
            left -= w
            while got < w:
                a = min(max(1, w // 10), w - got)
                got, now = got + a, now + rtt * a / w
                cc.on_ack(AckSample(now, a, rtt=rtt, srtt=rtt))
            if k >= skip:
                total, rounds = total + w, rounds + 1
        cc.reduce(now)
        cc.cwnd = cc.ssthresh
    return total / rounds


def test_windows_of_rfc_8312():
    """Tables 1 and 2 of RFC 8312: average window of standard TCP and of
    CUBIC (C = 0.4) for loss rates of 1e-2 to 1e-8."""
    standard = (12, 38, 120, 379, 1200)
    cubic = {0.1: (12, 38, 187, 1054, 5926, 33325, 187400), 0.01: (12, 38, 120, 379, 1200, 5926, 33325)}
    for k, w in enumerate(standard):
        assert average_window(Reno(), 10.0 ** -(k + 2), 0.1) == pytest.approx(w, rel=0.03)
    for rtt, row in cubic.items():
        for k, w in enumerate(row):
            assert average_window(Cubic(hystart=False), 10.0 ** -(k + 2), rtt) == pytest.approx(w, rel=0.08), (rtt, k)


def test_cubic_curve():
    """RFC 8312 Section 4.1: W(t) = C (t - K)^3 + W_max."""
    cc, w, rtt = Cubic(hystart=False), 1000.0, 0.05
    cc.cwnd = cc.ssthresh = w
    cc.reduce(0.0)
    cc.cwnd = cc.ssthresh
    assert cc.cwnd == pytest.approx(0.7 * w, rel=1e-3)
    K, now = (w * 0.3 / 0.4) ** (1 / 3), 0.0
    while now < 1.6 * K:
        n = int(cc.cwnd)
        for _ in range(10):
            now += rtt / 10
            cc.on_ack(AckSample(now, n // 10, rtt=rtt, srtt=rtt))
        want = 0.4 * (now - K) ** 3 + w
        assert cc.cwnd == pytest.approx(want, abs=6 + 1.3 * abs(0.4 * (now + rtt - K) ** 3 + w - want))
    assert cc.cwnd > 1.05 * w


def path(cc, seconds=8.0, rate=20e6, delay=0.02, queue=500_000, mark=math.inf, loss=0.0, flows=1, **cfg):
    """Endless downloads over one bottleneck: goodput (bit/s) of each, the
    senders and the mean queue after 2 s (s)."""
    cfg = TcpConfig(cc, trace=True, **cfg)
    net = Tap(delay=delay, server=cfg, client=cfg, down=dict(rate=rate, queue=queue, mark=mark, loss=loss))
    s, wait = [], []

    def look():
        if net.clock.now > 2.0:
            wait.append(net.down.waiting)
        net.clock.at(net.clock.now + 0.01, look)
    net.server.listen(80, lambda e: (s.append(e), e.write(1 << 40)))
    for _ in range(flows):
        net.client.connect(A, 80)
    net.clock.at(2.0, lambda: start.extend(e.acknowledged for e in s))
    start: list = []
    look()
    net.clock.run(seconds)
    return [8 * (e.acknowledged - a) / (seconds - 2) for e, a in zip(s, start)], s, float(np.mean(wait))


def test_cubic_fills_the_queue_and_bbr_does_not():
    top = 20e6 * 1448 / 1500                                          # headers and time stamps
    (cubic,), s, wait = path("cubic")
    assert cubic > 0.97 * top and wait > 0.06                         # the queue holds up to 200 ms
    (bbr,), s, short = path("bbr", seconds=12.0)
    assert bbr > 0.93 * top and short < 0.02
    cc = s[0].cc
    assert cc.bandwidth * 1500 * 8 == pytest.approx(20e6, rel=0.05) and cc.min_rtt == pytest.approx(0.041, abs=0.002)
    # it measures the empty path every 10 s, with four segments on the way
    quiet = [t for t, w, *_ in s[0].trace if w <= 4 and t > 2]
    assert quiet and 10 < quiet[0] < 11 and quiet[-1] - quiet[0] < 0.35
    # a near server: 50 round trips with four segments, but it remembers the rate of the path
    (near,), s, _ = path("bbr", seconds=12.0, rate=10e6, delay=0.002)
    assert near > 0.93 * top / 2 and s[0].cc.bandwidth * 1500 * 8 == pytest.approx(10e6, rel=0.05)
    # 1 % loss: BBR does not mind, CUBIC does
    bbr, cubic = (path(cc, seconds=5.0, loss=0.01)[0][0] for cc in ("bbr", "cubic"))
    assert bbr > 0.85 * top and cubic < 0.3 * top


def test_real_losses_are_not_taken_back():
    """Nothing overtakes on these paths, so no reduction was a mistake, also
    when the next one starts while segments that the last one repeated are
    still on the way (BBR sends new data all the time)."""
    for cc, loss, queue in (("bbr", 0.005, 100_000), ("bbr", 0.05, 500_000), ("cubic", 0.02, 100_000)):
        _, s, _ = path(cc, seconds=4.0, loss=loss, queue=queue)
        assert s[0].stats["recoveries"] > 8 and s[0].stats["undone"] == 0, (cc, loss)


def test_l4s_keeps_the_queue_short():
    top = 20e6 * 1448 / 1500
    (rate,), s, wait = path("l4s", seconds=6.0, mark=0.001)
    assert rate > 0.9 * top and wait < 0.002
    (rate,), s, wait = path("l4s", seconds=6.0, mark=0.006)
    assert rate > 0.98 * top and wait < 0.007
    assert s[0].stats["retransmissions"] == 0 and 0.01 < s[0].cc.alpha < 0.5
    # two flows share the path
    rates, _, wait = path("l4s", seconds=12.0, mark=0.003, flows=2)
    assert sum(rates) > 0.97 * top and min(rates) > 0.4 * top and wait < 0.0035


def test_marks_reach_the_sender():
    """RFC 8257 Section 3: the receiver tells which segments were marked,
    although it acknowledges only every second one; the window shrinks by
    alpha / 2 once per round trip."""
    cc = Scalable()
    cc.cwnd, cc.ssthresh, cc.alpha = 100.0, 50.0, 0.25
    cc.on_ack(AckSample(1.0, 2, srtt=0.1, marked=2))
    assert cc.cwnd == pytest.approx(100 * (1 - 0.125))
    cc.on_ack(AckSample(1.01, 2, srtt=0.1, marked=2))
    assert cc.cwnd == pytest.approx(87.5)                             # once per round
    cc.on_ack(AckSample(1.1, 6, srtt=0.1, marked=0, new_round=True))
    assert cc.alpha == pytest.approx(0.25 * 15 / 16 + 0.4 / 16)       # 4 of 10 were marked

    k, marks = itertools.count(), {25, 26, 27, 31, 40}
    net = Tap(server=TcpConfig("l4s"), client=TcpConfig("l4s", quick_acks=0))
    send, told = net.down.send, []

    def some(packet):
        p = read_packet(packet)
        if p.payload:
            assert p.ecn == ECT1
        send(mark_congestion(packet) if p.payload and next(k) in marks else packet)
    net.down.send = some
    start = Scalable.on_ack
    try:
        Scalable.on_ack = lambda self, a: (told.append((self, a.acked, a.marked)), start(self, a))[1]
        got, s, c = net.fetch(bytes(80 * 1448), until=2.0, close=False)
    finally:
        Scalable.on_ack = start
    told = [(n, m) for cc, n, m in told if cc is s.cc]
    assert len(got) == 80 * 1448 and sum(n for n, _ in told) == 80 and sum(m for _, m in told) == len(marks)
    assert c.stats["marked"] == 5


def test_classic_congestion_notification():
    """RFC 3168: offered in the handshake; a mark is repeated until the
    sender has reduced its window, and halves it like a loss."""
    cfg, k = TcpConfig("reno", ecn=True), itertools.count()
    net = Tap(server=cfg, client=cfg, down=dict(rate=20e6))
    send = net.down.send
    net.down.send = lambda p: send(mark_congestion(p) if read_packet(p).payload and next(k) == 30 else p)
    got, s, c = net.fetch(bytes(400_000), until=3.0)
    flags = [p.flags & (SYN | ECE | CWR) for _, _, p in net.log]
    assert flags[0] == SYN | ECE | CWR and flags[1] == SYN | ECE
    assert all(p.ecn == ECT0 for _, p in net.data())
    echo = [i for i, (_, w, p) in enumerate(net.log) if w == "up" and p.flags & ECE and not p.flags & SYN]
    cwr = [i for i, (_, w, p) in enumerate(net.log) if w == "down" and p.flags & CWR]
    assert len(echo) > 5 and len(cwr) == 1 and echo[0] < cwr[0]       # one round trip of echoes, one answer
    assert s.stats["retransmissions"] == 0 and s.cc.ssthresh < math.inf and len(got) == 400_000
    # a peer that does not know it
    net = Tap(server=TcpConfig("reno"), client=TcpConfig("reno", ecn=True))
    net.server.listening[80] = None
    _, s, c = net.fetch(bytes(1000), until=1.0)
    assert s._ecn == c._ecn == "classic"                              # a server answers when it is asked, as Linux does


def test_slow_start_and_idle():
    net = Tap(server=TcpConfig("reno", trace=True), client=TcpConfig(quick_acks=1000), delay=0.05)
    s = []
    net.server.listen(80, s.append)
    net.client.connect(A, 80)
    net.clock.run(0.2)
    s[0].write(150 * 1448)
    net.clock.run(1.5)
    t = np.round([x - 0.2 for x, p in net.data()], 6)
    rounds = [int(np.sum(np.isclose(t, 0.1 * k))) for k in range(5)]
    assert rounds == [10, 20, 40, 80, 0]                              # 150 segments in four rounds
    s[0].cc.cwnd = 160.0
    net.clock.run(s[0]._last_sent + 2.5 * s[0].rto)
    s[0].write(150 * 1448)
    assert s[0].cc.cwnd == 40                                         # two timeouts of silence halve it twice
    # hybrid slow start leaves before the queue overflows
    _, ends, _ = path("cubic", seconds=3.0, queue=5_000_000)
    assert ends[0].stats["retransmissions"] == 0 and ends[0].cc.ssthresh < 200


def test_choosing_a_congestion_control():
    class Fixed(Reno):
        def on_ack(self, a):
            self.cwnd = 7.0
    assert make_congestion("bbr", window=20).cwnd == 20 and isinstance(make_congestion(Fixed), Fixed)
    for bad in ("vegas", Reno()):
        with pytest.raises(ValueError):
            make_congestion(bad)
    (rate,), s, _ = path(Fixed, seconds=3.0, ack_every=1)
    assert rate == pytest.approx(7 * 1448 * 8 / 0.0406, rel=0.03)     # seven segments per round trip
