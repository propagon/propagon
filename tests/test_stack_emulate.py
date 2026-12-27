import functools
import http.server
import math
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np
import pytest

from propagon.realtime import VirtualClock
from propagon.stack import (ControlConfig, DriveTest, Internet, NrCell, ProtocolBench, RadioTrace, icmp_echo, ip_address,
                            read_packet, tcp_packet, udp_packet)
from propagon.stack.emulate import Emulation, PacketFilter, Port
from propagon.stack.proxy import Proxy
from propagon.stack.tunnel import NetworkSpace, UdpPort

PHONE, SERVER = ip_address("10.45.0.2"), ip_address("10.45.0.1")


def echo_server():
    def answer(packet):
        p = read_packet(packet)
        port.send(icmp_echo(p.dst, p.src, p.dport, p.seq, p.payload, reply=True))
    port = Port(answer)
    return port


# ------------------------------------------------------------------ the engine
def ping(clock=None, seconds=2.0, spend=0.0, **kw):
    """Round-trip times of 20 echo requests, and the emulation."""
    sent, back = {}, {}

    def got(packet):
        back[read_packet(packet).seq] = e.now
    phone = Port(got)
    e = Emulation(ProtocolBench(duration=10.0), [phone], echo_server(), clock=clock or VirtualClock(), **kw)

    def send(i):
        sent[i] = e.now
        phone.send(icmp_echo(PHONE, SERVER, 1, i))
        if spend:
            e.pace.clock.spend(spend)
    for i in range(20):
        e.at(0.1 + 0.0517 * i, lambda i=i: send(i))
    e.run(seconds)
    return [back[i] - sent[i] for i in sorted(back)], e


def test_echo_in_virtual_time():
    a, e = ping()
    assert len(a) == 20 and all(0.002 < x < 0.03 for x in a)
    assert a == ping()[0]                                             # the same every time
    assert e.result.duration == pytest.approx(2.0, abs=0.001) and e.pace.late.missed == 0 and e.release.worst < 1e-9
    c = e.summary()["phones"][0]
    assert c["UL"]["packets"] == c["UL"]["arrived"] == c["DL"]["arrived"] == 20 and c["DL"]["bytes"] == 20 * 84
    with pytest.raises(ValueError):
        e.run()


def test_the_way_to_the_server():
    near, far = ping()[0], ping(internet=Internet(distance_km=1000.0, core_delay=0.001))[0]
    more = 2 * 5e-6 * 1500                                            # rounded up to slots in which the phone listens
    assert more - 0.003 < sum(far) / 20 - sum(near) / 20 < more + 0.003


def test_a_slow_computer_slips():
    a, e = ping(spend=0.3)
    assert len(a) == 20 and len(e.pace.slips) >= 19 and 19 * 0.29 < e.pace.slipped < 6.1
    assert all(x < 0.35 for x in a)


def test_real_time():
    a, e = ping(clock=None, seconds=1.3)
    assert len(a) == 20
    from propagon.realtime import WallClock
    t = time.perf_counter()
    a, e = ping(clock=WallClock(), seconds=1.3)
    assert time.perf_counter() - t >= 1.29 and len(a) == 20
    assert e.pace.late.percentile(50) < 0.02                          # a busy test machine is slow


def test_phones_reach_each_other_and_strangers_nobody():
    got = []
    a, b = Port(), Port(lambda p: got.append(read_packet(p)))
    e = Emulation(ProtocolBench(n_users=3, duration=1.0), {0: a, 2: b}, clock=VirtualClock())
    to = ip_address(Emulation.address(2))
    for i in range(5):
        e.at(0.1 * i, lambda i=i: a.send(udp_packet(PHONE, 1000 + i, to, 7, b"hello")))
    e.at(0.1, lambda: a.send(udp_packet(PHONE, 1, SERVER, 7, b"nobody")))
    e.at(0.1, lambda: a.send(b"\x60" + bytes(60)))                    # IPv6
    e.run()
    assert [p.sport for p in got] == [1000, 1001, 1002, 1003, 1004] and e.strange == 2


def test_packets_that_the_radio_cannot_carry():
    a, got = Port(), []
    e = Emulation(ProtocolBench(duration=1.0), [a], Port(got.append), clock=VirtualClock())
    longest = udp_packet(PHONE, 1, SERVER, 7, bytes(8999 - 28))
    for p in (longest, udp_packet(PHONE, 1, SERVER, 7, bytes(9000 - 28)), b"", b"\x45", bytes(100)):
        e.at(0.1, lambda p=p: a.send(p))
    e.run()
    assert got == [longest] and e.strange == 4


def test_connection_control_and_capture(tmp_path):
    e = Emulation(ProtocolBench(duration=3.0, control=ControlConfig()), [Port()], echo_server(), clock=VirtualClock(),
                  capture=True)
    e.at(0.5, lambda: e.phones[0].send(icmp_echo(PHONE, SERVER, 1, 1)))
    r = e.run()
    assert "connected" in [s for _, s in r.states(0)]                 # the packet has woken the phone up
    assert e.counts[0, "DL"].arrived == 1 and e.counts[0, "UL"].delay.worst > 0.02
    assert e.write_pcap(tmp_path / "phone.pcap") == e.write_pcap(tmp_path / "server.pcap", "server") == 2
    assert struct.unpack("<I", (tmp_path / "phone.pcap").read_bytes()[:4])[0] in (0xA1B2C3D4, 0xA1B23C4D)
    with pytest.raises(ValueError):
        e.write_pcap(tmp_path / "x", "moon")
    with pytest.raises(ValueError):
        ping()[1].write_pcap(tmp_path / "x")


def test_wrong_ports():
    p = Port()
    with pytest.raises(ValueError):
        Emulation(ProtocolBench(), [Port(), Port()])
    Emulation(ProtocolBench(), [p])
    with pytest.raises(ValueError):
        Emulation(ProtocolBench(), [p])


# --------------------------------------------------------------- packet filters
def test_filters():
    call = udp_packet(PHONE, 4000, SERVER, 5004, b"x", dscp=46)
    back = udp_packet(SERVER, 5004, PHONE, 4000, b"x")
    web = tcp_packet(PHONE, 4000, SERVER, 443, 1, 0, 2, 100)
    for f, fits in [(PacketFilter(1), (1, 1, 1)), (PacketFilter(1, "udp"), (1, 1, 0)), (PacketFilter(1, "TCP"), (0, 0, 1)),
                    (PacketFilter(1, port=(5000, 5100)), (1, 1, 0)), (PacketFilter(1, port=443), (0, 0, 1)),
                    (PacketFilter(1, phone_port=4000), (1, 1, 1)), (PacketFilter(1, phone_port=5004), (0, 0, 0)),
                    (PacketFilter(1, dscp=46), (1, 0, 0)), (PacketFilter(1, address="10.45.0.0/28"), (1, 1, 1)),
                    (PacketFilter(1, address="192.0.2.1"), (0, 0, 0)), (PacketFilter(1, 1, port=5004), (0, 0, 0))]:
        assert (f.fits("UL", call), f.fits("DL", back), f.fits("UL", web)) == tuple(map(bool, fits)), f
    fragment = call[:6] + b"\0\x10" + call[8:]
    assert not PacketFilter(1, port=5004).fits("UL", fragment) and PacketFilter(1, "udp").fits("UL", fragment)
    assert not PacketFilter(1, port=5004).fits("UL", icmp_echo(PHONE, SERVER, 1, 1))
    with pytest.raises(ValueError):
        PacketFilter(1, "carrier pigeon")


def test_filters_choose_the_bearer():
    """A call next to a full queue."""
    def delays(filters):
        phone, server = Port(), Port()
        e = Emulation(ProtocolBench(duration=2.0, dl_bits=350.0, scheduler="qos"), [phone], server, filters,
                      clock=VirtualClock())
        out = []
        phone._function = lambda p: out.append((e.now, read_packet(p)))

        def flood():
            for _ in range(12):
                server.send(udp_packet(SERVER, 9, PHONE, 9, bytes(1200)))
            if e.now < 1.5:
                e.at(e.now + 0.01, flood)
        flood()
        sent = {}
        for i in range(20):
            e.at(0.5 + 0.05 * i, lambda i=i: (sent.update({i: e.now}),
                                             server.send(udp_packet(SERVER, 5004, PHONE, i + 1, bytes(100)))))
        e.run()
        return [t - sent[p.dport - 1] for t, p in out if p.sport == 5004]
    fast, slow = delays([PacketFilter(1, "udp", 5004)]), delays([])
    assert len(fast) >= 19 and max(fast) < 0.03 < 0.2 < max(slow)


# ---------------------------------------------------------------- UDP datagrams
def test_datagrams():
    phone, server = UdpPort(), UdpPort()
    a, b = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2))
    for s in (a, b):
        s.bind(("127.0.0.1", 0))
        s.settimeout(10.0)
    server.peer, server._fixed = b.getsockname(), True
    with Emulation(ProtocolBench(duration=60.0), [phone], server) as e:
        for i in range(20):
            up = udp_packet(PHONE, 1000, SERVER, i, b"up")
            a.sendto(up, phone.address)
            assert b.recv(2000) == up
            down = udp_packet(SERVER, i, PHONE, 1000, b"down")
            a.sendto(down, server.address)                            # not from its peer
            b.sendto(down, server.address)
            assert a.recv(2000) == down
    assert e.counts[0, "UL"].arrived == e.counts[0, "DL"].arrived == e.counts[0, "DL"].packets == 20
    a.close(), b.close()


# --------------------------------------------------------------------- the proxy
DATA = bytes(range(256)) * 4000


class Site(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    asked: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.asked.append((self.path, self.headers.get("Host"), self.headers.get("Connection"), len(self.headers)))
        self.send_response(200)
        self.send_header("Content-Length", str(len(DATA)))
        self.end_headers()
        self.wfile.write(DATA)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def browsing():
    site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
    site.daemon_threads = True
    threading.Thread(target=site.serve_forever, daemon=True).start()
    proxy = Proxy(0, n_phones=2)

    def resolve(name):
        if name != "web.example":
            raise OSError("no such name")
        return "192.0.2.7"

    def reach(target):
        if target != ("192.0.2.7", 80):
            raise ConnectionRefusedError
        return socket.create_connection(site.server_address)
    proxy.resolve, proxy.reach = resolve, reach
    with Emulation(ProtocolBench(n_users=2, duration=120.0), proxy.phones, proxy.server) as e:
        yield proxy, e
    site.shutdown()
    site.server_close()


def connect(proxy, user=0):
    s = socket.create_connection(proxy.addresses[user], timeout=20.0)
    s.settimeout(20.0)
    return s


def everything(s):
    out = b""
    while True:
        x = s.recv(65536)
        if not x:
            return out
        out += x


def test_http_proxy(browsing):
    proxy, e = browsing
    for u in (0, 1):
        o = urllib.request.build_opener(urllib.request.ProxyHandler({"http": "http://%s:%d" % proxy.addresses[u]}))
        with o.open("http://web.example/a?b=c", timeout=20) as r:
            assert r.read() == DATA
        with o.open("http://web.example/", data=DATA, timeout=20) as r:
            assert r.read() == DATA
        assert e.counts[u, "DL"].arrived_bytes > 2 * len(DATA) and e.counts[u, "UL"].arrived_bytes > len(DATA)
    assert Site.asked[-1][:3] == ("/a?b=c", "web.example", "close")
    for text, code in ((b"GET http://nope.example/ HTTP/1.1\r\n\r\n", b"502"), (b"GET / HTTP/1.1\r\n\r\n", b"400"),
                       (b"CONNECT 192.0.2.8:80 HTTP/1.1\r\n\r\n", b"502"), (b"nonsense\r\n\r\n", b"400")):
        with connect(proxy) as s:
            s.sendall(text)
            assert everything(s).split()[1] == code
    with connect(proxy) as s:                                         # what is for the proxy stays there
        s.sendall(b"GET http://web.example/ HTTP/1.1\r\nHost: web.example\r\nProxy-Authorization: Basic eDp5\r\n"
                  b"Connection: keep-alive, X-Hop\r\nX-Hop: 1\r\nX-End: 2\r\n\r\n")
        assert everything(s).endswith(DATA)
    assert Site.asked[-1] == ("/", "web.example", "close", 3)         # Host, X-End, Connection


@pytest.mark.parametrize("name", [b"", b"a..b", b"a..", b"x" * 64 + b".com", b"x" * 300 + b".com", b"caf\xe9.fr",
                                  b".".join([b"abcdefgh"] * 30)])
def test_names_that_nobody_can_have(browsing, name):
    proxy, e = browsing
    with connect(proxy) as s:
        s.sendall(b"CONNECT " + name + b":443 HTTP/1.1\r\n\r\n")
        assert everything(s).split()[1] == b"400"
    if len(name) < 256:
        with connect(proxy) as s:
            s.sendall(b"\5\1\0")
            assert s.recv(2) == b"\5\0"
            s.sendall(b"\5\1\0\3" + bytes([len(name)]) + name + b"\0\x50")
            assert everything(s)[1] == 4
    assert e.error is None


def test_socks(browsing):
    proxy, e = browsing
    name = b"web.example"
    for target in (b"\3" + bytes([len(name)]) + name, b"\1\xc0\0\2\7"):
        with connect(proxy) as s:
            for b in b"\5\2\2\0":                                     # byte by byte
                s.sendall(bytes([b]))
                time.sleep(0.002)
            assert s.recv(2) == b"\5\0"
            s.sendall(b"\5\1\0" + target + b"\0\x50")
            assert s.recv(10) == b"\5\0\0\1" + bytes(6)
            s.sendall(b"GET / HTTP/1.1\r\nHost: web.example\r\nConnection: close\r\n\r\n")
            s.shutdown(socket.SHUT_WR)                                # half closed: the answer still comes
            assert everything(s).endswith(DATA)
    for ask, answer in ((b"\5\1\0\3\4nope\0\x50", 5), (b"\5\1\0\1\xc0\0\2\x08\0\x50", 5), (b"\5\2\0\1\1\1\1\1\0\x50", 7),
                        (b"\5\1\0\4" + bytes(18), 8)):
        with connect(proxy) as s:
            s.sendall(b"\5\1\0")
            assert s.recv(2) == b"\5\0"
            s.sendall(ask)
            assert everything(s)[1] == answer
    with connect(proxy) as s:                                         # greeting and request at once
        s.sendall(b"\5\1\0\5\1\0\1\xc0\0\2\7\0\x50GET / HTTP/1.1\r\nHost: web.example\r\nConnection: close\r\n\r\n")
        got = everything(s)
        assert got.startswith(b"\5\0\5\0\0\1" + bytes(6) + b"HTTP/1.1") and got.endswith(DATA)
    with connect(proxy) as s:
        s.sendall(b"\5\1\2")                                          # only with a password
        assert everything(s) == b""


def test_a_reader_that_waits(browsing):
    """The proxy does not collect what the program does not read."""
    proxy, e = browsing
    with connect(proxy) as s:
        s.sendall(b"CONNECT web.example:80 HTTP/1.1\r\n\r\n")
        assert s.recv(100).startswith(b"HTTP/1.1 200")
        s.sendall(b"GET / HTTP/1.1\r\nHost: web.example\r\n\r\n" * 12)     # 12 MB
        time.sleep(1.5)
        assert max(x.out.size for x in list(proxy.phones[0].ends.values())) < 3_000_000
        n = 0
        while n < 12 * len(DATA):
            n += len(s.recv(1 << 20))


# -------------------------------------------------------------- network namespaces
def can_make_spaces() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        NetworkSpace("10.45.0.2").close()
    except OSError:
        return False
    return True


spaces = pytest.mark.skipif(not can_make_spaces(), reason="no network namespaces here")

SERVE = """
import socket
s = socket.create_server(("", 80))
print("ready", flush=True)
c, _ = s.accept()
data = b""
while (x := c.recv(65536)):
    data += x
c.sendall(data[::-1])
"""
ASK = """
import os, socket, sys
data = os.urandom(500_000)
s = socket.create_connection(("10.45.0.1", 80), timeout=20)
s.sendall(data)
s.shutdown(socket.SHUT_WR)
back = b""
while (x := s.recv(65536)):
    back += x
sys.exit(back != data[::-1])
"""


@spaces
def test_the_queue_of_a_space():
    ask = "import fcntl, socket, struct; r = fcntl.ioctl(socket.socket(), 0x8942, b'tun0'.ljust(40, b'\\0')); " \
          "print(struct.unpack_from('i', r, 16)[0])"
    with NetworkSpace("10.45.0.2", queue=77) as s:
        assert int(s.run([sys.executable, "-c", ask], capture_output=True).stdout) == 77


@spaces
def test_programs_in_spaces():
    """The TCP of Linux at both ends."""
    with NetworkSpace("10.45.0.2") as phone, NetworkSpace("10.45.0.1") as server:
        with Emulation(ProtocolBench(duration=60.0), [phone.port], server.port) as e:
            p = server.popen([sys.executable, "-c", SERVE], stdout=subprocess.PIPE)
            assert p.stdout.readline() == b"ready\n"
            assert phone.run([sys.executable, "-c", ASK], timeout=40).returncode == 0
            p.stdout.close()
        assert e.counts[0, "UL"].arrived_bytes > 500_000 < e.counts[0, "DL"].arrived_bytes
        assert phone.run(["no such program"], stderr=subprocess.DEVNULL).returncode == 127
        sleeper = phone.popen(["sleep", "1000"])
    assert sleeper.poll() is not None and not os.path.exists(f"/proc/{phone._holder.pid}/ns")


@spaces
def test_a_space_that_closes_first():
    phone, server = NetworkSpace("10.45.0.2"), NetworkSpace("10.45.0.1")
    with Emulation(ProtocolBench(duration=60.0), [phone.port], server.port) as e:
        assert phone.run(["true"]).returncode == 0
        phone.close()
        server.close()
        t, end = e.net.now, time.monotonic() + 20.0
        while e.net.now < t + 0.1 and time.monotonic() < end:
            time.sleep(0.01)
        assert e.net.now >= t + 0.1 and e.error is None               # the clock runs on


@spaces
def test_spaces_see_nothing_else():
    code = "import socket; print([n for _, n in socket.if_nameindex()])"
    with NetworkSpace("10.45.0.2") as phone:
        out = phone.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    assert {"'lo'", "'tun0'"} <= {x.strip(" []\n") for x in out.split(",")} and "eth0" not in out
    assert math.isfinite(phone._holder.returncode)


def test_tables_are_ready_before_the_clock_starts(monkeypatch):
    """The first packet of a drive would otherwise wait 0.15 s for a table."""
    drive = DriveTest([NrCell(pci=1)], duration=0.3, traces=[RadioTrace(np.full((30, 1), -80.0))])
    phone, got = Port(), []
    e = Emulation(drive, [phone], Port(got.append), clock=VirtualClock())
    sizes = [set(ab._thr_cache) for ab in drive._ab.values()]
    packet = udp_packet(ip_address("10.45.0.2"), 9, ip_address("10.45.0.1"), 9, bytes(1000))
    e.at(0.1, lambda: phone.send(packet))
    e.run()
    assert len(got) == 1 and sizes == [set(ab._thr_cache) for ab in drive._ab.values()] and sizes[0]
