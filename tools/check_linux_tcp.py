"""Check Propagon's TCP against the TCP of the Linux kernel.

    sudo python tools/check_linux_tcp.py talk      # both talk to each other
    sudo python tools/check_linux_tcp.py compare   # both do the same transfers

``talk`` lets :class:`propagon.stack.TcpEndpoint` exchange data with the
kernel in real time, in both directions, over a path that loses and
reorders packets, and compares the received bytes. ``compare`` runs
transfers between two kernels over an emulated path and the same transfers
in the simulator, and prints goodput, delay and retransmissions of both.

Needs Linux, root (for TUN devices in network namespaces of their own;
nothing of the computer's network is touched) and Python 3.12.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import heapq
import json
import math
import os
import select
import socket
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from propagon.stack.internet import EventClock, Host, Wire  # noqa: E402
from propagon.stack.tcp import TcpConfig  # noqa: E402

SERVER, CLIENT, PORT = "198.18.0.1", "198.19.0.1", 443
TUNSETIFF, IFF_TUN, IFF_NO_PI = 0x400454CA, 1, 0x1000
SIOCSIFADDR, SIOCSIFNETMASK, SIOCSIFFLAGS, SIOCGIFFLAGS, SIOCSIFTXQLEN = 0x8916, 0x891C, 0x8914, 0x8913, 0x8943
TCP_INFO = struct.Struct("=8B24I4Q")


def tunnel(address: str) -> int:
    """A TUN device with ``address``/15 in this network namespace."""
    fd = os.open("/dev/net/tun", os.O_RDWR | os.O_NONBLOCK)
    name = b"tun0".ljust(16, b"\0")
    fcntl.ioctl(fd, TUNSETIFF, name + struct.pack("H22x", IFF_TUN | IFF_NO_PI))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for req, a in ((SIOCSIFADDR, address), (SIOCSIFNETMASK, "255.254.0.0")):
            fcntl.ioctl(s, req, name + struct.pack("HH4s8x", socket.AF_INET, 0, socket.inet_aton(a)) + bytes(8))
        fcntl.ioctl(s, SIOCSIFTXQLEN, name + struct.pack("i20x", 10000))
        fcntl.ioctl(s, SIOCSIFFLAGS, name + struct.pack("H22x", 1 | 64))                      # up, running
    return fd


def info(s: socket.socket) -> dict:
    """What the kernel knows about a connection (struct tcp_info)."""
    raw = s.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 256)
    v = TCP_INFO.unpack_from(raw.ljust(TCP_INFO.size, b"\0"))
    return dict(options=v[5], rtt=v[23], cwnd=v[26], retransmissions=v[31], acknowledged=v[34])


def kernel(chan: socket.socket, address: str, serve):
    """A child process: the kernel's TCP in a namespace of its own."""
    os.unshare(os.CLONE_NEWNET)
    fd = tunnel(address)
    socket.send_fds(chan, [b"tun"], [fd])
    chan.recv(1)
    chan.sendall(json.dumps(serve()).encode() + b"\n")
    chan.recv(1)
    os._exit(0)


def start(address: str, serve) -> tuple:
    """Run ``serve`` in a child; returns (channel, TUN device, process)."""
    a, b = socket.socketpair()
    pid = os.fork()
    if pid == 0:
        a.close()
        try:
            kernel(b, address, serve)
        except BaseException as e:
            print("child:", repr(e), file=sys.stderr)
            os._exit(1)
    b.close()
    _, fds, _, _ = socket.recv_fds(a, 16, 1)
    return a, fds[0], pid


class RealClock:
    """The clock of :class:`EventClock` in real time; reads the TUN devices
    between the actions."""

    def __init__(self):
        self.zero, self.now = time.monotonic(), 0.0
        self._heap: list = []
        self._count = 0

    def at(self, t, action):
        self._count += 1
        heapq.heappush(self._heap, (t, self._count, action))

    def run(self, readers: dict, stop, limit: float):
        """``readers``: file descriptor -> function that takes a packet."""
        while not stop() and self.now < limit:
            self.now = time.monotonic() - self.zero
            while self._heap and self._heap[0][0] <= self.now:
                heapq.heappop(self._heap)[2]()
            wait = min(max(self._heap[0][0] - self.now, 0.0) if self._heap else 0.05, 0.05)
            for fd in select.select(list(readers), [], [], wait)[0]:
                for _ in range(64):
                    try:
                        packet = os.read(fd, 65536)
                    except BlockingIOError:
                        break
                    self.now = time.monotonic() - self.zero
                    if packet[0] >> 4 == 4:                           # not the kernel's IPv6 greetings
                        readers[fd](packet)


# ------------------------------------------------------- what the kernels do
def serving(cc: str, size: int, data: bytes | None = None, limit: float = 1e9, ecn: bool = False):
    def run():
        if ecn:
            Path("/proc/sys/net/ipv4/tcp_ecn").write_text("1")
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_CONGESTION, cc.encode())
        s.bind((SERVER, PORT))
        s.listen(1)
        c, _ = s.accept()
        c.recv(100)
        c.setblocking(False)
        rows, left, t0 = [], memoryview(data if data is not None else bytes(size)), time.monotonic()
        while left and time.monotonic() - t0 < limit:
            select.select([], [c], [], 0.01)
            try:
                left = left[c.send(left[:1 << 18]):]
            except BlockingIOError:
                pass
            i = info(c)
            rows.append((time.monotonic() - t0, i["cwnd"], i["rtt"] / 1e6, i["retransmissions"], i["acknowledged"],
                         i["options"]))
        c.setblocking(True)
        if left:
            c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        else:
            c.shutdown(socket.SHUT_WR)
            c.recv(1)
        c.close()
        return rows
    return run


def fetching(ecn: bool = False):
    def run():
        if ecn:
            Path("/proc/sys/net/ipv4/tcp_ecn").write_text("1")
        s = socket.create_connection((SERVER, PORT))
        t0, h, n, t = time.monotonic(), hashlib.sha256(), 0, 0.0
        s.sendall(b"GET /\r\n")
        try:
            while x := s.recv(1 << 18):
                h.update(x)
                n += len(x)
                t = time.monotonic() - t0
        except ConnectionResetError:
            pass
        return dict(bytes=n, time=t, sha=h.hexdigest(), options=info(s)["options"])
    return run


def ask(chan: socket.socket):
    chan.settimeout(5)
    raw = b""
    while not raw.endswith(b"\n"):
        raw += chan.recv(1 << 20)
    chan.sendall(b"x")
    return json.loads(raw)


def ready(chan: socket.socket) -> bool:
    return bool(select.select([chan], [], [], 0)[0])


# ----------------------------------------------------------------- talk
class Shuffle(Wire):
    """A wire that also delays a share of the packets, so that others
    overtake them."""
    late = 0.02

    def send(self, packet):
        if self._rng.random() < self.late:
            self.clock.at(self.clock.now + self.delay + 0.004, lambda: self.deliver(packet))
        else:
            super().send(packet)


def talk(cc: str, up: bool, size: int = 6_000_000, loss: float = 0.01, delay: float = 0.01, ecn: bool = False) -> dict:
    """The kernel is the server (``up`` False: it sends) or the client."""
    data = os.urandom(size)
    want = hashlib.sha256(data).hexdigest()
    chan, tun, pid = start(CLIENT if up else SERVER, fetching(ecn) if up else serving(cc, size, data, ecn=ecn))
    clock, sha, got, ends = RealClock(), hashlib.sha256(), [0, None], []
    me = Host(clock, SERVER if up else CLIENT, config=TcpConfig(congestion=cc, ecn=ecn))
    mark = 0.004 if ecn else math.inf
    kw = dict(delay=delay, loss=loss, rate=50e6, queue=200_000, mark=mark)
    me.output = Shuffle(clock, lambda p: os.write(tun, p), seed=1, **kw).send
    way = Shuffle(clock, me.receive, seed=2, **kw)
    if up:
        def accept(e):
            ends.append(e)
            e.on_data = lambda _: (e.write(data), e.close())
        me.listen(PORT, accept)
    chan.sendall(b"g")
    if not up:
        time.sleep(0.2)

        def take(d):
            sha.update(d)
            got[0] += len(d)
            got[1] = clock.now
        e = me.connect(SERVER, PORT, on_data=take, on_close=lambda: e.close())
        e.write(b"GET /\r\n")
        ends.append(e)
    clock.run({tun: way.send}, lambda: ready(chan), 60)
    r = ask(chan)
    os.waitpid(pid, 0)
    e = ends[0]
    if up:
        ok, t = r["sha"] == want and r["bytes"] == size, r["time"]
        options = r["options"]
    else:
        ok, t = sha.hexdigest() == want and got[0] == size, got[1]
        options = r[-1][5]
    names = [n for b, n in ((1, "time stamps"), (2, "SACK"), (4, "window scale"), (8, "ECN")) if options & b]
    return dict(ok=ok, time=t, mbps=size * 8 / t / 1e6, stats=e.stats, options=names, state=e.state)


# -------------------------------------------------------------- compare
def two_kernels(cc: str, path: dict, seconds: float) -> tuple:
    """The two child processes of a transfer."""
    size = int(path["rate"] / 8 * seconds * 1.5)
    return start(SERVER, serving(cc, size, limit=seconds)), start(CLIENT, fetching())


def transfer(ends: tuple, path: dict, seconds: float) -> dict:
    """The transfer between two kernels over the emulated ``path``."""
    (a, ta, pa), (b, tb, pb) = ends
    clock = RealClock()
    down = Wire(clock, lambda p: os.write(tb, p), seed=3, **path)
    back = Wire(clock, lambda p: os.write(ta, p), delay=path["delay"], seed=4)
    a.sendall(b"g")
    time.sleep(0.2)
    b.sendall(b"g")
    clock.run({ta: down.send, tb: back.send}, lambda: ready(a), seconds + 5)
    rows = ask(a)
    for p in (pa, pb):
        if p == pb:
            os.kill(p, 9)                                             # our own child: its peer is gone
        os.waitpid(p, 0)
    os.close(ta)
    os.close(tb)
    return dict(rows=[r[:5] for r in rows], dropped=down.stats["dropped"])


def simulated(cc: str, path: dict, seconds: float) -> dict:
    """The same transfer in the simulator."""
    clock = EventClock()
    cfg = TcpConfig(congestion=cc)
    server, client = Host(clock, SERVER, config=cfg), Host(clock, CLIENT, config=cfg)
    down = Wire(clock, client.receive, seed=3, **path)
    server.output = down.send
    client.output = Wire(clock, server.receive, delay=path["delay"], seed=4).send
    ends, rows = [], []

    def accept(e):
        ends.append(e)

        def begin(_):
            t0 = clock.now
            e.write(int(path["rate"] / 8 * seconds * 1.5))

            def look():
                rows.append((clock.now - t0, int(e.cc.cwnd), e.srtt, e.stats["retransmissions"], e.acknowledged))
                clock.at(clock.now + 0.01, look)
            look()
        e.on_data = begin
    server.listen(PORT, accept)
    client.connect(SERVER, PORT).write(b"GET /\r\n")
    clock.run(seconds + 4 * path["delay"])
    return dict(rows=[r for r in rows if r[0] <= seconds], dropped=down.stats["dropped"])


def summary(r: dict, skip: float = 0.0) -> dict:
    rows = [x for x in r["rows"] if x[0] >= skip]
    t = rows[-1][0] - rows[0][0]
    d = [x[2] for x in rows if x[2]]
    return dict(mbps=(rows[-1][4] - rows[0][4]) * 8 / t / 1e6, rtt=1e3 * sum(d) / len(d),
                cwnd=sum(x[1] for x in rows) / len(rows), again=rows[-1][3], dropped=r["dropped"])


def thin(rows) -> list:
    """Ten samples per second: time (s), window (segments), smoothed round-trip time (ms)."""
    return [[round(x[0], 2), round(x[1]), round(1e3 * x[2], 1)] for x in rows[::10]]


def rounded(x: dict) -> dict:
    return {k: round(v, 2) for k, v in x.items()}


PATHS = {"20 Mbit/s, 40 ms, queue of one BDP": dict(rate=20e6, delay=0.02, queue=100_000),
         "20 Mbit/s, 40 ms, queue of five BDP": dict(rate=20e6, delay=0.02, queue=500_000),
         "20 Mbit/s, 40 ms, short queue, 0.5 % loss": dict(rate=20e6, delay=0.02, queue=100_000, loss=0.005),
         "8 Mbit/s, 100 ms, queue of one BDP": dict(rate=8e6, delay=0.05, queue=100_000)}


def compare(seconds: float = 15.0, out: str | None = None):
    jobs = [(cc, name) for name in PATHS for cc in ("reno", "cubic", "bbr")]
    ends = [two_kernels(cc, PATHS[name], seconds) for cc, name in jobs]
    with ThreadPoolExecutor(3) as pool:                               # every run needs little of a processor
        real = list(pool.map(lambda e, j: transfer(e, PATHS[j[1]], seconds), ends, jobs))
    sim = [simulated(cc, PATHS[name], seconds) for cc, name in jobs]
    keep = []
    for (cc, name), a, b in zip(jobs, real, sim):
        x, y = summary(a), summary(b)
        keep.append(dict(path=name, cc=cc, linux=rounded(x), propagon=rounded(y), linux_rows=thin(a["rows"]),
                         propagon_rows=thin(b["rows"])))
        print(f"{name:42s} {cc:6s}", *(f"{k} {x[k]:7.1f} /{y[k]:7.1f}" for k in x))
    if out:
        rows = ",\n".join(json.dumps(x, separators=(",", ":")) for x in keep)
        Path(out).write_text(f"[{rows}]\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["talk", "compare"])
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.what == "talk":
        for up in (False, True):
            for cc in ("cubic", "bbr", "reno"):
                for ecn in ((False, True) if cc == "cubic" else (False,)):
                    r = talk(cc, up, ecn=ecn)
                    way = "Propagon sends, Linux receives" if up else "Linux sends, Propagon receives"
                    print(f"{way}, {cc}{' with ECN' if ecn else ''}: {'same bytes' if r['ok'] else 'DIFFERENT'}, "
                          f"{r['mbps']:.1f} Mbit/s, options {r['options']}, {r['state']}, {r['stats']}")
    else:
        compare(args.seconds, args.out)
