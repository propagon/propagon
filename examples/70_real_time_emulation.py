"""Real programs over the simulated network, in real time (v4.6).

Until now everything was simulated, the applications too. Here programs of
this computer talk to each other, and each of their packets crosses the
simulated radio network and comes out when it would have come out of a real
one. The example takes about half a minute, because real time cannot be
hurried. Parts 2 to 4 start programs in Linux network namespaces and are left
out on other systems; part 5 works everywhere.

    python 70_real_time_emulation.py
"""
import http.server
import socket
import sys
import threading
import time
import urllib.request

import numpy as np

from propagon.oran import Label, Monitor, RemoteRic, RicServer, SliceAssurance
from propagon.realtime import VirtualClock
from propagon.stack import (Download, DriveTest, Emulation, NetworkSpace, NrCell, PacketFilter, Port, ProtocolBench,
                            Proxy, RadioTrace, Slice, icmp_echo, ip_address, read_packet)
from propagon.stack.cli import bench_for

PHONE, SERVER = "10.45.0.2", "10.45.0.1"

# 1. Packets of your own
# A port is where packets enter and leave. This one belongs to a function. With
# a virtual clock nothing has to wait, and the result is the same every time.
sent, back = {}, []
server = Port(lambda p: server.send(icmp_echo(read_packet(p).dst, read_packet(p).src, 1, read_packet(p).seq, reply=True)))
phone = Port(lambda p: back.append(1e3 * (emulation.now - sent[read_packet(p).seq])))
emulation = Emulation(ProtocolBench(duration=10.0), [phone], server, clock=VirtualClock())


def ask(i):
    sent[i] = emulation.now
    phone.send(icmp_echo(ip_address(PHONE), ip_address(SERVER), 1, i))


for i in range(100):
    emulation.at(0.0317 * i, lambda i=i: ask(i))
emulation.run()
print(f"{len(back)} echoes, {min(back):.1f} to {max(back):.1f} ms, median {np.median(back):.1f} ms")

# 2. Programs that know nothing about it
# A NetworkSpace is a computer inside this one, whose only way out is the
# simulated network. Any program runs in it.
try:
    NetworkSpace(PHONE).close()
    linux = True
except OSError as e:
    linux = False
    print("no network namespaces here, parts 2 to 4 are left out:", e)

SERVE = """
import socket
s = socket.create_server(("", 80))
print("ready", flush=True)
while True:
    c, _ = s.accept()
    try:
        c.sendall(bytes(int(c.recv(100))))
    except OSError:
        pass
    c.close()
"""
FETCH = """
import socket, sys, time
t = time.perf_counter()
s = socket.create_connection(("10.45.0.1", 80))
s.sendall(sys.argv[1].encode())
n = 0
while (x := s.recv(1 << 20)):
    n += len(x)
print(8e-6 * n / (time.perf_counter() - t))
"""


def program(code, *args):
    return [sys.executable, "-c", code, *args]


if linux:
    for down in (10.0, 50.0):
        with NetworkSpace(PHONE) as phone, NetworkSpace(SERVER) as server:
            with Emulation(bench_for(down, down / 5), [phone.port], server.port) as e:
                p = server.popen(program(SERVE), stdout=subprocess.PIPE, text=True)
                p.stdout.readline()
                mbps = float(phone.run(program(FETCH, str(int(down * 4e5))), capture_output=True, text=True).stdout)
                p.stdout.close()
        late = e.summary()["slots"]
        print(f"cell with a peak of {down:.0f} Mbit/s: Linux downloads with {mbps:.1f} Mbit/s; 99 % of the slots of "
              f"the radio began less than {late['p99_ms'] + 0.01:.2f} ms late")

# 3. A call next to a download
# Both are real programs. A PacketFilter gives the packets of the call a bearer
# of their own, as a mobile network does.
TALK = """
import socket, struct, time
import subprocess
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("", 5004))
data, phone = s.recvfrom(100)
for i in range(150):
    s.sendto(struct.pack("d", time.perf_counter()) + bytes(60), phone)
    time.sleep(0.02)
"""
LISTEN = """
import socket, struct, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.settimeout(1.0)
s.sendto(b"hello", ("10.45.0.1", 5004))
late = []
try:
    while len(late) < 150:
        packet = s.recv(100)
        late.append(1e3 * (time.perf_counter() - struct.unpack("d", packet[:8])[0]))
except TimeoutError:
    pass
late.sort()
print(late[len(late) // 2], late[int(0.95 * len(late))])
"""
if linux:
    for name, filters in (("one queue for all", []), ("5QI 1 for the call", [PacketFilter(1, "udp", 5004)])):
        with NetworkSpace(PHONE) as phone, NetworkSpace(SERVER) as server:
            radio = bench_for(20.0, 5.0)                              # 20 Mbit/s down, 5 up
            radio.scheduler = "qos"
            with Emulation(radio, [phone.port], server.port, filters) as e:
                p = server.popen(program(SERVE), stdout=subprocess.PIPE, text=True)
                p.stdout.readline()
                server.popen(program(TALK))
                load = phone.popen(program(FETCH, str(20_000_000)), stdout=subprocess.DEVNULL)
                time.sleep(0.5)
                a, b = map(float, phone.run(program(LISTEN), capture_output=True, text=True).stdout.split())
                p.stdout.close()
        print(f"{name}: a packet of the call takes {a:.0f} ms (95 %: {b:.0f} ms)")

# 4. On the move
# The phone goes from one cell to the next while the programs talk: the
# interruption that they see is the one of the handover.
if linux:
    T = 700
    level = np.stack([np.linspace(-80, -115, T), np.linspace(-115, -80, T)], 1)
    drive = DriveTest([NrCell(pci=1), NrCell(pci=2, identity=17)], duration=T / 100, traces=[RadioTrace(level)])
    with NetworkSpace(PHONE) as phone, NetworkSpace(SERVER) as server:
        with Emulation(drive, [phone.port], server.port) as e:
            server.popen(program(TALK.replace("150", "300").replace("0.02", "0.01")))
            time.sleep(1.0)
            code = LISTEN.replace("150", "300").replace("print(late[len(late) // 2], late[int(0.95 * len(late))])",
                                                        "print(late[len(late) // 2], late[-1])")
            time.sleep(1.0)
            a, b = map(float, phone.run(program(code), capture_output=True, text=True).stdout.split())
            e.join()
    gap = 1e3 * e.result.moves()[0].interruption
    print(f"handover of {gap:.0f} ms: of the packets sent every 10 ms half take less than {a:.1f} ms, the slowest {b:.0f} ms")

# 5. A browser behind a proxy
# A proxy needs no rights and no Linux. Here a small web site on this computer
# takes the place of the Internet; leave out the two lines with "reach" and
# "resolve" and the phone sees the real one.
PAGE = bytes(400_000)


class Site(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(PAGE)))
        self.end_headers()
        self.wfile.write(PAGE)

    def log_message(self, *a):
        pass


site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
threading.Thread(target=site.serve_forever, daemon=True).start()
for down in (5.0, 40.0):
    proxy = Proxy(0)
    proxy.resolve = lambda name: "192.0.2.7"
    proxy.reach = lambda target: socket.create_connection(site.server_address)
    with Emulation(bench_for(down, down / 5), proxy.phones, proxy.server) as e:
        way = urllib.request.ProxyHandler({"http": "http://%s:%d" % proxy.addresses[0]})
        t = time.perf_counter()
        with urllib.request.build_opener(way).open("http://www.example/") as r:
            r.read()
        print(f"400 kB over a cell with {down:.0f} Mbit/s: {time.perf_counter() - t:.2f} s")
site.shutdown()

# 6. A controller in another program
# The base station opens a real connection to the controller, which measures
# and sets the shares of the slices ten times a second.
work = [Slice(1, i) for i in (1, 2, 3)]
volume = "DRB.MacSduTransmittedVolumeDL"
seen = Monitor({volume: [Label(slice=s) for s in work]}, every=0.25)
with RicServer([seen, SliceAssurance(dict(zip(work, (6e6, 3e6, 1e6))))], ("127.0.0.1", 0)) as controller:
    radio = ProtocolBench(apps=[Download(user=u, qos=(9, work[u])) for u in range(3)], n_users=3, duration=4.0, rbgs=16,
                          rbg_prbs=4, dl_bits=500.0, ric=RemoteRic(controller.address))
    Emulation(radio).run()
rates = [float(np.mean(seen.series(volume, slice=s)[1][6:])) / 0.25 / 1e3 for s in work]
print("promised 6, 3 and 1 Mbit/s, measured", " ".join(f"{x:.1f}" for x in rates),
      f"with {radio.ric.messages['from']} messages from the controller")
