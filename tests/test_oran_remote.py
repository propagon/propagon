"""A controller at the other end of a real connection."""
import random
import socket
import struct
import time

import numpy as np
import pytest

from propagon.oran import (Label, LoadBalancer, Monitor, RemoteRic, Ric, RicServer, SliceAssurance, e2ap_decode,
                           e2ap_encode)
from propagon.oran.remote import _socket
from propagon.stack import Download, Emulation, ProtocolBench, Slice

S = [Slice(1, i) for i in (1, 2, 3)]
VOLUME = "DRB.MacSduTransmittedVolumeDL"


def transports():
    out = ["tcp"]
    try:
        _socket("sctp").close()
        out.append("sctp")
    except OSError:
        pass
    return out


def network(address, transport="tcp", duration=60.0):
    """Three phones that together want more than the cell has."""
    return ProtocolBench(apps=[Download(user=u, qos=(9, S[u])) for u in range(3)], n_users=3, duration=duration, rbgs=16,
                         rbg_prbs=4, dl_bits=500.0, ric=RemoteRic(address, transport))


def run_until(e, seen):
    """Run an emulation until ``seen()``, however slow this computer is."""
    def look():
        if seen():
            e.stop()
        else:
            e.at(e.now + 0.02, look)
    e.at(0.0, look)
    e.run(20.0)
    assert seen()


@pytest.mark.parametrize("transport", transports())
def test_a_loop_through_the_network(transport):
    mon = Monitor({VOLUME: [Label(slice=s) for s in S]}, every=0.25)
    goals = dict(zip(S, (6e6, 3e6, 1e6)))
    with RicServer([mon, SliceAssurance(goals)], ("127.0.0.1", 0), transport=transport) as ric:
        e = Emulation(network(ric.address, transport))
        e.run(3.0)
        end = time.monotonic() + 5.0
        while ric.nodes and time.monotonic() < end:                   # the connection has ended with the emulation
            time.sleep(0.01)
        assert not ric.nodes
    # from the controller: the answer to the set-up, two subscriptions and every change of the shares; one change is enough if it fits at once
    assert e.radio.ric.messages["to"] > 20 and e.radio.ric.messages["from"] >= 4
    done = [a for a in ric.actions if a.outcome == "done"]
    assert done and done[0].kind == "shares" and all(a.finished - a.time < 1.0 for a in done)
    rate = []
    for s in S:
        t, v = mon.series(VOLUME, slice=s)
        assert len(v) >= 6
        rate.append(float(np.mean(v[4:])) / 0.25 / 1e3)
    assert rate[0] > 1.5 * rate[1] > 1.5 * rate[2] > 0                # equal parts without the controller


def test_the_controller_goes_away():
    ric = RicServer([], ("127.0.0.1", 0))
    with ric:
        e = Emulation(network(ric.address))
        e.at(0.3, ric.stop)
        r = e.run(1.0)
    assert e.radio.ric.sockets == [] and not next(iter(e.radio.ric.nodes.values())).ready
    assert r.apps["download"].received > 100_000


def test_nobody_there():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        address = s.getsockname()
    with pytest.raises(OSError, match="no controller"):
        Emulation(network(address))
    with pytest.raises(ValueError):
        RemoteRic(address, transport="pigeon")


def test_nonsense_on_the_line():
    with RicServer([], ("127.0.0.1", 0)) as ric:
        for data in (b"GET / HTTP/1.1\r\n\r\n", b"\0\0\0\5hello", b""):
            with socket.create_connection(ric.address, timeout=5) as s:
                s.sendall(data)
                time.sleep(0.05)
        e = Emulation(network(ric.address))                           # it still works
        run_until(e, lambda: e.radio.ric.messages["from"])


# ---------------------------------------------------------------------- other people's messages
def monitor():
    return Monitor({VOLUME: [Label(slice=s) for s in S]}, every=0.05)


def talk():
    """What a base station says to its controller, and the other way."""
    c = Ric([monitor(), SliceAssurance(dict(zip(S, (6e6, 3e6, 1e6))))])
    ProtocolBench(apps=[Download(user=u, qos=(9, S[u])) for u in range(3)], n_users=3, duration=0.6, rbgs=16,
                  rbg_prbs=4, dl_bits=500.0, ric=c).run()
    return [[x.data for x in c.log if x.up == up] for up in (True, False)]


def frame(message):
    return struct.pack(">I", len(message)) + message


def changed(rows, n):
    """Messages of which up to three bits have changed."""
    rng, out = random.Random(1), []
    for _ in range(n):
        m = bytearray(rng.choice(rows))
        for _ in range(rng.randint(1, 3)):
            m[rng.randrange(len(m))] ^= 1 << rng.randrange(8)
        out.append(frame(bytes(m)))
    return b"".join(out)


def answer(s):
    """The next message on a connection, None: it was closed."""
    def read(n):
        data = b""
        while len(data) < n and (x := s.recv(n - len(data))):
            data += x
        return data
    head = read(4)
    return e2ap_decode(read(int.from_bytes(head, "big"))) if head else None


def test_broken_messages_from_a_base_station():
    with RicServer([monitor(), SliceAssurance({S[0]: 1e6})], ("127.0.0.1", 0)) as ric:
        with socket.create_connection(ric.address, timeout=10) as s:
            up, _ = talk()
            s.sendall(frame(up[0]) + changed(up, 400) + frame(up[0]))
            wanted = {"E2setupResponse", "ErrorIndication", "RICsubscriptionRequest"}
            while wanted or ric.strange <= 100:                       # in any order, one answer to each
                wanted.discard(answer(s).name)
        e = Emulation(network(ric.address))                           # it still works
        run_until(e, lambda: e.radio.ric.messages["from"])


def test_broken_messages_from_a_controller():
    _, down = talk()
    with socket.create_server(("127.0.0.1", 0)) as listener:
        e = Emulation(network(listener.getsockname()))
        s, _ = listener.accept()
        with s:
            s.sendall(frame(down[0]) + changed(down, 400))
            r = e.run(1.0)
    assert e.radio.ric.messages["from"] == 401 < e.radio.ric.messages["to"] + 400
    assert r.apps["download"].received > 100_000


def test_a_base_station_that_starts_again():
    hello = frame(talk()[0][0])
    with RicServer([monitor()], ("127.0.0.1", 0)) as ric:
        a, b = (socket.create_connection(ric.address, timeout=10) for _ in range(2))
        with a, b:
            for s in (a, a, b, b):                                    # its first connection gets lost in between
                s.sendall(hello)
                while answer(s).name != "E2setupResponse":
                    pass
            while answer(a) is not None:
                pass
        assert len(ric.nodes) <= 1


def test_base_stations_of_other_makers():
    m = e2ap_decode(talk()[0][0])
    lte = {"eNB": {"global-eNB-ID": {"pLMN-Identity": b"\0\xf1\x10", "eNB-ID": {"macro-eNB-ID": f"{1:020b}"}}}}
    other = [{"ranFunctionID": 7, "ranFunctionDefinition": b"?", "ranFunctionRevision": 1, "ranFunctionOID": "1.2.3"}]
    cases = ({"GlobalE2node-ID": lte}, "E2setupFailure"), ({"RANfunctionsAdded": other}, "E2setupResponse")
    with RicServer([LoadBalancer(), monitor()], ("127.0.0.1", 0)) as ric:
        for change, name in cases:
            with socket.create_connection(ric.address, timeout=10) as s:
                s.sendall(frame(e2ap_encode(m.name, {**m.elements, **change})))
                assert answer(s).name == name
                time.sleep(0.05)
                assert len(ric.nodes) == (name == "E2setupResponse")
