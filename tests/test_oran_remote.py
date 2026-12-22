"""A controller at the other end of a real connection."""
import socket
import time

import numpy as np
import pytest

from propagon.oran import Label, Monitor, RemoteRic, RicServer, SliceAssurance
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
    assert e.radio.ric.messages["to"] > 20 and e.radio.ric.messages["from"] > 4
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
        e.run(0.5)
        assert e.radio.ric.messages["from"] >= 1
