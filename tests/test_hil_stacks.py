"""propagon.hil: channels between the programs of an open 5G stack, played here by a few lines of Python."""
import socket
import threading

import numpy as np
import pytest

from propagon.hil import (ChannelEmulator, DataChannel, FadingSource, Listener, RfsimBridge, StaticSource, ZmqBridge,
                          ZmqRadio)
from propagon.link import Carrier, DMRSConfig, SharedChannel

FS = 7.68e6
CARRIER = Carrier(n_rb=20, scs_khz=15, nfft=512)


def message(x, at):
    """Samples of several antennas as OpenAirInterface's RF simulator sends them."""
    x = np.atleast_2d(x)
    v = np.round(np.ascontiguousarray(x).view(np.float32) * 32768).astype("<i2")
    return RfsimBridge.HEADER.pack(x.shape[1], x.shape[0], at, 0, 0) + bytes(4 * x.shape[0]) + v.tobytes()


def read(s):
    size, antennas, at, *_ = RfsimBridge.HEADER.unpack(RfsimBridge._read(s, RfsimBridge.HEADER.size))
    RfsimBridge._read(s, 4 * antennas)
    v = np.frombuffer(RfsimBridge._read(s, 4 * size * antennas), "<i2").reshape(antennas, 2 * size)
    return (v.astype(np.float32) / 32768).view(np.complex64), at


def noise(n, rows=1, rng=1, level=0.1):
    x = np.random.default_rng(rng).normal(size=(2, rows, n)) * level / np.sqrt(2)
    return (x[0] + 1j * x[1]).astype(np.complex64)


@pytest.fixture
def gnb():
    s = socket.create_server(("127.0.0.1", 0))
    yield s
    s.close()


@pytest.mark.parametrize("antennas", [1, 2])
def test_a_channel_between_two_programs(gnb, antennas):
    """The gNB has one antenna, the UE one or two; the uplink is a cable."""
    gains = np.array([0.5, 0.25j])[:antennas].reshape(antennas, 1, 1)
    heard = []
    down = ChannelEmulator(StaticSource(gains, [0.0]), FS)
    with RfsimBridge(down, None, gnb.getsockname(), ("127.0.0.1", 0), tap=lambda *a: heard.append(a[:2])) as b:
        ue = socket.create_connection(b.listen)
        base, _ = gnb.accept()
        x = noise(3000)
        base.sendall(message(x[:, :1000], 0) + message(x[:, 1000:], 1000))
        parts = [read(ue), read(ue)]
        assert [p[1] for p in parts] == [0, 1000]
        y = np.concatenate([p[0] for p in parts], axis=1)
        k = down.latency
        assert y.shape == (antennas, 3000)
        assert np.abs(y[:, k:] - gains[:, 0] * x[:, :-k]).max() < 1e-4
        up = noise(500, antennas, 2)
        ue.sendall(message(np.zeros((antennas, 1), np.complex64), 77) + message(up, 500))
        z, at = read(base)
        assert z.shape == (antennas, 1) and at == 77                   # tells the time only, and is passed on
        z, at = read(base)
        assert at == 500 and np.abs(z - up).max() < 1e-4
        assert b.stats["down"].samples == 3000 and heard == [("down", 0), ("down", 1000), ("up", 500)]
        ue.close()
        assert b.wait(5)
        base.close()


def test_signals_that_are_too_strong_are_counted(gnb):
    with RfsimBridge(ChannelEmulator(None, FS, gain_db=40), None, gnb.getsockname(), ("127.0.0.1", 0)) as b:
        ue = socket.create_connection(b.listen)
        base, _ = gnb.accept()
        base.sendall(message(noise(2000), 0))
        y, _ = read(ue)
        assert b.stats["down"].clipped > 1000 and abs(y.real).max() <= 1
        ue.close()
        base.close()


def test_an_error_in_the_channel_comes_out(gnb):
    def tap(*_):
        raise ZeroDivisionError("in the tap")
    with RfsimBridge(ChannelEmulator(None, FS), None, gnb.getsockname(), ("127.0.0.1", 0), tap=tap) as b:
        ue = socket.create_connection(b.listen)
        base, _ = gnb.accept()
        base.sendall(message(noise(100), 0))
        with pytest.raises(ZeroDivisionError):
            b.wait(5)
        ue.close()
        base.close()


def test_zmq_bridge():
    pytest.importorskip("zmq")
    at = "tcp://127.0.0.1:"
    down = ChannelEmulator(StaticSource(0.5), FS)
    x, u = noise(4000), noise(4000, rng=2)
    with ZmqRadio(at + "29500", at + "29601", FS, 5) as base, ZmqRadio(at + "29501", at + "29600", FS, 5) as ue, \
            ZmqBridge(down, None, at + "29500", at + "29600", at + "29501", at + "29601", sample_rate=FS, timeout=5):
        jobs = [threading.Thread(target=lambda r=r, s=s: [r.transmit(s[:, a:a + 1000]) for a in range(0, 4000, 1000)],
                                 daemon=True) for r, s in ((base, x), (ue, u))]
        for j in jobs:
            j.start()
        y, _ = ue.receive(3000)
        z, _ = base.receive(3000)
        k = down.latency
        assert np.abs(y[:, k:] - 0.5 * x[:, :3000 - k]).max() < 1e-5
        assert np.array_equal(z, u[:, :3000])


# -- receivers that listen in ----------------------------------------------

def channel(**kw):
    kw = {"start_symbol": 1, "n_symbols": 13, "n_rb": 16, "dmrs": DMRSConfig(additional_position=1), "rnti": 0x1234} | kw
    return DataChannel(CARRIER, SharedChannel(**kw), 13, frequency=3.6e9)


@pytest.mark.parametrize("link", ["downlink", "uplink"])
def test_blocks_survive_a_channel(link):
    pdsch = channel(link=link)
    rng = np.random.default_rng(1)
    e = ChannelEmulator(FadingSource("A", 5.0, 2, 1, 50e-9, rng=1), CARRIER.sample_rate, noise_power=10 ** -5.5, rng=1)
    for slot, rv in ((0, 0), (3, 2)):
        bits = rng.integers(0, 2, pdsch.tbs)
        x = 0.1 * pdsch.waveform(bits, slot, rv)
        y = e.process(np.pad(x, ((0, 0), (0, 100))))[:, e.latency:][:, :x.shape[1]]
        got = pdsch.decode(y, slot)
        assert got.ok and got.rv == rv and np.array_equal(got.bits, bits) and got.snr_db > 15
        assert not pdsch.decode(y, slot + 1, rvs=(rv,), max_iter=2).ok     # another slot is scrambled in another way
    assert not pdsch.decode(1e-3 * noise(x.shape[1], 2), 0, max_iter=2).ok


def test_listener_counts_and_helps():
    """At 40 dB every block is decoded, at -10 dB none; what is decoded reaches the stack like over a cable."""
    pdsch = channel()
    n = pdsch.slot_samples
    x = np.concatenate([0.1 * pdsch.waveform(None, s, rng=s) for s in range(4)], axis=1)
    x[:, 2 * n:3 * n] = 0                                              # nothing is sent in slot 2
    power = np.mean(np.abs(x[:, :n]) ** 2)
    for snr, lost in ((40, 0), (-10, 3)):
        w = noise(4 * n, 2, 5, np.sqrt(power) * 10 ** (-snr / 20))
        y = np.array([[0.8], [0.6j]]) * x + w
        ear = Listener(pdsch, help=True, rng=1)
        out = ear.tap("down")("down", 40 * n, x, y)
        assert (ear.sent, ear.errors, ear.decoded) == (3, lost, 3 - lost) and ear.bler == lost / 3
        assert ear.tap("down")("up", 0, x, y) is None
        if lost:
            assert out is None
            continue
        assert out.shape == y.shape and np.array_equal(out[:, 2 * n:3 * n], y[:, 2 * n:3 * n])
        got = pdsch.decode(out[:, :n], 0)
        assert got.ok and np.array_equal(got.bits, pdsch.decode(x[:, :n], 0).bits) and ear.replaced == 3
        assert 25 < got.snr_db < 40


def test_listener_sees_what_the_stack_has_lost():
    """A block that is sent again with the same bits was lost by the receiver of the stack."""
    pdsch = channel()
    ear, n = Listener(pdsch), pdsch.slot_samples
    a, b = (np.random.default_rng(s).integers(0, 2, pdsch.tbs) for s in (1, 2))
    for slot, (bits, rv) in enumerate(((a, 0), (b, 0), (a, 2), (a, 3))):
        x = 0.1 * pdsch.waveform(bits, slot, rv)
        ear.hear(slot * n, x, x + noise(n, 1, slot, 1e-3))
    assert (ear.sent, ear.first, ear.repeated, ear.errors) == (4, 2, 1, 0)


def test_listener_without_the_truth():
    pdsch = channel()
    x = 0.1 * pdsch.waveform(None, 1, rng=3)
    ear = Listener(pdsch, truth=False)
    n = pdsch.slot_samples
    assert ear.hear(n - 100, None, np.pad(x, ((0, 0), (100, 50))) + noise(n + 150, 1, 4, 1e-4)) is None
    assert (ear.sent, ear.decoded, ear.first) == (1, 1, 1) and ear.blocks[0].slot == 1 and len(ear.blocks[0].data) > 10
