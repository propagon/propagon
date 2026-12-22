"""propagon.hil: radios, recordings, the real-time box and measurements over the air. No real radio is needed."""
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from propagon.hil import (ChannelEmulator, EmulatorBox, FadingSource, FileRadio, LiveRadio, LoopbackRadio, SoapyRadio,
                          Sounder, StaticSource, ZmqRadio, find_radios, load_iq, save_iq, save_taps, speed_test)
from propagon.realtime import VirtualClock

FS = 7.68e6


def noise(n, rows=1, rng=1, level=0.1):
    x = np.random.default_rng(rng).normal(size=(2, rows, n)) * level / np.sqrt(2)
    return (x[0] + 1j * x[1]).astype(np.complex64)


# -- recordings -----------------------------------------------------------

@pytest.mark.parametrize("name", ["a.wv", "a.sigmf-meta", "a.cf32", "a.cs16", "a.wiq", "a.npz"])
def test_recordings_come_back(tmp_path, name):
    x = noise(5000, 1)
    path = save_iq(tmp_path / name, x, FS, 3.5e9)
    rec = load_iq(path, None if name[2:] in ("wv", "sigmf-meta", "npz") else FS)
    assert rec.sample_rate == FS and rec.samples.shape == (1, 5000)
    a = np.vdot(rec.samples, x) / np.vdot(rec.samples, rec.samples)    # some formats scale to full range
    assert abs(a.imag) < 1e-4 and np.abs(a.real * rec.samples - x).max() < 2e-4
    assert rec.duration == pytest.approx(5000 / FS)


def test_tap_tables(tmp_path):
    src = FadingSource("A", 50.0, 2, 1, 100e-9, rng=1)
    t = np.arange(4) * 1e-3
    text = save_taps(tmp_path / "t.csv", src, t).read_text().splitlines()
    assert text[1] == "time_s,rx,tx,path,delay_ns,real,imag"
    rows = np.array([[float(v) for v in line.split(",")] for line in text[2:]])
    assert len(rows) == 4 * 2 * 1 * src.delays.size
    h = np.stack([src.at(v) for v in t])
    assert np.allclose(rows[:, 5] + 1j * rows[:, 6], h.ravel(), atol=1e-6)
    with np.load(save_taps(tmp_path / "t.npz", src, t)) as z:
        assert np.array_equal(z["coeff"], h) and np.array_equal(z["times"], t)


# -- software radios --------------------------------------------------------

def test_loopback_radio():
    x = noise(3000)
    with LoopbackRadio(StaticSource(0.5), FS, delay=40) as r:
        r.transmit(x, at=1000)
        y, first = r.receive(6000)
        k = 1000 + 40 + r.emulator.latency
        assert first == 0 and r.now() == 6000
        assert np.allclose(y[0, k:k + 3000], 0.5 * x[0], atol=1e-5)
        with pytest.raises(ValueError, match="too late"):
            r.transmit(x, at=5000)
        with pytest.raises(ValueError, match="antennas"):
            r.transmit(noise(10, 2))
        assert r.transmit(x) == 6000 and r.transmit(x) == 9000           # one after the other
        assert r.receive(10, at=8000)[1] == 8000


def test_file_radio(tmp_path):
    x = noise(1000)
    path = save_iq(tmp_path / "in.sigmf-meta", x, FS)
    with FileRadio(path, tmp_path / "out.npz") as r:
        assert r.sample_rate == FS
        a, i = r.receive(600)
        b, j = r.receive(600)
        assert (i, j) == (0, 600) and np.allclose(b[0, 400:], 0)
        assert np.allclose(np.r_[a[0], b[0, :400]], x[0], atol=2e-5)
        r.transmit(a)
        r.transmit(a, at=700)
        with pytest.raises(ValueError):
            r.transmit(a, at=0)
    sent = load_iq(tmp_path / "out.npz").samples
    assert sent.shape == (1, 1300) and np.allclose(sent[0, 700:], a[0], atol=2e-5) and not sent[0, 600:700].any()
    r = FileRadio(x, sample_rate=FS, repeat=True)
    assert np.array_equal(r.receive(2500)[0][0, 2000:], x[0, :500])
    with pytest.raises(ValueError, match="sample rate"):
        FileRadio(x)


def test_zmq_radios_talk():
    pytest.importorskip("zmq")
    import threading
    x = noise(5000, 2)
    with ZmqRadio(["tcp://127.0.0.1:29411", "tcp://127.0.0.1:29412"], (), FS, 5) as a, \
            ZmqRadio((), ["tcp://127.0.0.1:29411", "tcp://127.0.0.1:29412"], FS, 5) as b:
        t = threading.Thread(target=lambda: [a.transmit(x[:, :2000]), a.transmit(x[:, 2500:], at=2500)], daemon=True)
        t.start()
        y, first = b.receive(1500)
        z, second = b.receive(3500)
        t.join(5)
    assert (first, second) == (0, 1500)
    y = np.concatenate([y, z], axis=1)
    assert np.array_equal(y[:, :2000], x[:, :2000]) and not y[:, 2000:2500].any()
    assert np.array_equal(y[:, 2500:], x[:, 2500:])


# -- hardware, with a stand-in for its driver -------------------------------

class Device:
    """What SoapySDR would give: samples in small pieces with time stamps, a cable from its output to its input."""
    made: list = []

    def __init__(self, args):
        self.args, self.set, self.time, self.bursts, self.holes = args, {}, 1000, [], {4000}
        Device.made.append(self)

    @staticmethod
    def enumerate():
        return ({"driver": "standin", "label": "a stand-in"},)

    def __getattr__(self, name):
        if name.startswith("set") and name != "setupStream":
            return lambda *a: self.set.__setitem__(name, a)
        raise AttributeError(name)

    def getSampleRate(self, way, c):
        return FS

    def getFrequency(self, way, c):
        return 3.5e9

    def getHardwareTime(self):
        return round(self.time * 1e9 / FS)

    def setupStream(self, way, kind, channels):
        assert kind == "CF32"
        return SimpleNamespace(way=way, channels=channels, open=True)

    def activateStream(self, s, flags=0, ns=0):
        if flags:
            self.time = round(ns * FS / 1e9)

    def getStreamMTU(self, s):
        return 700

    def readStream(self, s, buffs, n, flags=0, timeNs=0, timeoutUs=0):
        assert s.way == 1 and len(buffs) == len(s.channels) and buffs[0].dtype == np.complex64
        if self.holes and self.time >= min(self.holes):
            self.holes.remove(min(self.holes))
            self.time += 333
            return SimpleNamespace(ret=-4, flags=0, timeNs=0)
        n, at = min(n, 256), self.time
        for row in buffs:
            row[:n] = 0
            for a, x in self.bursts:
                i, j = max(a, at), min(a + x.size, at + n)
                if i < j:
                    row[i - at:j - at] += x[i - a:j - a]
        self.time += n
        return SimpleNamespace(ret=n, flags=4, timeNs=round(at * 1e9 / FS))

    def writeStream(self, s, buffs, n, flags=0, timeNs=0, timeoutUs=0):
        assert s.way == 0 and n <= 700 and buffs[0].size == n
        if flags & 4:
            self.next = round(timeNs * FS / 1e9)
        m = min(n, 500)
        self.bursts.append((self.next, buffs[0][:m].copy()))
        self.next += m
        self.ended = bool(flags & 2) and m == n
        return SimpleNamespace(ret=m, flags=0, timeNs=0)

    def deactivateStream(self, s):
        pass

    def closeStream(self, s):
        s.open = False


@pytest.fixture
def soapy(monkeypatch):
    m = types.ModuleType("SoapySDR")
    m.Device, m.errToStr = Device, lambda e: f"error {e}"
    for name, value in {"TX": 0, "RX": 1, "CF32": "CF32", "HAS_TIME": 4, "END_BURST": 2, "TIMEOUT": -1, "OVERFLOW": -4,
                        "UNDERFLOW": -7}.items():
        setattr(m, "SOAPY_SDR_" + name, value)
    monkeypatch.setitem(sys.modules, "SoapySDR", m)
    Device.made.clear()
    return m


def test_soapy_radio_with_a_stand_in(soapy):
    assert find_radios() == [{"driver": "standin", "label": "a stand-in"}]
    x = noise(1500)
    with SoapyRadio("driver=standin", FS, 3.5e9, tx_gain=5, rx_gain=20, clock="external", time="external") as r:
        d = Device.made[0]
        assert d.set["setClockSource"] == ("external",) and d.set["setFrequency"][-1] == 3.5e9
        assert r.now() == 1000
        assert r.transmit(x, at=2000) == 2000 and d.ended
        y, first = r.receive(2000, at=1900)
        assert first == 1900
        assert np.allclose(y[0, 100:1600], x[0]) and not y[0, :100].any() and not y[0, 1600:].any()
        y, first = r.receive(1000)                                     # samples are lost here
        assert r.overflows == 1 and first > 4000 and y.shape == (1, 1000)
        assert r.receive(100)[1] == first + 1000


def test_soapy_is_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "SoapySDR", None)
    with pytest.raises(ImportError, match="conda"):
        find_radios()


# -- in real time -----------------------------------------------------------

def test_box_in_virtual_time():
    x = noise(60000)
    source = lambda first, n: x[:, np.arange(first, first + n) % x.shape[1]]     # noqa: E731
    radio = LiveRadio(source, FS, clock=VirtualClock(), keep=True)
    e = ChannelEmulator(FadingSource("A", 70.0, 1, 1, 100e-9, rng=2), FS)
    box = EmulatorBox(radio, e, block=2048, delay=8192)
    report = box.run(20 * 2048 / FS)
    assert report.ok and report.blocks == 20 and "to spare" in str(report)
    ref = ChannelEmulator(FadingSource("A", 70.0, 1, 1, 100e-9, rng=2), FS).process(source(0, 20 * 2048))
    assert radio.sent.shape[1] == 20 * 2048 + 8192 and not radio.sent[:, :8192].any()
    assert np.abs(radio.sent[:, 8192:] - ref).max() < 1e-6


def test_a_box_that_is_too_slow_says_so():
    clock = VirtualClock()

    class Slow(ChannelEmulator):
        def process(self, x, at=None):
            clock.spend(5e-3)
            return super().process(x, at)

    report = EmulatorBox(LiveRadio(None, FS, clock=clock), Slow(None, FS), block=2048, delay=8192).run(30 * 2048 / FS)
    assert not report.ok and report.late > 5 and "too late" in str(report)
    with pytest.raises(ValueError, match="delay"):
        EmulatorBox(LiveRadio(None, FS), ChannelEmulator(None, FS), block=2048, delay=2048)
    with pytest.raises(ValueError, match="sample rate"):
        EmulatorBox(LiveRadio(None, FS), ChannelEmulator(None, 2 * FS))


def test_speed_test():
    s = speed_test(FS, ((1, 1), (2, 2)), seconds=0.002)
    assert set(s) == {(1, 1), (2, 2)} and min(s.values()) > 0


# -- measuring a channel ----------------------------------------------------

def test_sounder_finds_the_channel():
    gains, delays = np.array([1.0, 0.5j]), np.array([0.0, 1.0e-6])
    with LoopbackRadio(StaticSource(0.1 * gains, delays), FS, noise_power=1e-9, rng=1) as r:
        s = Sounder(FS, bandwidth=6e6).measure(r, 0.01)
    assert abs(s.gain_db - 10 * np.log10(0.0125)) < 0.1
    assert abs(s.delay_spread() - 0.4e-6) < 0.02e-6
    d, p = s.delay_profile()
    second = np.argmin(np.abs(d - 1e-6))
    assert abs(p[second - 1:second + 2].max() + 6.02) < 0.7 and s.doppler_spread() < 2
    assert s.channel().coeff.shape[1:3] == (1, 1)


def test_sounder_sees_the_doppler_shift_and_the_antennas():
    src = FadingSource("A", 100.0, 2, 2, 100e-9, rng=3)
    with LoopbackRadio(src, FS, rng=1) as r:
        s = Sounder(FS, n_tx=2, bandwidth=6e6).measure(r, 0.4)
    assert s.response.shape[1:3] == (2, 2)
    assert abs(s.doppler_spread() - 70.7) < 12
    c = s.correlation()
    assert c.shape == (2, 2) and abs(c[0, 1]) < 0.4 and abs(c[0, 0] - 1) < 1e-9
