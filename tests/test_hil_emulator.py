"""propagon.hil: channels for a stream of samples."""
from types import SimpleNamespace

import numpy as np
import pytest

from propagon.hil import ChannelEmulator, FadingSource, PlaybackSource, StaticSource, native
from propagon.link import apply_channel_time

FS = 7.68e6


def signal(n, n_tx=1, rng=1, band=0.6):
    """Noise that fills a part of the band, as OFDM does."""
    x = np.random.default_rng(rng).normal(size=(2, n_tx, n))
    s = np.fft.fft(x[0] + 1j * x[1])
    s[:, np.abs(np.fft.fftfreq(n)) > band / 2] = 0
    x = np.fft.ifft(s)
    return (x / np.sqrt(np.mean(np.abs(x) ** 2))).astype(np.complex64)


def error_db(y, ref):
    return 10 * np.log10((np.mean(np.abs(y - ref) ** 2) + 1e-30) / np.mean(np.abs(ref) ** 2))


def engines():
    return ["fft", "fir"] if native.compiler() else ["fft"]


@pytest.mark.parametrize("engine", engines())
def test_a_path_is_delayed_and_turned(engine):
    x = signal(20000)
    e = ChannelEmulator(StaticSource([0.5j], [3 / FS]), FS, engine=engine)
    y = e.process(x)
    late = e.latency + 3
    assert error_db(y[:, late:], 0.5j * x[:, :-late]) < -60
    assert np.abs(y[:, :late - e.guard]).max() < 1e-6


@pytest.mark.parametrize("engine", engines())
def test_same_as_the_channel_of_propagon(engine):
    """Two antennas on each side, paths between the samples, 300 Hz."""
    rng = np.random.default_rng(3)
    t = np.arange(41) * 1e-4
    delays = np.array([0.0, 81e-9, 333e-9])
    a = (rng.normal(size=(2, 2, 3)) + 1j * rng.normal(size=(2, 2, 3))) / 2
    fd = rng.uniform(-300, 300, 3)
    h = a * np.exp(2j * np.pi * fd * t[:, None, None, None])
    ch = SimpleNamespace(coeff=h, delays=np.tile(delays, (t.size, 1)), times=t)
    x = signal(int(t[-1] * FS), 2)
    e = ChannelEmulator(PlaybackSource(ch, normalize=False), FS, engine=engine)
    y = e.process(x)[:, e.latency:]
    ref = apply_channel_time(x, ch, FS)[..., :y.shape[1]]
    assert error_db(y[:, 200:-200], ref[:, 200:-200]) < -50


@pytest.mark.parametrize("doppler", [5.0, 200.0])
@pytest.mark.parametrize("engine", engines())
def test_the_cuts_of_the_stream_do_not_matter(engine, doppler):
    x = signal(30000, 2)
    src = FadingSource("B", doppler, 2, 2, 300e-9, rng=4)
    whole = ChannelEmulator(src, FS, engine=engine).process(x)
    e = ChannelEmulator(src, FS, engine=engine, workers=2)
    cuts = [0, 1, 700, 701, 9000, 9017, 25000, 30000]
    parts = np.concatenate([e.process(x[:, a:b]) for a, b in zip(cuts, cuts[1:])], axis=1)
    assert error_db(parts, whole) < -110
    assert e.sample == 30000
    again = e.process(x[:, 9000:9100], at=9000 + 30000)                 # silence in between
    assert np.abs(again[:, 90:]).max() > 0.01 and e.sample == 39100


@pytest.mark.skipif(native.compiler() is None, reason="no C compiler")
@pytest.mark.parametrize("doppler", [5.0, 500.0])
def test_both_engines_give_the_same_samples(doppler):
    x = signal(16000, 2)
    src = FadingSource("C", doppler, 4, 2, 100e-9, rng=5)
    a, b = (ChannelEmulator(src, FS, engine=k).process(x) for k in ("fir", "fft"))
    assert error_db(a, b) < -70


def test_without_a_compiler(monkeypatch):
    monkeypatch.setenv("PROPAGON_NATIVE", "0")
    native.load.cache_clear()
    try:
        assert native.load("emulate") is None
        assert ChannelEmulator("A", FS).engine == "fft"
        with pytest.raises(RuntimeError):
            ChannelEmulator("A", FS, engine="fir")
    finally:
        monkeypatch.undo()
        native.load.cache_clear()


def test_power_noise_and_gain():
    x = signal(200000)
    e = ChannelEmulator(None, FS, gain_db=-20.0, rng=1)
    y = e.process(x)
    assert abs(10 * np.log10(np.mean(np.abs(y[:, 100:]) ** 2)) + 20) < 0.05
    for fast in (True, False):
        e = ChannelEmulator(None, FS, noise_power=0.01, fast_noise=fast, rng=1)
        w = e.process(np.zeros((1, 200000), np.complex64))
        assert abs(np.mean(np.abs(w) ** 2) - 0.01) < 2e-4
        assert abs(np.mean(w[0, 1:] * w[0, :-1].conj())) < 2e-4       # white


def test_frequency_offset():
    x = np.ones((1, 40000), np.complex64)
    y = ChannelEmulator(None, FS, cfo=1500.0).process(x)[0, 100:]
    f = np.angle(np.mean(y[1000:] * y[:-1000].conj())) / (2 * np.pi * 1000 / FS)
    assert abs(f - 1500) < 0.5


def test_fading_has_the_statistics_of_the_profile():
    s = FadingSource("A", 100.0, 1, 1, 100e-9, rng=6)
    t = np.arange(4000) * 1e-3
    h = np.stack([s.at(v) for v in t])[:, 0, 0]
    p = np.mean(np.abs(h) ** 2, 0)
    assert abs(p.sum() - 1) < 0.15
    d = s.delays
    spread = np.sqrt((p * d ** 2).sum() / p.sum() - ((p * d).sum() / p.sum()) ** 2)
    assert abs(spread - 100e-9) < 15e-9
    lag = np.mean(h[2:, :3] * h[:-2, :3].conj()) / np.mean(np.abs(h[:, :3]) ** 2)
    assert abs(lag - 0.6425) < 0.12                                   # J0(2 pi 100 Hz 2 ms)


def test_change_the_channel_while_it_runs():
    e = ChannelEmulator(StaticSource(1.0), FS)
    x = np.ones((1, 40000), np.complex64)
    e.process(x)
    e.set_channel(StaticSource(0.25j))
    y = e.process(x)
    assert np.allclose(y[0, -100:], 0.25j, atol=1e-3)
    assert np.abs(np.diff(y[0])).max() < 0.01                         # it fades, it does not jump
    with pytest.raises(ValueError):
        e.set_channel(StaticSource(np.ones((2, 1, 1))))
    with pytest.raises(ValueError):
        e.set_channel(StaticSource([1.0, 1.0], [0.0, 1e-3]))


def test_speed_is_measured():
    e = ChannelEmulator("A", FS)
    assert e.speed == float("inf")
    e.process(signal(8192))
    assert 0 < e.speed < 1e6
