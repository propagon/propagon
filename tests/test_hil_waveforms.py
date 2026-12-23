"""propagon.hil: the test models and reference channels of 3GPP, and the measurement of a received one."""
import numpy as np
import pytest

from propagon.hil import load_iq
from propagon.hil import testmodels as tm
from propagon.link import measure_evm


def test_all_of_them_are_there():
    names = list(tm.test_models())
    assert len(names) == 15 and "NR-FR1-TM3.1a" in names and "NR-FR2-TM2" in names
    assert len(tm.reference_channels()) == 141
    with pytest.raises(ValueError):
        tm.test_model("NR-FR1-TM9.9")


def test_pn23():
    """x^23 + x^18 + 1 of ITU-T O.150."""
    b = tm.pn23(3000).astype(int)
    assert np.array_equal(b[23:] ^ b[5:-18], b[:-23]) or np.array_equal(b[23:], b[:-23] ^ b[5:-18])
    assert np.array_equal(tm.pn23(100, start=700), tm.pn23(3000)[700:800]) and 0.4 < b.mean() < 0.6


@pytest.mark.parametrize("name, scheme, limit", [("NR-FR1-TM1.1", "qpsk", 17.5), ("NR-FR1-TM3.2", "16qam", 12.5),
                                                 ("NR-FR1-TM3.1", "64qam", 8.0), ("NR-FR1-TM3.1a", "256qam", 3.5),
                                                 ("NR-FR2-TM3.1", "64qam", 8.0)])
def test_a_clean_test_model_has_no_error(name, scheme, limit):
    w = tm.test_model(name, *((5, 15) if "FR1" in name else (50, 60)), duplex="TDD")
    x = w.waveform()
    assert x.shape[1] == round(w.duration * w.sample_rate)
    q = tm.measure(x[0], w, loop=True)
    assert q.passed and q.evm[scheme] < 0.01
    assert q.limits[scheme] == pytest.approx(limit + (1.0 if limit < 17 else 1.0), abs=0.6)
    assert abs(q.frequency_error) < 1


def test_noise_frequency_clock_and_delay_are_found():
    w = tm.test_model("NR-FR1-TM3.1", 5, 15, duplex="FDD")
    x = w.waveform()[0]
    fs, n = w.sample_rate, x.size
    used = np.abs(w.grid[0]) ** 2
    share = w.carrier.n_rb * 12 / w.carrier.nfft                      # of the band that carries signal
    rng = np.random.default_rng(2)
    noise = 0.03 * np.sqrt(np.mean(np.abs(x) ** 2) / share / (used.mean() / used[used > 0].mean()) / 2)
    y = np.roll(x, 1234) * np.exp(2j * np.pi * 321.0 * np.arange(n) / fs) + noise * (rng.normal(size=(n, 2)) @ [1, 1j])
    q = tm.measure(0.2 * y, w, loop=True)
    assert abs(q.evm["64qam"] - 3.0) < 0.15 and abs(q.frequency_error - 321) < 3 and q.delay == 1234
    assert abs(q.clock_error) < 0.5 and q.passed
    q = tm.measure(y + 0.2 * np.sqrt(np.mean(np.abs(x) ** 2)) * (rng.normal(size=(n, 2)) @ [1, 1j]), w, loop=True)
    assert not q.passed


def test_same_evm_as_propagon_link():
    """Propagon Link has code of its own for it, written after TS 38.104 Annex B."""
    w = tm.reference_channel("G-FR1-A5-8", 5, duplex="FDD")
    x = w.waveform()[0]
    rng = np.random.default_rng(3)
    y = x + 0.04 * np.sqrt(np.mean(np.abs(x) ** 2) / 2) * (rng.normal(size=(x.size, 2)) @ [1, 1j])
    a = tm.measure(y, w, loop=True).evm["64qam"]
    b = measure_evm(y, w.carrier, w.channel.grid(0), w.grid[0]).evm
    assert a == pytest.approx(b, rel=0.005) and 2 < a < 4


def test_recordings_that_begin_anywhere():
    w = tm.test_model("NR-FR1-TM3.1", 5, 15, duplex="TDD")
    x = w.waveform()[0]
    for turns, begin in ((1, 0), (1, 40000), (3, 90001)):
        y = np.tile(x, turns + 1)[begin:begin + int(turns * 0.9 * x.size)] if turns > 1 else np.roll(x, begin)
        assert tm.measure(y, w, loop=True).evm["64qam"] < 0.01
    with pytest.raises(ValueError, match="shorter"):
        tm.measure(x[:5000], w)


def test_reference_channels_can_be_decoded():
    w = tm.reference_channel("G-FR1-A1-5", duplex="FDD")
    n = w.channel.slot_samples
    x = w.waveform()[:, :2 * n]
    rng = np.random.default_rng(4)
    y = x + 0.3 * np.sqrt(np.mean(np.abs(x) ** 2) / 2) * (rng.normal(size=(1, 2 * n, 2)) @ [1, 1j])
    for s in (0, 1):
        got = w.channel.decode(y[:, s * n:(s + 1) * n], s)
        assert got.ok and np.array_equal(got.bits, w.blocks[s])


def test_block_sizes_follow_from_the_tables():
    """The payload that TS 38.104 prints is what TS 38.214 gives for the modulation, the rate and the size."""
    import re
    done = 0
    for name, text in tm.reference_channels().items():
        m = re.search(r"TBS (\d+)", text)
        if not (m and name.startswith("G-FR1-A") and done < 12):
            continue
        assert tm.reference_channel(name, duplex="FDD").channel.tbs == int(m[1]), text
        done += 1
    assert done == 12


def test_to_a_file_and_back(tmp_path):
    w = tm.test_model("NR-FR1-TM2", 5, 15)
    w.save(tmp_path / "tm2.wv")
    rec = load_iq(tmp_path / "tm2.wv")
    q = tm.measure(rec.samples[0], w, loop=True)
    assert rec.sample_rate == w.sample_rate and max(q.evm.values()) < 0.3
