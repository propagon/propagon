"""propagon.hil: a phone in a ring of probe antennas (TS 38.151), and the command line."""
import numpy as np
import pytest

from propagon import AntennaArray
from propagon.hil import Chamber, ChannelEmulator
from propagon.hil.__main__ import main


@pytest.mark.parametrize("model, frequency", [("UMi", 617e6), ("UMi", 3.6e9), ("UMa", 836.5e6), ("UMa", 5.5e9)])
def test_within_the_limits_of_3gpp(model, frequency):
    checks = Chamber(model, frequency, rng=1).check()
    assert len(checks) >= 4 and all(c.passed for c in checks), "\n".join(map(str, checks))


def test_measured_fading_is_within_the_limits_too():
    assert all(c.passed for c in Chamber("UMi", 3.6e9, rng=2).check(snapshots=1000))


def test_too_few_probes_fail():
    """A ring of 16 is needed at 3.6 GHz; with 6 the waves do not fit together across a phone."""
    c = Chamber("UMi", 3.6e9, probes=6, rng=1)
    assert not all(x.passed for x in c.check())


def test_a_phone_receives_the_sum_of_the_probes():
    c = Chamber("UMi", 3.6e9, rng=3)
    probes, phone = c.source(), c.source(AntennaArray(1, 2))
    assert probes.at(0.0).shape[:2] == (32, 2) and phone.at(0.0).shape[:2] == (2, 2)
    t = np.linspace(0, 40, 800)
    p = np.mean([np.abs(phone.at(v).sum(-1)) ** 2 for v in t])
    model = c.source(AntennaArray(1, 2), chamber=False)
    m = np.mean([np.abs(model.at(v).sum(-1)) ** 2 for v in t])
    assert abs(10 * np.log10(p / m)) < 1.5
    e = ChannelEmulator(phone, 7.68e6, rng=1)
    assert e.process(np.ones((2, 100), np.complex64)).shape == (2, 100)


def test_wrong_models_are_refused():
    with pytest.raises(ValueError):
        Chamber("RMa")


# -- command line ----------------------------------------------------------

def test_command_line(tmp_path, capsys):
    assert main(["chamber", "UMi", "3600"]) == 0
    assert "spatial correlation" in capsys.readouterr().out
    assert main(["speed", "--rate", "7.68", "--antennas", "1x1"]) == 0
    assert "times real time" in capsys.readouterr().out
    assert main(["waveform", "list"]) == 0
    assert "NR-FR1-TM3.1" in capsys.readouterr().out.split()
    file = str(tmp_path / "tm.wv")
    assert main(["waveform", "NR-FR1-TM1.1", file, "--bandwidth", "5", "--scs", "15"]) == 0
    assert main(["quality", "NR-FR1-TM1.1", file, "--bandwidth", "5", "--scs", "15"]) == 0
    assert main(["bridge", "rfsim", "--port", "0", "--rate", "7.68", "--seconds", "0.1"]) == 0
    with pytest.raises(SystemExit):
        main(["waveform", "NR-FR1-TM1.1"])
