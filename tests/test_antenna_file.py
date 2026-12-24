"""Antenna pattern files of manufacturers (MSI Planet)."""
import pickle

import numpy as np
import pytest

import propagon as pg
from propagon.config import load_config, run_config

A = np.arange(360)


def write(path, h=None, v=None, gain="GAIN 15.85 dBd", **more):
    off = lambda a: (a + 180) % 360 - 180                                                   # noqa: E731
    h = np.minimum(12 * (off(A) / 65) ** 2, 30) if h is None else h
    v = np.minimum(12 * (off(A - 6) / 10) ** 2, 30) if v is None else v                     # looks 6 degrees down
    head = ["NAME Panel 65", "MAKE Somebody", "FREQUENCY 3500", gain, "TILT ELECTRICAL"]
    path.write_text("\n".join([*head, "HORIZONTAL 360", *(f"{a:.1f} {x:.3f}" for a, x in zip(A, h)),
                               "VERTICAL 360", *(f"{a:.1f}\t{x:.3f}" for a, x in zip(A, v))]) + "\n")
    return path


def test_cuts_gain_and_directions(tmp_path):
    h = np.minimum(A / 10.0, 25.0)
    h[0] = 0                                                                                # clockwise: weaker to the right
    f = pg.PatternFile.read(write(tmp_path / "a.msi", h=h))
    assert f.name == "Panel 65" and f.gain_dbi == pytest.approx(18.0) and f.frequency_hz == 3.5e9
    ant = f.array().with_fc(3.5e9)
    assert pg.array_gain_db(ant, 96.0, 0.0) == pytest.approx(18.0, abs=1e-3)                # 6 degrees below the horizon
    assert pg.array_gain_db(ant, 84.0, 0.0) == pytest.approx(18.0 - 12 * 1.2 ** 2, abs=1e-2)
    right, left = pg.array_gain_db(ant, 96.0, -40.0), pg.array_gain_db(ant, 96.0, 40.0)
    assert right > left + 15
    assert pg.array_gain_db(ant, 96.0, 90.0, (90, 0, 0)) == pytest.approx(18.0, abs=1e-3)   # turned to the north
    assert pickle.loads(pickle.dumps(f))(1.0, 1.0) == f(1.0, 1.0)


def test_both_cuts_come_back_and_beamwidths(tmp_path):
    v = np.minimum(12 * (((A + 180) % 360 - 180) / 10) ** 2, 30)
    f = pg.PatternFile.read(write(tmp_path / "a.msi", v=v))
    np.testing.assert_allclose(f.attenuation_db(np.pi / 2, np.deg2rad(-A)), f.horizontal[1], atol=1e-9)
    down = np.arange(-90, 91)
    np.testing.assert_allclose(f.attenuation_db(np.deg2rad(90 + down), 0.0), v[down % 360], atol=1e-9)
    np.testing.assert_allclose(f.attenuation_db(np.deg2rad(90 + down), np.pi), v[(180 - down) % 360], atol=1e-9)
    assert f.beamwidth_deg() == pytest.approx(65, abs=0.5) and f.beamwidth_deg("vertical") == pytest.approx(10, abs=0.5)


@pytest.mark.parametrize("gain, dbi", [("GAIN 10 dBi", 10), ("GAIN 10", 12.15), ("GAIN\t10.0dBd", 12.15)])
def test_gain_units(tmp_path, gain, dbi):
    assert pg.PatternFile.read(write(tmp_path / "a.msi", gain=gain)).gain_dbi == pytest.approx(dbi)


def test_minus_signs_and_bad_files(tmp_path):
    ok = pg.PatternFile.read(write(tmp_path / "a.msi"))
    minus = pg.PatternFile.read(write(tmp_path / "b.msi", h=-ok.horizontal[1], v=-ok.vertical[1]))
    np.testing.assert_allclose(minus.vertical[1], ok.vertical[1])
    (tmp_path / "c.msi").write_text("NAME x\nGAIN 3\n")
    with pytest.raises(ValueError, match="not an MSI antenna file"):
        pg.PatternFile.read(tmp_path / "c.msi")
    with pytest.raises(ValueError, match="mixes"):
        pg.PatternFile.read(write(tmp_path / "d.msi", h=np.where(A > 90, 5.0, -5.0)))


def test_setup_file(tmp_path):
    write(tmp_path / "panel.msi")
    setup = {"simulation": {"model": "coverage", "fc": 3.5e9}, "coverage": {"method": "3gpp"},
             "transmitters": [{"position": [0, 0, 25], "antenna": "file", "pattern": "panel.msi", "azimuth_deg": 90.0}],
             "receivers": {"grid": {"x": [-200, 200, 5], "y": [-200, 200, 5]}}}
    p = run_config(setup, base_dir=str(tmp_path), write=False)["coverage"].best_rx_dbm
    omni = dict(setup, transmitters=[{"position": [0, 0, 25]}])
    gain = p - run_config(omni, base_dir=str(tmp_path), write=False)["coverage"].best_rx_dbm
    assert gain[4, 2] == pytest.approx(18, abs=0.2) and gain[0, 2] == pytest.approx(-12, abs=0.2)     # looks north
    del setup["transmitters"][0]["pattern"]
    with pytest.raises(ValueError, match="needs pattern"):
        load_config(setup)
