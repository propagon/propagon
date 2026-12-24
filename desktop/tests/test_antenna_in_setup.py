"""Antenna files move with a saved setup."""
from propagon_desktop import engine


def test_path_is_kept_relative(tmp_path):
    msi = tmp_path / "antennas" / "panel.msi"
    msi.parent.mkdir()
    rows = "\n".join(f"{a} {0 if a < 30 or a > 330 else 20}" for a in range(360))
    msi.write_text(f"NAME Panel\nGAIN 10 dBi\nHORIZONTAL 360\n{rows}\nVERTICAL 360\n{rows}\n")
    assert engine.antenna_file(msi)["gain"] == 10
    setup = {"simulation": {"model": "coverage"}, "transmitters": [{"position": [0, 0, 10], "antenna": "file", "pattern": str(msi)}],
             "receivers": {"grid": {"x": [0, 9, 3], "y": [0, 9, 3]}}}
    engine.save_setup(setup, tmp_path / "a.toml")
    assert 'pattern = "antennas/panel.msi"' in (tmp_path / "a.toml").read_text()
    assert engine.open_setup(tmp_path / "a.toml")["transmitters"][0]["pattern"] == str(msi)
