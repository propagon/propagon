"""Field measurements next to a coverage map."""
import csv

import numpy as np
import pytest
from propagon_desktop import measured

from propagon.scene import latlon_from_enu

ORIGIN = (41.8685, -87.6244)
X, Y = np.arange(-20.0, 21, 5), np.arange(-10.0, 11, 5)
POWER = np.add.outer(-0.5 * np.abs(Y), -60 - np.abs(X))


def cover(power=POWER):
    return dict(x=X.tolist(), y=Y.tolist(), layers=dict(power=[[None if np.isnan(v) else float(v) for v in r] for r in power]))


def write(path, head, rows, mark=","):
    path.write_text("\n".join([head, *(mark.join(map(str, r)) for r in rows)]), encoding="utf-8")
    return path


def points():
    return [(x, y, POWER[j, i]) for j, y in enumerate(Y) for i, x in enumerate(X)]


@pytest.mark.parametrize("head", ["x,y,rsrp", "East (m),North (m),SS-RSRP (dBm)", "x_m,y_m,rx_power_dbm", "x,y,RSSI_dBm"])
def test_names_of_columns(tmp_path, head):
    m = measured.read(write(tmp_path / "a.csv", head, points()))
    assert m["x"][:2] == [-20, -15] and m["dbm"][0] == POWER[0, 0] and m["skipped"] == 0


def test_latitudes_and_decimal_commas(tmp_path):
    rows = []
    for x, y, v in points():
        lat, lon = latlon_from_enu(x, y, ORIGIN)
        rows.append([str(q).replace(".", ",") for q in (f"{float(lat):.8f}", f"{float(lon):.8f}", v)])
    f = write(tmp_path / "a.csv", "Latitude;Longitude;RSRP", rows, ";")
    m = measured.read(f, ORIGIN)
    assert np.allclose(m["x"], [p[0] for p in points()], atol=0.02) and np.allclose(m["y"], [p[1] for p in points()], atol=0.02)
    with pytest.raises(ValueError, match="no place on Earth"):
        measured.read(f)


def test_known_difference_comes_back(tmp_path):
    m = measured.read(write(tmp_path / "a.csv", "x,y,rsrp", [(x, y, v + 4) for x, y, v in points()]))
    r = measured.compare(m, cover())
    k = dict(r["kpis"])
    assert r["shift"] == 4 and r["cells"] == POWER.size and k["mean difference"] == "\u22124.00 dB" and k["RMS error"] == "4.00 dB" and k["correlation"] == "1.00"
    measured.save(tmp_path / "out.csv", m, r["difference"])
    with open(tmp_path / "out.csv", newline="") as f:
        first = next(csv.DictReader(f))
    assert float(first["simulated_dbm"]) == POWER[0, 0] and float(first["simulated_minus_measured_db"]) == -4


def test_fading_in_a_cell_is_averaged_as_power():
    m = dict(x=[x for x in X for _ in range(2)], y=[0.0] * (2 * len(X)), dbm=[v for p in POWER[2] for v in (p + 10 * np.log10(1.9), p + 10 * np.log10(0.1))])
    assert measured.compare(m, cover())["shift"] == 0


def test_points_that_cannot_be_compared():
    power = POWER.copy()
    power[2, 4] = np.nan
    m = dict(x=[*X, 0.0, 500.0], y=[5.0] * len(X) + [0.0, 0.0], dbm=[-70.0] * (len(X) + 2))
    r = measured.compare(m, cover(power))
    assert r["cells"] == len(X) and r["difference"][-2:] == [None, None] and "outside" in r["notes"][0] and "buildings" in r["notes"][1]
    few = measured.compare(dict(x=[0.0], y=[5.0], dbm=[-70.0]), cover())
    assert few["shift"] is None and "Only 1" in few["notes"][0] and not few["charts"]


@pytest.mark.parametrize("head, rows, match", [
    ("x,y,colour", [(1, 2, 3)], "signal level"), ("a,b,rsrp", [(1, 2, -90)], "the place"), ("x,y,rsrp", [(1, 2, "none")], "no row"),
    ("x,y,rsrp", [], "no table"), ("x,y,power", [(0, 0, 12), (1, 1, 13)], "above 0")])
def test_says_what_is_wrong(tmp_path, head, rows, match):
    with pytest.raises(ValueError, match=match):
        measured.read(write(tmp_path / "a.csv", head, rows))
