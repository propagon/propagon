"""Coverage maps for Google Earth and GIS programs."""
import io
import zipfile
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
from PIL import Image
from propagon_desktop import engine, geo

from propagon.scene import enu_from_latlon
from propagon.terrain import read_geotiff

ORIGIN = (41.8685, -87.6244)
KML = "{http://www.opengis.net/kml/2.2}"


def test_a_value_is_at_its_place(tmp_path):
    x, y = np.linspace(-200, 200, 41), np.linspace(-100, 300, 81)
    power = np.full((81, 41), -100.0)
    power[60, 30] = -40.0                          # at x = 100, y = 200
    power[0, 0] = np.nan
    names = geo.export(tmp_path, SimpleNamespace(x=x, y=y, best_rx_dbm=power, sinr_db=power + 90), [dict(position=[100, 200, 12])], ORIGIN)
    assert names == ["coverage.kmz", "coverage_power.tif", "coverage_sinr.tif"]
    img = Image.open(tmp_path / "coverage_power.tif")
    a, (dx, dy, _), (_, _, _, west, north, _) = np.array(img), img.tag_v2[33550], img.tag_v2[33922]
    r, c = np.argwhere(a == -40)[0]
    e, n = enu_from_latlon(np.array([north - (r + 0.5) * dy]), np.array([west + (c + 0.5) * dx]), ORIGIN)
    assert abs(e[0] - 100) < 0.05 and abs(n[0] - 200) < 0.05 and a[-1, 0] == geo.NODATA
    with zipfile.ZipFile(tmp_path / "coverage.kmz") as z:
        doc = ElementTree.fromstring(z.read("doc.kml"))
        pic = Image.open(io.BytesIO(z.read("power.png")))
    lon, lat, h = map(float, doc.find(f".//{KML}coordinates").text.split(","))
    e, n = enu_from_latlon(np.array([lat]), np.array([lon]), ORIGIN)
    assert abs(e[0] - 100) < 0.01 and abs(n[0] - 200) < 0.01 and h == 12
    edge = {k: float(doc.find(f".//{KML}{k}").text) for k in ("north", "south", "east", "west")}
    assert np.allclose([edge["west"], edge["north"]], [west, north], atol=1e-8) and pic.getpixel((0, pic.height - 1))[3] == 0


def test_other_readers_understand_the_file(tmp_path):
    z = np.add.outer(np.arange(50.0), np.arange(40.0))
    geo.geotiff(tmp_path / "a.tif", z, geo.box(np.arange(40.0) * 5, np.arange(50.0) * 5, ORIGIN))
    got = read_geotiff(str(tmp_path / "a.tif"))
    assert any(np.shape(v) == (50, 40) for v in (got if isinstance(got, tuple) else [got]))


def test_only_places_on_earth_have_them(tmp_path):
    grid = {"x": [-40, 40, 5], "y": [-40, 40, 5]}
    for scene, more in (({"city_grid": {"n_x": 2, "n_y": 2}}, False), (engine.sample_scene(), True)):
        r = engine.run({"simulation": {"model": "coverage", "fc": 3.5e9}, "scene": scene, "transmitters": [{"position": [12, -20, 10]}], "receivers": {"grid": grid}}, tmp_path)
        assert ("coverage.kmz" in r["files"]) is more and any("Google Earth" in n for n in r["notes"]) is more
