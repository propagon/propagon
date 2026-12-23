"""The functions behind the phone app, on normal Python.

Run directly (``python tests/test_mobile_api.py --reference``) it prints the results of
the runs that ``app.test.mjs`` repeats inside the app, so the two can be compared."""
import base64
import bz2
import io
import json
import os
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("PROPAGON_MOBILE_DATA", str(ROOT / "tests/data"))
sys.path[:0] = [str(ROOT / "mobile/src/py"), str(ROOT)]
import mobile_api as api  # noqa: E402

OAKLAND = (37.8045, -122.2945)


def overpass_json():
    """West Oakland in the format of the Overpass API (``out geom``)."""
    root = ET.fromstring(bz2.decompress((ROOT / "tests/data/west_oakland.osm.bz2").read_bytes()))
    node = {n.get("id"): dict(lat=float(n.get("lat")), lon=float(n.get("lon"))) for n in root.iter("node")}
    ways = []
    for w in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in w.iter("tag")}
        if "building" in tags:
            ways.append(dict(type="way", id=int(w.get("id")), tags=tags, nodes=[int(n.get("ref")) for n in w.iter("nd")],
                             geometry=[node[n.get("ref")] for n in w.iter("nd")]))
    lat = np.mean([g["lat"] for w in ways for g in w["geometry"]])
    lon = np.mean([g["lon"] for w in ways for g in w["geometry"]])
    return dict(text=json.dumps(dict(elements=ways)), lat=float(lat), lon=float(lon))


def setup(m, model="raytrace", fc=28e9):
    s = dict(simulation=dict(model=model, scenario="UMi", fc=fc, bandwidth=400e6, seed=1),
             transmitters=[dict(position=[*m["tx"], 10], power_dbm=30)], output=dict(dir="propagon-results", formats=["json", "csv", "ns3-qd"]))
    if model not in ("3gpp", "tcsl"):
        s.update(scene=m["scene"], raytrace=dict(max_depth=2, diffraction=True))
    x0, x1, y0, y1 = m["extent"]
    s["receivers"] = (dict(grid=dict(x=[x0, x1, 12], y=[y0, y1, 12], z=1.5)) if model == "coverage" else
                      dict(positions=[[*p, 1.5] for p in m["rx"]]))
    return s


def strict(r):
    return json.loads(json.dumps(r, allow_nan=False))          # what the worker does: no NaN may reach the app


def test_every_model_on_the_built_in_maps():
    for key in api.BUILTIN:
        m = strict(api.load_builtin(key))
        assert m["buildings"]
        for model in ("raytrace", "hybrid", "3gpp", "tcsl"):
            r = strict(api.run(setup(m, model)))
            assert len(r["links"]) == 3 and r["links"][0]["n_paths"] > 0
            names = zipfile.ZipFile(io.BytesIO(base64.b64decode(r["zip"]))).namelist()
            assert "setup.toml" in names and any(n.endswith("summary.json") for n in names)
        c = strict(api.run(setup(m, "coverage")))["coverage"]
        assert len(c["z"]) == 12 and c["median_dbm"] < 30


def test_link_numbers_are_those_of_the_package():
    from propagon.raytrace import RayTracer
    m = api.load_builtin("city")
    r = api.run(setup(m))
    p = RayTracer(api.pg.city_grid(3, 3, block=60, street=20), seed=1, max_depth=2, diffraction=True).trace(
        np.array([*m["tx"], 10.0]), np.array([[*q, 1.5] for q in m["rx"]]), 28e9)
    assert np.allclose([q["gain_db"] for q in r["links"]], p.gain_db(), atol=0.051)
    assert [q["n_paths"] for q in r["links"]] == list(p.n_paths)
    for q in r["links"]:                                          # every path starts at the antenna and ends at the user
        for ray in q["rays"]:
            assert ray["pts"][0][:2] == m["tx"] and ray["pts"][-1] == [*m["rx"][q["rx"]], 1.5]


def test_downloaded_map_survives_sharing():
    o = overpass_json()
    m = strict(api.load_osm(o["text"], o["lat"], o["lon"]))
    assert len(m["buildings"]) == 23
    r = api.run(setup(m, "3gpp") | dict(scene=m["scene"]), osm_text=o["text"])
    back = strict(api.open_file("propagon-results.zip", r["zip"]))
    assert back["osm"] == o["text"] and back["setup"]["transmitters"][0]["position"][:2] == m["tx"]
    assert api.load_scene(back["setup"]["scene"], back["osm"])["extent"] == m["extent"]
    sc = api.pc._scene({"scene": m["scene"]}, api.WORK)
    assert (sc.inside(np.array([[*p, 1.5] for p in [m["tx"], *m["rx"]]])) < 0).all()      # nobody starts inside a wall


def test_shared_setup_runs_with_the_command_line(tmp_path):
    from propagon.config import run_config
    m = api.load_builtin("chicago")
    r = api.run(setup(m))
    zipfile.ZipFile(io.BytesIO(base64.b64decode(r["zip"]))).extractall(tmp_path)
    s = run_config(str(tmp_path / "setup.toml"))["summary"]
    assert np.allclose([q["gain_db"] for q in s["links"]], [q["gain_db"] for q in r["links"]], atol=0.051)


def test_clear_errors():
    for bad, text in ((dict(name="a.toml", data=base64.b64encode(b"[scene]\nosm='map.json'\n[[transmitters]]\nposition=[0,0,1]\n[receivers]\npositions=[[1,1,1]]").decode()), "map file"),):
        try:
            api.open_file(**bad)
        except ValueError as e:
            assert text in str(e)
        else:
            raise AssertionError("no error")


def test_labs():
    for f in [n for n in dir(api) if n.startswith("lab_")]:
        r = strict(getattr(api, f)())
        assert r["kpis"] and r["charts"], f
    assert api.lab_satellites(lat=89, orbit="550")["kpis"][0][0] == "0.0"      # nothing in view near the pole
    api.lab_air(rain=0)
    api.lab_drive(scenario="InH")
    api.lab_mimo(scenario="InH", ue=1, rows=1, cols=1)
    api.lab_sensing(speed=0)


if __name__ == "__main__" and "--reference" in sys.argv:
    out = {}
    for key in api.BUILTIN:
        m = api.load_builtin(key)
        for model in ("raytrace", "hybrid", "3gpp", "tcsl", "coverage"):
            s = setup(m, model)
            r = api.run(s)
            for k in ("zip", "ms", "toml"):        # the file text writes 125 or 125.0 for the same number
                r.pop(k)
            out[f"{key}/{model}"] = dict(setup=s, result=r)
    labs = {f: getattr(api, f)() for f in dir(api) if f.startswith("lab_")}
    print(json.dumps(dict(runs=out, labs=labs, overpass=overpass_json())))
