"""The desktop app without its window: engine, setup files, server and the simulation process."""
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propagon import config  # noqa: E402
from propagon_desktop import engine, server  # noqa: E402
from propagon_desktop.server import Api, Dialogs, Server  # noqa: E402

GRID = {"city_grid": {"n_x": 2, "n_y": 2, "block": 60, "street": 20}}


def setup(model="raytrace", **kw):
    rx = {"grid": {"x": [-60, 60, 9], "y": [-50, 50, 7], "z": 1.5}} if model == "coverage" else \
        {"positions": [[0, 40, 1.5], [0, -60, 1.5]]}
    return {"simulation": {"model": model, "scenario": "UMi", "fc": 28e9, "bandwidth": 1e8, "seed": 3}, "scene": GRID,
            "transmitters": [{"position": [0, 0, 10]}, {"position": [80, 0, 10]}], "receivers": rx,
            "output": {"formats": ["json", "csv", "npz"]}, **kw}


@pytest.fixture
def api(tmp_path):
    class Fixed(Dialogs):
        def open_file(self, types):
            return self.next

        def save_file(self, name, types):
            return str(tmp_path / "saved" / name)

        def choose_folder(self):
            return str(tmp_path)
    (tmp_path / "saved").mkdir()
    a = Api(Fixed(), maps_dir=tmp_path / "maps")
    yield a
    a.shutdown()


@pytest.mark.parametrize("model", config.MODELS)
def test_same_numbers_as_the_command_line(model, tmp_path):
    r = engine.run(setup(model), tmp_path)
    ref = config.run_config(setup(model), write=False)
    assert r["summary"] == engine._finite(ref["summary"])
    json.dumps(r, allow_nan=False)
    assert (tmp_path / "summary.json").exists()
    if model == "coverage":
        z = np.array(r["coverage"]["layers"]["power"], float)
        np.testing.assert_allclose(z, np.where(np.isfinite(ref["coverage"].best_rx_dbm), ref["coverage"].best_rx_dbm,
                                               np.nan), atol=0.051)
    else:
        assert [(L["tx"], L["rx"]) for L in r["links"]] == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_rays_start_at_the_transmitter_and_end_at_the_receiver(tmp_path):
    r = engine.run(setup(), tmp_path)
    for L, rays in zip(r["links"], r["rays"]):
        assert len(rays) == len(L["delay"])
        for p in rays:
            assert p["pts"][0] == setup()["transmitters"][L["tx"]]["position"]
            assert p["pts"][-1] == setup()["receivers"]["positions"][L["rx"]]


def test_sample_map():
    i = engine.scene_info(engine.sample_scene())
    assert len(i["buildings"]) > 20 and "OpenStreetMap" in i["credit"]


def test_setup_files_keep_unknown_sections_and_relative_maps(tmp_path):
    (tmp_path / "maps").mkdir()
    m = tmp_path / "maps" / "place.geojson"
    m.write_text(engine.CHICAGO.read_text(encoding="utf-8"), encoding="utf-8")
    s = setup(scene={"geojson": str(m), "center": [41.8685, -87.6244], "radius_m": 100}, hybrid={"no_path": "3gpp"})
    engine.save_setup(s, tmp_path / "a.toml")
    assert 'geojson = "maps/place.geojson"' in (tmp_path / "a.toml").read_text(encoding="utf-8")
    back = engine.open_setup(tmp_path / "a.toml")
    assert back["hybrid"] == s["hybrid"] and Path(back["scene"]["geojson"]) == m.resolve()
    with zipfile.ZipFile(tmp_path / "shared.zip", "w") as z:
        z.write(tmp_path / "a.toml", "setup.toml")
        z.write(m, "maps/place.geojson")
    z = engine.open_setup(tmp_path / "shared.zip", unpack_to=tmp_path / "unpacked")
    assert engine.scene_info(z["scene"])["buildings"]


def test_download_keeps_no_broken_file(tmp_path, monkeypatch):
    from propagon import scene

    def answer(text):
        class R:
            __enter__ = lambda self: self
            __exit__ = lambda self, *a: False
            read = lambda self: text.encode()
        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: R())
    answer('{"elements": []}')
    with pytest.raises(ValueError):
        engine.download_map(41.0, -87.0, 100, tmp_path)
    assert not list(tmp_path.iterdir())
    ring = [dict(lat=41 + a, lon=-87 + b) for a, b in ((0, 0), (0, 3e-4), (3e-4, 3e-4), (3e-4, 0), (0, 0))]
    answer(json.dumps({"elements": [dict(type="way", id=1, tags={"building": "yes", "height": "20"}, geometry=ring)]}))
    s = engine.download_map(41.0, -87.0, 100, tmp_path)
    assert len(engine.scene_info(s)["buildings"]) == 1
    assert scene.ATTRIBUTION["osm"] and "OpenStreetMap" in engine.scene_info(s)["credit"]
    assert engine.scene_from_file(s["osm"]) == s


def test_run_save_and_stop(api, tmp_path):
    r = api.run(setup())
    assert r["summary"]["n_rx"] == 2
    a, b = api.export("x"), api.export("x")
    assert a["path"] != b["path"] and (Path(a["path"]) / "setup.toml").exists()
    with pytest.raises(RuntimeError, match="(?i)grid"):
        api.run(setup("coverage", receivers={"positions": [[0, 0, 1.5]]}))
    slow = setup("coverage", receivers={"grid": {"x": [-60, 60, 150], "y": [-60, 60, 150]}}, scene=engine.sample_scene(),
                 raytrace={"max_depth": 3, "scattering": True})
    out = []
    t = threading.Thread(target=lambda: out.append(api.run(slow)))
    t.start()
    time.sleep(1.5)
    api.stop()
    t.join(30)
    assert out == [{"stopped": True}]
    assert api.run(setup())["links"]               # the next run works, and the old results are replaced


def test_server_refuses_strangers(api, monkeypatch):
    s = Server(api).start()
    root = s.url.split("?")[0]

    def call(url, data=None, **headers):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=20) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    token = {"X-Propagon-Token": s.token}
    assert call(s.url)[0] == 200 and s.token.encode() in call(s.url)[1]
    assert call(root)[0] == 403
    assert call(root + "api/hello", b"{}")[0] == 403
    assert call(s.url, Host="evil.example")[0] == 403
    assert call(root + "../server.py")[0] == 404
    assert call(root + "api/_runner", b"{}", **token)[0] == 404
    assert json.loads(call(root + "api/hello", b"{}", **token)[1])["result"]["version"]
    monkeypatch.setattr(server, "ANSWER_WITHIN", 0.2)        # a long call answers "pending" until it is done
    api.slow = lambda x: time.sleep(0.7) or x
    out, asked = json.loads(call(root + "api/slow", b'{"x": 5}', **token)[1]), 0
    while "pending" in out:
        asked += 1
        out = json.loads(call(root + "api/wait", json.dumps({"call": out["pending"]}).encode(), **token)[1])
    assert out == {"result": 5} and asked >= 2 and not s.calls
    monkeypatch.undo()
    bad = json.loads(call(root + "api/toml", json.dumps({"setup": {}}).encode(), **token)[1])
    assert "transmitters" in bad["error"]
    s.shutdown()


@pytest.mark.parametrize("rt", [{"max_depth": 2, "diffraction": True}, {"max_depth": 1, "refraction": True}])
def test_coverage_on_all_cores_gives_the_same_map(rt, monkeypatch):
    from propagon_desktop import parallel
    from propagon_desktop.studies import pool
    monkeypatch.setattr(parallel, "WORTH_IT", 0)
    setup = {"simulation": {"model": "coverage", "fc": 28e9, "seed": 1}, "scene": engine.sample_scene(), "raytrace": rt,
             "transmitters": [{"position": [12, -20, 10], "antenna": "sector", "sectors": 3}, {"position": [-60, 89, 20]}],
             "receivers": {"grid": {"x": [-160, 160, 41], "y": [-150, 150, 37], "z": 1.5}}}
    one = config.run_config(setup, write=False)["coverage"]
    shares = []
    try:
        with parallel.all_cores(lambda share, text: shares.append(share), 2):
            many = config.run_config(setup, write=False)["coverage"]
    finally:
        pool.close()
    assert shares[-1] == 1.0 and len(shares) > 4 and shares == sorted(shares)
    for k in ("gain_db", "los", "delay_spread", "angular_spread", "sinr_db"):
        np.testing.assert_allclose(getattr(many, k), getattr(one, k), rtol=1e-9, atol=1e-5 if k == "angular_spread" else 1e-12, err_msg=k)


def test_appearance_is_kept(tmp_path):
    from propagon_desktop import system
    assert system.look(tmp_path) == "auto"
    system.set_look("light", tmp_path)
    assert system.look(tmp_path) == "light"
    (tmp_path / "look").write_text('"><script>')
    assert system.look(tmp_path) == "auto"
    with pytest.raises(ValueError):
        system.set_look("pink", tmp_path)
