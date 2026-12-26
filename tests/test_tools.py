import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import propagon as pg
from propagon import config as pc
from propagon.export import export_ns3_qd, read_ns3_qd


def _cfg(model="tcsl", **extra):
    c = {"simulation": {"model": model, "scenario": "UMi", "fc": 28e9, "seed": 3},
         "transmitters": [{"position": [0.0, 0.0, 10.0]}],
         "receivers": {"positions": [[60.0, 10.0, 1.5], [120.0, -30.0, 1.5]]},
         "output": {"dir": "out", "formats": ["json", "csv", "npz", "ns3-qd"]}}
    c.update(extra)
    return c


def test_load_validate_and_toml_round_trip(tmp_path):
    cfg = pc.load_config(pc.EXAMPLE)
    assert cfg["simulation"]["model"] == "raytrace" and cfg["scene"]["city_grid"]["n_x"] == 3
    again = pc.load_config(pc.to_toml(cfg))
    assert json.dumps(again, sort_keys=True) == json.dumps(cfg, sort_keys=True)
    pc.save_config(cfg, tmp_path / "s.json")
    assert pc.load_config(tmp_path / "s.json") == cfg
    with pytest.raises(ValueError, match="model"):
        pc.load_config({"simulation": {"model": "magic"}})
    with pytest.raises(ValueError, match="scene"):
        pc.load_config(_cfg("raytrace"))
    with pytest.raises(ValueError, match="receivers"):
        pc.load_config({"transmitters": [{"position": [0, 0, 1]}]})


def test_run_tcsl_and_qd_round_trip(tmp_path):
    res = pc.run_config(_cfg(), base_dir=str(tmp_path))
    p = res["paths"][0]
    assert len(res["summary"]["links"]) == 2 and (tmp_path / "out" / "summary.json").exists()
    qd = read_ns3_qd(tmp_path / "out" / "ns3", "tx0")
    assert np.allclose(qd["nodes"][0], [0, 0, 10]) and qd["config"]["carrierFrequency"] == 28e9
    for k in range(2):
        st = qd["links"][(0, k + 1)][0]
        g = p.path_gain()[k, p.valid[k]]
        assert np.allclose(np.sort(st["gain_db"]), np.sort(10 * np.log10(g[g > 0])))
        rev = qd["links"][(k + 1, 0)][0]
        assert np.allclose(rev["aod"], st["aoa"]) and np.allclose(rev["zoa"], st["zod"])
    # same setup, same result
    res2 = pc.run_config(_cfg(), base_dir=str(tmp_path), write=False)
    assert np.allclose(res2["paths"][0].gain_db(), p.gain_db())


def test_qd_reconstructs_3gpp_channel(tmp_path):
    sim = pg.Simulation("UMi", fc=28e9, seed=2)
    chans = [sim.run(pg.Transmitter(position=[0, 0, 10]), pg.Receiver(position=[x, 20, 1.5])) for x in (50, 90)]
    info = export_ns3_qd(chans, tmp_path, "umi")
    assert len(info["nodes"]) == 3
    qd = read_ns3_qd(tmp_path, "umi")
    for k, c in enumerate(chans):
        st = qd["links"][(0, k + 1)][0]
        h = np.sum(10 ** (st["gain_db"] / 20) * np.exp(1j * (st["phase"] - 2 * np.pi * 28e9 * st["delay"])))
        assert np.isclose(h, c.coeff[0, 0, 0].sum(), rtol=1e-6)


def test_raytrace_setup_and_cli(tmp_path, capsys):
    f = tmp_path / "setup.toml"
    f.write_text(pc.EXAMPLE.replace('"propagon-results"', '"res"'))
    assert pc.main(["check", str(f)]) == 0
    assert pc.main(["run", str(f), "--format", "json", "--format", "ns3-qd"]) == 0
    out = capsys.readouterr().out
    assert "raytrace at 28 GHz" in out and (tmp_path / "res" / "ns3" / "tx0Input" / "paraCfgCurrent.txt").exists()
    s = json.loads((tmp_path / "res" / "summary.json").read_text())
    assert s["links"][0]["los"] and s["links"][0]["n_paths"] > 0


def test_coverage_setup(tmp_path):
    cfg = _cfg("coverage", receivers={"grid": {"x": [-100, 100, 9], "y": [-100, 100, 9], "z": 1.5}})
    cfg["output"]["formats"] = ["json", "npz"]
    res = pc.run_config(cfg, base_dir=str(tmp_path))
    assert res["coverage"].best_rx_dbm.shape == (9, 9) and (tmp_path / "out" / "coverage.npz").exists()


def test_release_checks_see_what_moved():
    """A result that got worse counts, rounding and run times do not."""
    file = Path(__file__).resolve().parents[1] / "tools" / "release_checks.py"
    spec = importlib.util.spec_from_file_location("release_checks", file)
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    old = dict(spheres=[dict(name="a", rms_db=0.5, seconds=3.0), dict(name="b", rms_db=1.0)], noise=2e-13, ok=True)
    assert not c.moved(old, dict(spheres=[dict(name="a", rms_db=0.505, seconds=9.0), dict(name="b", rms_db=1.01)], noise=9e-13, ok=True))
    got = c.moved(old, dict(spheres=[dict(name="a", rms_db=0.9), dict(name="b", rms_db=1.0)], noise=1e-6, ok=False))
    assert [g[0] for g in got] == ["noise", "ok", "spheres / 0 / rms_db"]
    assert c.moved(old, dict(spheres=old["spheres"][:1], noise=2e-13, ok=True))                       # a missing row
    assert [r["name"] for r in c.rows_of(old["spheres"], [dict(name="b")])] == ["b"]
    names = [n for g in c.GROUPS.values() for n in g]
    assert len(names) == len(set(names)) and all((c.ROOT / "docs" / f"{s}.json").exists() for g in c.GROUPS.values() for _, s in g.values())
