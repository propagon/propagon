import json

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


def test_coverage_setup_with_sector_antennas(tmp_path):
    grid = {"grid": {"x": [-100, 100, 5], "y": [-100, 100, 5], "z": 1.5}}
    mast = {"position": [0, 0, 25], "power_dbm": 46.0, "azimuth_deg": 90.0, "downtilt_deg": 6.0}

    def at(az, el, **kw):
        s, = pc._sites({**mast, **kw}, "TX1")
        a, e = np.radians([az, el])
        return float(s.antenna_gain_db(np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]), 3.5e9))
    assert np.isclose(at(90, -6, antenna="sector"), 8.0) and at(270, 0, antenna="sector") < -15
    assert np.isclose(at(90, -6, antenna="column"), 8.0 + 10 * np.log10(8)) and at(90, 14, antenna="column") < 5
    three = pc._sites({**mast, "antenna": "sector", "sectors": 3}, "TX1")
    assert [(s.name, s.azimuth_deg, s.power_dbm) for s in three] == [("TX1-1", 90, 46), ("TX1-2", 210, 46), ("TX1-3", 330, 46)]
    cfg = _cfg("coverage", receivers=grid)
    cfg["transmitters"] = [{**mast, "antenna": "column", "sectors": 3}]
    cov = pc.run_config(cfg, base_dir=str(tmp_path), write=False)["coverage"]
    assert cov.n_sites == 3
    back = pc.load_config(pc.to_toml(pc.load_config(cfg)))
    assert back["transmitters"] == cfg["transmitters"]
    for bad in ({"antenna": "dish"}, {"sectors": 0}, {"sectors": 2.5}):
        with pytest.raises(ValueError):
            pc.validate({**cfg, "transmitters": [{**mast, **bad}]})
