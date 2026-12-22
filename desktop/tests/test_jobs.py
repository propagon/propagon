"""Dataset jobs: parts, stopping, continuing, and the same data every time."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propagon import atlas  # noqa: E402
from propagon.config import _scene  # noqa: E402
from propagon_desktop import engine, jobs  # noqa: E402


def channels(**kw):
    return dict(kind="channels", scene={"city_grid": {"n_x": 2, "n_y": 2, "block": 60, "street": 20}},
                area=[-70, 70, -70, 70], spacing=10, height=1.5, seed=1, raytrace={"max_depth": 2, "diffraction": True},
                transmitters=[[0, 0, 10], [0, 60, 10]], fc=3.5e9,
                tx_array=dict(rows=2, cols=2, polarization="X", element="3gpp", orientation="toward_center"),
                rx_array=dict(rows=1, cols=2), subcarriers=16, subcarrier_spacing=30e3, **kw)


def finish(job, seconds=90):
    end = time.time() + seconds
    while job.running and time.time() < end:
        time.sleep(0.1)
    assert not job.running
    return job.state()


def test_channel_parts_equal_one_big_run(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "PART_BYTES", 20 * 8 * 2 * 8 * 2 * 16)          # 20 points per part
    f = jobs.create(channels(), tmp_path / "a")
    s = finish(jobs.Job(f))
    assert s["finished"] and s["parts"] > 2 and s["error"] is None
    spec = jobs.load(f)
    parts = [atlas.load_dataset(jobs.part_path(f, k)) for k in range(s["parts"])]
    pts = np.concatenate([p.rx_positions for p in parts])
    assert len(pts) == s["samples"] and (np.concatenate([p.rx_index for p in parts]) == np.arange(len(pts))).all()
    scene = _scene({"scene": spec["scene"]}, ".")
    assert (scene.inside(pts) < 0).all()
    sc = atlas.trace_scenario("all", scene, {"bs": np.array(spec["transmitters"], float)}, {"grid": pts}, carriers=[3.5e9],
                              max_depth=2, diffraction=True)
    H = atlas.generate(sc, dict(tx_array=spec["tx_array"], rx_array=spec["rx_array"],
                                ofdm=dict(subcarriers=16, spacing=30e3))).H
    np.testing.assert_allclose(np.concatenate([p.H for p in parts], 1), H, atol=1e-6 * np.abs(H).max())


def test_stop_continue_and_process_count_do_not_change_the_data(tmp_path):
    spec = dict(kind="csi", samples=60, per_part=5, seed=4)
    a = jobs.create(spec, tmp_path / "a")
    j = jobs.Job(a, processes=1)
    while j.state()["done"] < 2 and j.running:
        time.sleep(0.02)
    j.stop()
    s = j.state()
    assert 0 < s["done"] < s["parts"] and not s["finished"] and not list(a.glob("writing_*"))
    assert finish(jobs.Job(a, processes=1))["done_samples"] == 60
    b = jobs.create(spec, tmp_path / "b")
    assert finish(jobs.Job(b, processes=3))["finished"]
    for k in range(12):
        x, y = np.load(jobs.part_path(a, k)), np.load(jobs.part_path(b, k))
        assert all(np.array_equal(x[n], y[n]) for n in ("H", "W", "snr_db"))
    assert not np.array_equal(np.load(jobs.part_path(a, 0))["H"], np.load(jobs.part_path(a, 1))["H"])


def test_folder_is_complete_and_checked(tmp_path):
    f = jobs.create({**channels(), "scene": engine.sample_scene()}, tmp_path / "chicago")
    assert json.loads((f / "job.json").read_text())["scene"]["geojson"] == engine.CHICAGO.name
    assert (f / engine.CHICAGO.name).exists()
    with pytest.raises(ValueError, match="not empty"):
        jobs.create(channels(), f)
    with pytest.raises(ValueError, match="job.json"):
        jobs.load(tmp_path)
    with pytest.raises(ValueError, match="20 million"):
        jobs.plan(channels() | {"spacing": 0.01})


def test_error_in_a_part_is_reported(tmp_path):
    f = jobs.create(dict(kind="csi", samples=4, per_part=2, seed=0), tmp_path / "bad")
    spec = json.loads((f / "job.json").read_text())
    spec["seed"] = -5
    (f / "job.json").write_text(json.dumps(spec))
    s = finish(jobs.Job(f, processes=1))
    assert s["error"] and not s["finished"]
