"""Materials of buildings in setup files."""
import numpy as np
import pytest

from propagon.config import _scene, load_config, run_config, to_toml

GRID = {"city_grid": {"n_x": 2, "n_y": 2}}


def test_all_and_single_buildings():
    s = _scene({"scene": dict(GRID, material="itu-brick", materials=[{"building": 1, "walls": "itu-glass"}, {"building": 2, "roof": "itu-metal"}])}, ".")
    assert [(b.material, b.roof_material) for b in s.buildings] == [("itu-brick", None), ("itu-glass", None), ("itu-brick", "itu-metal"), ("itu-brick", None)]
    with pytest.raises(ValueError, match="no building 4; this map has 4"):
        _scene({"scene": dict(GRID, materials=[{"building": 4, "walls": "itu-glass"}])}, ".")


def test_the_result_changes_and_the_file_keeps_it(tmp_path):
    def power(**scene):
        setup = {"simulation": {"model": "raytrace", "fc": 3.5e9}, "scene": dict(GRID, **scene), "raytrace": {"max_depth": 1, "diffraction": False},
                 "transmitters": [{"position": [0, -60, 10]}], "receivers": {"positions": [[0, 60, 1.5], [3, 20, 1.5]]}}
        again = load_config(to_toml(load_config(setup)))
        assert again["scene"] == setup["scene"]
        return run_config(again, base_dir=str(tmp_path), write=False)["paths"][0].gain_db()
    plain, metal = power(), power(material="itu-metal")
    assert np.isfinite(plain).all() and np.abs(plain - metal).max() > 0.1
    np.testing.assert_allclose(power(materials=[{"building": i, "walls": "itu-metal", "roof": "itu-metal"} for i in range(4)]), metal)
