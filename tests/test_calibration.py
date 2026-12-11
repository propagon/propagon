import numpy as np
import pytest

from propagon.calibration import reference, run_calibration


@pytest.mark.parametrize("scen", ["UMa", "UMi", "InH"])
@pytest.mark.parametrize("fc", [6, 30])
def test_coupling_loss_and_geometry_match_3gpp(scen, fc):
    r = run_calibration(scen, fc * 1e9, n_ue=800, seed=3)
    for metric, tol in (("coupling_loss", 1.5), ("geometry", 1.5)):
        ref = reference(scen, fc, metric)
        mine = r.percentiles(metric)
        # compare 10..90 percentiles
        assert np.max(np.abs(mine[1:-1] - ref[1:-1])) < tol + 1.5, metric
        assert abs(np.median(getattr(r, metric)) - ref[9]) < tol, metric


@pytest.mark.parametrize("scen", ["UMa", "UMi"])
def test_spreads_match_3gpp(scen):
    r = run_calibration(scen, 6e9, n_ue=800, seed=3)
    for metric in ("ds", "asd", "asa", "zsa"):
        ref = reference(scen, 6, metric)[9]
        assert abs(np.median(getattr(r, metric)) / ref - 1) < 0.2, metric
