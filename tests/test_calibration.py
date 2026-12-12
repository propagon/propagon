import numpy as np
import pytest

from propagon.calibration import reference, run_calibration


@pytest.mark.parametrize("scen", ["UMa", "UMi", "InH"])
@pytest.mark.parametrize("fc", [6, 30])
def test_coupling_loss_and_geometry_match_3gpp(scen, fc):
    r = run_calibration(scen, fc * 1e9, n_ue=800, seed=3, release=18)
    for metric, tol in (("coupling_loss", 1.5), ("geometry", 1.5)):
        ref = reference(scen, fc, metric)
        mine = r.percentiles(metric)
        # compare 10..90 percentiles
        assert np.max(np.abs(mine[1:-1] - ref[1:-1])) < tol + 1.5, metric
        assert abs(np.median(getattr(r, metric)) - ref[9]) < tol, metric


@pytest.mark.parametrize("scen", ["UMa", "UMi"])
def test_spreads_match_3gpp(scen):
    r = run_calibration(scen, 6e9, n_ue=800, seed=3, release=18)
    for metric in ("ds", "asd", "asa", "zsa"):
        ref = reference(scen, 6, metric)[9]
        assert abs(np.median(getattr(r, metric)) / ref - 1) < 0.2, metric


# Rel-19 campaign (R1-2506406): UMa/UMi with the 7-24 GHz tables, SMa at 7 GHz
@pytest.mark.parametrize("scen,fc", [("UMa", 7), ("UMi", 7), ("UMa", 6), ("SMa", 7),
                                     ("SMa-1732", 7)])
def test_rel19_calibration(scen, fc):
    r = run_calibration(scen, fc * 1e9, n_ue=800, seed=3, release=19)
    assert r.release == 19
    for metric in ("coupling_loss", "geometry"):
        ref = reference(scen, fc, metric, release=19)
        mine = r.percentiles(metric)
        assert abs(mine[9] - ref[9]) < 2.5, metric
        assert np.max(np.abs(mine[1:-1] - ref[1:-1])) < 3.5, metric
    for metric, tol in (("ds", 0.25), ("asd", 0.3), ("asa", 0.15), ("zsa", 0.15)):
        ref = reference(scen, fc, metric, release=19)[9]
        assert abs(np.median(getattr(r, metric)) / ref - 1) < tol, metric


def test_release_tables_differ():
    from propagon.scenarios import UMa
    a = UMa(release=18).params("NLOS", 15.0, 200.0, 1.5, 25.0)
    b = UMa(release=19).params("NLOS", 15.0, 200.0, 1.5, 25.0)
    assert a.mu["ASD"] != b.mu["ASD"] and b.mu["ASD"] == 1.09
