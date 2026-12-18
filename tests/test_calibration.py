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


def test_angle_spread_25996_definition():
    """TR 25.996 Annex A: min over shifts of the wrapped rms deviation (brute force)."""
    from propagon.metrics import angle_spread_25996, circular_angle_spread

    def brute(a, p):
        p = np.asarray(p, float) / np.sum(p)
        best = np.inf
        for d in np.arange(0.0, 360.0, 0.05):
            th = np.mod(np.asarray(a) + d + 180.0, 360.0) - 180.0
            dev = np.mod(th - th @ p + 180.0, 360.0) - 180.0
            best = min(best, np.sqrt((dev ** 2) @ p))
        return best

    rng = np.random.default_rng(1)
    for k in range(12):
        n = int(rng.integers(2, 25))
        a = rng.uniform(0, 360, n) if k % 2 else rng.normal(170, 60, n)
        p = rng.random(n)
        assert abs(angle_spread_25996(a, p) - brute(a, p)) < 1e-9
    assert abs(angle_spread_25996(np.arange(0, 360.0), np.ones(360)) - 180 / np.sqrt(3)) < 0.01
    assert angle_spread_25996([0, 180], [1, 1]) == 90.0
    assert angle_spread_25996([7, 7], [1, 2]) == 0.0
    small = ([-4.0, 1.0, 6.0], [1.0, 2.0, 1.0])     # small spreads: same as Annex A.1
    assert abs(angle_spread_25996(*small) - circular_angle_spread(*small)) < 0.01
