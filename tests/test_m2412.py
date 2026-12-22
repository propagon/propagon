"""Models A and B of Report ITU-R M.2412-0 against the printed tables."""
import numpy as np
import pytest

import propagon as pg
from propagon.scenarios import LSP_NAMES, get_scenario
from propagon.scenarios.m2412 import SCENARIOS_M2412, tables

CASES = [(k, m, st) for k in ("InH", "UMa", "UMi") for m in ("A-low", "A-high", "B")
         for st in ("LOS", "NLOS", "O2I") if not (k == "InH" and st == "O2I")]


@pytest.mark.parametrize("key,model,state", CASES)
def test_every_printed_number_is_used(key, model, state):
    s = tables()["states"][f"{key}-{model}-{state}"]
    sc = get_scenario(f"M.2412-{key}_{model[0]}")
    p = sc.params(state, 2.0 if model == "A-low" else 30.0, 100.0, 1.5, sc.h_bs_default)
    n = 0
    for group in ("mu", "sigma", "corr_dist"):
        for name, v in s[group].items():
            if v is not None:
                assert getattr(p, group)[name] == pytest.approx(v), (group, name)
                n += 1
    for pair, v in s["corr"].items():
        if v is not None:
            a, b = (LSP_NAMES.index(x) for x in pair.split("-"))
            assert p.corr[a, b] == pytest.approx(v), pair
            n += 1
    for name in ("r_tau", "xpr_mu", "xpr_sigma", "n_clusters", "n_rays", "c_asd", "c_asa", "c_zsa", "zeta"):
        assert getattr(p, name) == pytest.approx(s[name]), name
        n += 1
    if s["c_ds"] is not None:
        assert p.c_ds == pytest.approx(s["c_ds"] * 1e-9)
    assert n >= 29


def test_model_a_differs_from_b_where_the_report_says():
    a, b = get_scenario("M.2412-UMa_A"), get_scenario("M.2412-UMa_B")
    assert a.params("O2I", 30.0, 100.0, 1.5, 25.0).mu["DS"] == -6.63
    assert b.params("O2I", 30.0, 100.0, 1.5, 25.0).mu["DS"] == -6.62
    # the height term of the ZOD offset exists in model B only
    hi = [s.params("NLOS", 30.0, 100.0, 20.0, 25.0).zod_offset for s in (a, b)]
    lo = [s.params("NLOS", 30.0, 100.0, 1.5, 25.0).zod_offset for s in (a, b)]
    assert lo[0] == pytest.approx(lo[1]) and hi[0] == pytest.approx(lo[0]) and hi[1] > hi[0] + 1
    # RMa_A has no floor at the LOS law; the large-cell case is 12 dB lower
    for name in "AB":
        full = SCENARIOS_M2412[f"M.2412-RMa_{name}"]().pathloss(3e3, 3e3, 35.0, 1.5, 0.7, False)[0]
        lmlc = SCENARIOS_M2412[f"M.2412-RMa_{name}"](lmlc=True).pathloss(3e3, 3e3, 35.0, 1.5, 0.7, False)[0]
        assert full - lmlc == pytest.approx(12.0)


def test_wall_loss_of_model_a():
    rng = np.random.default_rng(0)
    for name, wall, dmax in (("UMa", 20, 25), ("UMi", 20, 25), ("RMa", 10, 10)):
        sc = get_scenario(f"M.2412-{name}_A")
        assert sc.o2i_loss_db(2.0, 8.0, rng) == wall + 4.0
        d = [sc.draw_d_in(rng, sc.d_in_max, 2.0) for _ in range(4000)]
        assert np.mean(d) == pytest.approx(dmax / 2, rel=0.05) and max(d) <= dmax
    d = [get_scenario("M.2412-UMa_A").draw_d_in(rng, 25.0, 30.0) for _ in range(4000)]
    assert np.mean(d) == pytest.approx(25 / 3, rel=0.05)


@pytest.mark.parametrize("name", sorted(SCENARIOS_M2412))
def test_runs(name):
    sc = get_scenario(name)
    for fc in (2e9,) if "RMa" in name else (2e9, 30e9):
        for indoor in (False,) if sc.indoor else (False, True):
            tx = pg.Transmitter(position=[0, 0, sc.h_bs_default])
            rx = pg.Receiver(position=[40, 10, 1.5], indoor=indoor)
            ch = pg.Simulation(name, fc=fc, seed=3).run(tx, rx)
            assert np.isfinite(np.asarray(ch.coeffs)).all()
