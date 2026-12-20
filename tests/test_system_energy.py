"""System 2.1: TR 38.864 BS power model, sleep states, common signals and
the energy saving techniques."""
import numpy as np
import pytest

from propagon.system import energy as E
from propagon.system.duplex_sim import DuplexSimulation, FrameConfig, ftp3_traffic


def _idle(n=3200, C=1):
    f = FrameConfig.tdd("DDDSU", special=(10, 2, 2))
    kinds = np.array([[f.kind(i)] * C for i in range(n)])
    z = np.zeros((n, C), np.int16)
    return dict(dl_prb=z, ul_prb=z, n_prb=273, slot_s=0.5e-3, special=[[10, 2, 2]] * C), kinds


def test_power_model_tables():
    m = E.PowerModel(category=1, ref_set=1)
    assert m.p == dict(deep_sleep=1.0, light_sleep=25.0, micro_sleep=55.0, active_dl=280.0, active_ul=110.0)
    assert m.t_ms == dict(light_sleep=6.0, deep_sleep=50.0) and m.e == dict(light_sleep=90.0, deep_sleep=1000.0)
    m2 = E.PowerModel(category=2, ref_set=3)
    assert m2.p["micro_sleep"] == 3.0 and m2.p["active_dl"] == 17.6 and m2.t_ms["deep_sleep"] == 10000.0
    assert m.reference["n_tx_ru"] == 64 and m.reference["dl_power_dbm"] == 55.0
    assert E.PowerModel(ref_set=2).reference["bandwidth_hz"] == 20e6


def test_scaling_formula():
    m = E.PowerModel()
    assert m.p_dl(1.0) == pytest.approx(280.0)
    assert m.p_dl(0.0) == pytest.approx(55 + 0.4 * 225)                     # antenna part only
    assert m.p_dl(1.0, sa=0.5) == pytest.approx(55 + 0.5 * 225)
    assert m.p_dl(0.5, sp=0.5) == pytest.approx(55 + 0.4 * 225 + 0.25 * 0.6 * 225)
    m2 = E.PowerModel(eta="two")
    assert m2.p_dl(0.25) == pytest.approx(55 + 0.4 * 225 + 0.25 / 0.76 * 0.6 * 225)
    assert m.p_ul() == pytest.approx(110.0) and m.p_ul(0.5) == pytest.approx(55 + 0.5 * 55)
    assert E.PowerModel(static="optional").p_dl(1.0) == pytest.approx(280.0)
    assert E.PowerModel(formula="optional").p_dl(1.0) == pytest.approx(280.0)


def test_sleep_state_choice():
    m = E.PowerModel(category=1)
    e, s = m.idle(np.array([1.0, 5.9, 6.0, 40.0, 50.0, 200.0]))
    assert list(s) == [2, 2, 3, 3, 4, 4]
    assert e[2] == pytest.approx(25 * 6 + 90) and e[5] == pytest.approx(200 + 1000)
    _, s2 = E.PowerModel(category=2).idle(np.array([100.0, 700.0]))
    assert list(s2) == [2, 3]


def test_ssb_positions():
    assert list(E.ssb_symbols(30e3, 4e9, 8)) == [2, 8, 16, 22, 30, 36, 44, 50]
    assert list(E.ssb_symbols(30e3, 1.8e9, 4)) == [2, 8, 16, 22]
    assert E.ssb_symbols(120e3, 30e9, 64)[-1] == 20 + 28 * 18
    with pytest.raises(ValueError):
        E.ssb_symbols(30e3, 1.0e9, 8)


def test_zero_load_ssb_periodicity():
    act, kinds = _idle()
    m = E.PowerModel(category=1)
    base = E.energy(act, kinds, m, E.CommonSignals(20.0))
    sh = base.shares()["time"]
    assert sh["light_sleep"] > 0.85 and sh["deep_sleep"] == 0
    g = [E.saving(E.energy(act, kinds, m, E.CommonSignals(p)), base) for p in (40, 80, 160)]
    assert g[0] < g[1] < g[2] and 0.7 < g[2] < 0.9                         # deep sleep from 80 ms on
    g2 = E.saving(E.energy(act, kinds, E.PowerModel(category=2), E.CommonSignals(160)),
                  E.energy(act, kinds, E.PowerModel(category=2), E.CommonSignals(20)))
    assert 0 < g2 < 0.2                                                    # Category 2: micro sleep only
    fewer = E.saving(E.energy(act, kinds, m, E.CommonSignals(20, n_ssb=1)), base)
    assert fewer > 0


def test_energy_accounting_and_signals():
    act, kinds = _idle(400)
    act = dict(act, dl_prb=act["dl_prb"].copy())
    act["dl_prb"][10, 0] = 273                                             # one full DL slot (slot 10 is D)
    m = E.PowerModel()
    r = E.energy(act, kinds, m, E.CommonSignals(0, n_ssb=0))
    assert r.time_ms[0, 0] == pytest.approx(0.5)                           # 14 symbols of 0.5/14 ms
    assert r.energy_by_state[0, 0] == pytest.approx(280 * 0.5)
    assert r.time_ms[0, 1] == pytest.approx(2 * 0.5 / 14)                  # PUCCH in the next U slot
    assert r.time_ms.sum() == pytest.approx(r.duration_ms)
    dl, ul = E.CommonSignals(20, sib1=(20, 24, 10), csi_rs=(10, 1), rach=(20, 12)).masks(
        80, 0.5, 273, 30e3, 4e9, kinds[:80, 0])
    assert dl[0, 2] == pytest.approx(20 / 273) and dl[4, 0] == pytest.approx(24 / 273)
    assert dl[20, 13] == 1.0 and ul[4, 2:].all() and not ul[4, :2].any()


def test_txru_subset_and_dtx():
    p = E.txru_subset((4, 8), (4, 4))
    assert len(p) == 32 and len(set(p)) == 32 and p.max() < 64
    assert len(E.txru_subset((4, 8), (2, 2))) == 8
    pat = E.cell_dtx(3, cycle_ms=20, on_ms=5, offset_ms=[0, 5, 10])
    assert pat.shape == (3, 40) and pat.sum(1).tolist() == [10, 10, 10]
    assert pat[1, 10] and not pat[1, 9]


@pytest.fixture(scope="module")
def small_runs():
    sc = E.nes_scenario(per_cell=3, seed=2)
    U = len(sc["lb"].ues)
    pk = ftp3_traffic(U, 0.2, 4.0, 0.0, seed=2)
    out = {}
    for name, kw in dict(base={}, txru={"tx_ports": E.txru_subset((4, 8), (4, 4))},
                         power={"dl_power_offset_db": -6.0},
                         dtx={"cell_active": E.cell_dtx(21, 10.0, 2.5)}).items():
        out[name] = DuplexSimulation(**sc, traffic=pk, n_slots=400, seed=2, **kw).run()
    return out


def test_techniques_in_simulation(small_runs):
    b = small_runs["base"]
    assert b.activity["dl_prb"].shape == (400, 21) and b.activity["n_ports"] == 64
    t = small_runs["txru"]
    assert t.activity["n_ports"] == 32
    m = E.PowerModel()
    eb = E.energy(b, None, m)
    for k in ("txru", "power"):
        assert E.saving(E.energy(small_runs[k], None, m), eb) > 0
    d = small_runs["dtx"]
    on = d.activity["active"]
    assert not (d.activity["dl_prb"][~on] > 0).any()                     # nothing scheduled while off
    assert on.mean() == pytest.approx(0.25, abs=0.01)


def test_reference_cases():
    ref = E.reference_38864()
    cases = ref["cases"]
    tech = {c["technique"] for c in cases}
    assert tech == {"ssb_period", "ssb_number", "txru", "power"}
    sam = [c for c in cases if c["technique"] == "ssb_number"]
    assert len(sam) == 96 and {c["ru"] for c in sam} == {0.42, 0.24, 0.075, 0.02}
    catt = [c for c in cases if c["company"] == "CATT" and c["load"] == "zero"]
    assert [c["gain"] for c in catt] == [0.102, 0.727, 0.848]
    vals = {c["id"]: c["gain"] for c in cases}
    rows = E.compare_38864(vals)
    assert all(r["within"] for r in rows) and len(rows) == len(cases)


def test_power_trace():
    act, kinds = _idle(n=800)
    rep = E.energy(act, kinds, E.PowerModel(), trace=0)
    tr = rep.trace
    assert tr["power"].size == 800 * 14 and tr["symbol_ms"] == pytest.approx(0.5 / 14)
    # trace energy + transition energies = total energy
    e_tr = tr["power"].sum() * tr["symbol_ms"]
    assert e_tr <= rep.energy[0] + 1e-6 and set(np.unique(tr["state"])) <= {0, 1, 2, 3, 4}
    assert (tr["state"] == 0).sum() > 0                       # SSB symbols are active DL
    lim = E.energy(act, kinds, E.PowerModel(deepest="micro_sleep"))
    assert lim.total > rep.total and lim.time_ms[0, 3:].sum() == 0
