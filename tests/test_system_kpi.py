"""Propagon System module 4: KPI definitions (TR 36.814, ITU-R M.2410/M.2412, TR 38.838)."""
import math

import numpy as np
import pytest

from propagon.system import IMT2020, Network, SimulationResult, XRTraffic, harmonic_mean_cell_throughput, kpis
from propagon.system import link_budget, run_drops, run_loads, xr_capacity
from propagon.system.kpi import _quantiles, _union_length


def _result(delivered, packets=None, n_slots=1000, slot_s=1e-3, n_cells=2, bw=10e6, prb_use=0.5, tb=None):
    U = len(delivered)
    tb = tb or dict(ue=np.zeros(0, int), cell=np.zeros(0, int), slot=np.zeros(0, int), mcs=np.zeros(0, int),
                    tbs=np.zeros(0, int), n_prb=np.zeros(0, int), sinr_db=np.zeros(0), n_tx=np.zeros(0, int),
                    ok=np.zeros(0, bool))
    cfg = dict(bandwidth_hz=bw, n_cells=n_cells, full_buffer=packets is None)
    return SimulationResult("DL", n_slots, slot_s, np.zeros(U, int), np.asarray(delivered, float),
                            np.ones(U, int), np.full(U, 10), np.full(U, 1), np.zeros(U), tb, packets,
                            np.full(n_cells, prb_use), np.zeros(n_slots), cfg, {}, np.full(n_cells, prb_use))


def test_full_buffer_spectral_efficiency_m2410():
    # 2 cells, 10 MHz, 1 s: users deliver 10, 20, 30, 40 Mbit
    r = _result([10e6, 20e6, 30e6, 40e6])
    k = kpis(r)
    assert k.se_avg == pytest.approx(100e6 / (1.0 * 10e6 * 2))                    # M.2410-0 eq. 5
    assert np.allclose(k.normalized_throughput, [1.0, 2.0, 3.0, 4.0])           # eq. 4 with T_i = T
    assert k.se_user_p5 == pytest.approx(np.percentile([1, 2, 3, 4], 5))
    assert k.user_experienced_rate_bps == pytest.approx(10e6 * k.se_user_p5)    # eq. 3
    assert k.area_traffic_capacity(1e-4) == pytest.approx(1e-4 * 10e6 * 5.0)    # eq. 6
    assert k.served_cell_throughput_bps == pytest.approx(50e6)
    assert k.resource_utilization == pytest.approx(0.5) and k.initial_bler == pytest.approx(0.1)
    # two drops pool the users and average the cell metrics
    k2 = kpis([r, _result([0.0, 20e6, 30e6, 50e6])])
    assert k2.n_users == 8 and k2.se_avg == pytest.approx(200e6 / (2 * 10e6 * 2))
    # harmonic mean of the full-buffer cell throughput, TR 36.814 A.2.1.3.2 (no trimming with 4 users)
    assert harmonic_mean_cell_throughput(k) == pytest.approx(2 / np.mean(1 / np.array([10e6, 20e6, 30e6, 40e6])))


def test_imt2020_requirements_from_m2410():
    assert IMT2020["DenseUrban-eMBB"]["se_avg"] == dict(DL=7.8, UL=5.4)                 # Table 2
    assert IMT2020["InH-eMBB"]["se_user_p5"] == dict(DL=0.3, UL=0.21)                    # Table 1
    assert IMT2020["Rural-eMBB"]["se_user_p5"]["UL"] == 0.045
    assert IMT2020["DenseUrban-eMBB"]["user_experienced_rate"]["DL"] == 100e6           # Sec. 4.3
    c = kpis(_result([10e6, 20e6, 30e6, 40e6])).compare_imt2020("DenseUrban-eMBB")    # SE_avg 5.0, p5 1.15
    assert c["se_avg"]["requirement"] == 7.8 and c["se_avg"]["met"] is False
    assert c["se_user_p5"]["met"] is True and "user_experienced_rate" in c
    assert kpis(_result([10e6, 20e6, 30e6, 40e6])).compare_imt2020("Rural-eMBB")["se_avg"]["met"] is True


def test_files_upt_dropping_and_session_time():
    # 3 files for user 0: done after 0.1 s, dropped, still in transfer at the end; user 1 one file
    pk = dict(ue=np.array([0, 0, 0, 1]), t=np.array([0.0, 0.05, 0.9, 0.2]), bits=np.full(4, 1e6),
              pdb=np.full(4, np.inf), flow=np.zeros(4, int), names=["FTP"],
              done=np.array([0.1, np.nan, np.nan, 0.6]), dropped=np.array([False, True, False, False]),
              drop_t=np.array([np.nan, 0.5, np.nan, np.nan]), acked_bits=np.array([1e6, 0.4e6, 0.3e6, 1e6]))
    r = _result([1.7e6, 1e6], packets=pk)
    k = kpis(r)
    # TR 36.814: file size / transfer time; a dropped file counts with zero throughput
    assert sorted(k.upt_bps) == pytest.approx([0.0, 1e6 / 0.4, 1e7])
    assert k.files == dict(total=4, completed=2, dropped=1, unfinished=1, judged=0, within_pdb=None)
    # served data excludes the dropped file's bits (0.4 Mbit) but keeps the unfinished file's 0.3 Mbit
    assert k.served_cell_throughput_bps == pytest.approx((1e6 + 0.3e6 + 1e6) / (1.0 * 2))
    # active session time of user 0: [0, 0.1] U [0.05, 0.5] U [0.9, 1.0] = 0.6 s
    assert _union_length(np.array([0.0, 0.05, 0.9]), np.array([0.1, 0.5, 1.0])) == pytest.approx(0.6)
    assert sorted(k.normalized_throughput) == pytest.approx(sorted([1.7e6 / (0.6 * 10e6), 1e6 / (0.4 * 10e6)]))
    assert np.isinf(k.delay_s).sum() == 1 and np.isfinite(k.delay_s).sum() == 2   # unfinished file not judged
    # NCT against a full-buffer run of 50 Mbit/s per cell
    k_n = kpis(r, full_buffer=_result([10e6, 20e6, 30e6, 40e6]))
    assert k_n.nct == pytest.approx(k.served_cell_throughput_bps / 50e6)


def test_xr_satisfaction_and_capacity_tr38838():
    # user 0: 100 packets, 1 late -> 99 % within the PDB, which is not "more than 99 %"; user 1: all in time
    n = 100
    t = np.r_[np.arange(n) * 0.005, np.arange(n) * 0.005]
    delay = np.full(2 * n, 0.004)
    delay[3] = 0.02
    pk = dict(ue=np.r_[np.zeros(n, int), np.ones(n, int)], t=t, bits=np.full(2 * n, 1e4), pdb=np.full(2 * n, 0.01),
              flow=np.zeros(2 * n, int), names=["XR"], done=t + delay, dropped=np.zeros(2 * n, bool),
              drop_t=np.full(2 * n, np.nan), acked_bits=np.full(2 * n, 1e4))
    k = kpis(_result([1e6, 1e6], packets=pk))
    assert np.allclose(sorted(k.xr_success), [0.99, 1.0])
    assert k.satisfied_ues == pytest.approx(0.5)                  # Clause 7.2.1: more than X %
    assert kpis(_result([1e6, 1e6], packets=pk), xr_x=0.95).satisfied_ues == pytest.approx(1.0)
    assert k.files["within_pdb"] == pytest.approx(199 / 200)
    # capacity: largest UEs/cell with at least 90 % satisfied, interpolated (Clause 7.2.2)
    assert xr_capacity([2, 4, 6, 8], [1.0, 0.95, 0.85, 0.5]) == pytest.approx(5.0)
    assert xr_capacity([2, 4], [1.0, 0.97]) == 4.0
    assert math.isnan(xr_capacity([2, 4], [0.5, 0.2]))


def test_quantiles_with_failed_packets():
    q = _quantiles([1.0, 2.0, np.inf, np.inf], np.array([0.0, 1 / 3, 0.5, 1.0]))
    assert q[0] == 1.0 and q[1] == pytest.approx(2.0) and np.isinf(q[2]) and np.isinf(q[3])


def test_kpis_of_a_simulation():
    net = Network.hexagonal(isd=500, n_rings=1, wrap_around=True, fc=3.5e9, power_dbm=46)
    res = run_drops(net, n_drops=1, per_cell=2, seed=3, n_slots=80)
    k = kpis(res)
    s = k.summary()
    assert s["drops"] == 1 and s["users"] == 42 and s["cells"] == 21 and s["bandwidth_mhz"] == 20.0
    assert 0.5 < s["se_avg"] < 5 and 0 <= s["se_user_p5"] < s["se_avg"] * 5
    assert s["cell_throughput_mbps"] == pytest.approx(s["se_avg"] * 20, rel=1e-3)
    assert 0 < s["resource_utilization"] <= 1 and "upt_mbps" not in s
    assert "Average spectral efficiency" in k.table()
    x = run_drops(net, n_drops=1, per_cell=2, seed=3, n_slots=80, traffic=XRTraffic("CG", 8))
    kx = kpis(x)
    assert kx.xr_success is not None and 0 <= kx.satisfied_ues <= 1 and "xr" in kx.summary()


def test_nested_drops_keep_the_large_scale_state():
    net = Network.hexagonal(isd=500, n_rings=1, wrap_around=True, fc=3.5e9, power_dbm=46)
    full = net.drop_ues(n=3 * net.n_cells, seed=5)
    sub = full.subset(np.arange(0, len(full), 3))
    assert len(sub) == net.n_cells and np.array_equal(sub.position, full.position[::3])
    a = link_budget(net, sub, seed=5, spatial_consistency=True)
    b = link_budget(net, full, seed=5, spatial_consistency=True)
    assert np.array_equal(a.los, b.los[::3])                       # same LOS state and shadow fading
    assert np.allclose(a.lsp_z[..., 0], b.lsp_z[::3, :, 0])
    res = run_loads(net, [2, 1], seed=5, n_slots=40)
    assert sorted(res) == [1, 2] and len(res[1]) == 1
    assert len(res[1][0].delivered_bits) == 21 and len(res[2][0].delivered_bits) == 42
    with pytest.raises(ValueError):
        run_loads(net, [0, 2])
