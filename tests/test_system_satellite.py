"""Single-satellite multi-beam system simulation (TR 38.821 Sec. 6.1.1.3)."""
import numpy as np
import pytest

from propagon.ntn_calibration import run_ntn_calibration
from propagon.system.satellite import (OLLA_REF_SLOTS, STUDY_CASES, SatelliteConfig, SatelliteSimulation,
                                       compare_38821_sls, reference_38821_sls, sls_tables)


def test_config_derived_values():
    c = SatelliteConfig(case=14)
    assert (c.orbit, c.band, c.terminal, c.frf) == ("LEO-1200", "S", "Handheld", 1)
    assert (c.bandwidth, c.scs, c.n_prb, c.n_rx) == (30.0, 15.0, 160, 2)
    assert c.slot_s == pytest.approx(1e-3)
    assert c.rtt == pytest.approx(41.77e-3)
    assert c.harq_rtt_slots == 42 + c.processing_slots
    assert c.n_processes == c.harq_rtt_slots                 # RTT / T_slot: never limiting
    assert SatelliteConfig(case=14, harq_processes=16).n_processes == 16
    k = SatelliteConfig(case=2)                              # GEO Ka, reuse option 2 = FRF 3
    assert (k.orbit, k.band, k.frf, k.bandwidth, k.scs, k.n_prb) == ("GEO", "Ka", 3, 100.0, 120.0, 66)
    assert k.slot_s == pytest.approx(0.125e-3)
    assert k.rtt == pytest.approx(541.46e-3)
    assert SatelliteConfig(case=3).bandwidth == 200.0        # reuse option 3: FRF 2 with polarization
    with pytest.raises(ValueError):
        SatelliteConfig(interference="some")
    with pytest.raises(ValueError):
        SatelliteConfig(case=99)


def test_reference_tables():
    assert reference_38821_sls(1, 20).tolist() == [0.96, 2.7, 4.93]
    assert reference_38821_sls(15, 50).tolist() == [0.31, 0.6, 0.9]
    assert reference_38821_sls(14, 20, "nomor").tolist() == [0.2, 0.31, 0.44]
    assert reference_38821_sls(3, 20) is None
    t = sls_tables()
    assert sorted(int(c) for c in t["huawei"]["ue_throughput_mbps"]) == list(STUDY_CASES)
    assert t["max_rtt_ms_transparent"] == {"GEO": 541.46, "LEO-600": 25.77, "LEO-1200": 41.77}
    assert t["nomor"]["bandwidth_mhz_per_frf"]["Ka"]["3"] == [100.0]


@pytest.mark.parametrize("case", [9, 10, 1])
def test_geometry_reproduces_calibration(case):
    """With every user LOS, no shadowing or fading and one receive branch the
    drop is the TR 38.821 calibration geometry of propagon.ntn_calibration."""
    sim = SatelliteSimulation(SatelliteConfig(case=case, los="los", shadowing=False, fading=False,
                                              rx_branches=1, ue_per_beam=60), seed=3)
    ref = run_ntn_calibration(case, ue_per_beam=200, seed=1)
    g = np.percentile(sim.geometry_sinr_db(), (5, 50, 95))
    assert np.max(np.abs(g - ref.percentiles("sinr"))) < 0.3
    cl = np.percentile(sim.coupling_loss, (5, 50, 95))
    assert np.max(np.abs(cl - ref.percentiles("coupling_loss"))) < 0.3
    assert np.all(sim.serving < 19)


def test_same_satellite_fading_cancels_in_sir():
    """Signal and intra-satellite interference share the propagation path:
    without noise the SINR does not depend on the small-scale fading."""
    sim = SatelliteSimulation(SatelliteConfig(case=9, ue_per_beam=4), seed=2)
    sim.snr0 = sim.snr0 * 1e12
    a, g0 = sim.sinr(), sim.gain.copy()
    rng = np.random.default_rng(1)
    for _ in range(300):
        sim._step_fading(rng)
    b = sim.sinr()
    assert np.max(np.abs(10 * np.log10(sim.gain / g0))) > 1.0    # the fading did change
    np.testing.assert_allclose(a, b, rtol=1e-6)
    np.testing.assert_allclose(a, np.broadcast_to(1.0 / sim.crel.sum(1)[:, None], a.shape), rtol=1e-6)


def test_tr38811_rural_drop():
    sim = SatelliteSimulation(SatelliteConfig(case=1, ue_per_beam=40), seed=5)
    assert 0.85 < sim.los.mean() < 0.99                     # rural, ~45 deg: P_LOS 0.929-0.935
    assert sim.n_sb >= 1
    vsat_los = sim.los
    assert np.allclose(sim.gain[vsat_los], 1.0)              # a VSAT dish keeps only the direct path
    hh = SatelliteSimulation(SatelliteConfig(case=9, ue_per_beam=10), seed=5)
    assert hh.dynamic and hh.cfg.n_rx == 2
    assert 1.5 < hh.gain.mean() < 2.5                        # two branches combined


def test_served_throughput_matches_offered_load():
    """At a stable load every user's served throughput averages the offered
    file rate (Little): mean served = rate x file size (less files still in
    flight at the end)."""
    sim = SatelliteSimulation(SatelliteConfig(case=10, ue_per_beam=6), seed=1)
    rate = 0.08
    r = sim.run(rate=rate, n_slots=20000)
    offered = r.files_offered * 4e6 / r.duration_s / sim.U / 1e6
    assert r.served_mbps.mean() == pytest.approx(offered, rel=0.08)
    assert r.files_completed >= 0.9 * r.files_offered
    assert 0.0 < r.resource_utilization < 0.6
    assert r.upt_mbps.size == r.files_completed and np.all(r.upt_mbps > 0)
    assert 0.02 < r.first_bler < 0.35


def test_harq_processes_limit_peak_rate():
    """Few HARQ processes stall a long round trip: per-file throughput falls."""
    base = dict(case=14, ue_per_beam=2, n_slots=12000)
    r_all = SatelliteSimulation(SatelliteConfig(**base), seed=4).run(rate=0.05)
    r_two = SatelliteSimulation(SatelliteConfig(harq_processes=2, **base), seed=4).run(rate=0.05)
    assert np.median(r_two.upt_mbps) < 0.25 * np.median(r_all.upt_mbps)
    # two TBs per round trip at most
    sim = SatelliteSimulation(SatelliteConfig(harq_processes=2, **base), seed=4)
    peak = 2 * sim.tbs_full.max() / (sim.cfg.harq_rtt_slots * sim.cfg.slot_s) / 1e6
    assert np.max(r_two.upt_mbps) <= peak * 1.01


def test_load_interference_beats_full_at_low_load():
    base = dict(case=9, ue_per_beam=5, n_slots=12000)
    lo = SatelliteSimulation(SatelliteConfig(interference="load", **base), seed=6).run(rate=0.05)
    hi = SatelliteSimulation(SatelliteConfig(interference="full", **base), seed=6).run(rate=0.05)
    assert lo.se_used > 1.3 * hi.se_used
    assert np.median(lo.upt_mbps) > np.median(hi.upt_mbps)


def test_outer_loop_scaled_to_round_trip():
    """Long round trips scale the outer-loop step (8 / D) so the first-
    transmission BLER settles near the target instead of oscillating."""
    sim = SatelliteSimulation(SatelliteConfig(case=6, ue_per_beam=3, interference="full",
                                              n_slots=16000), seed=7)
    assert sim.cfg.harq_rtt_slots > OLLA_REF_SLOTS
    r = sim.run(rate=2.0)
    assert 0.03 < r.first_bler < 0.2
    assert r.residual_bler < 0.02


def test_calibrate_hits_target_ru():
    sim = SatelliteSimulation(SatelliteConfig(case=10, ue_per_beam=6, resource_utilization=0.3,
                                              interference="full", n_slots=24000), seed=8)
    r = sim.run()
    assert r.resource_utilization == pytest.approx(0.3, rel=0.25)
    cmp = compare_38821_sls(r)
    assert cmp["ru_target"] == 20 and len(cmp["ratio"]) == 3
    assert compare_38821_sls(r, "nomor") is None             # Nomor gives case 14 only
    s = r.summary()
    assert s["case"] == 10 and len(s["served_mbps"]) == 3


def test_sinr_map_matches_geometry():
    sim = SatelliteSimulation(SatelliteConfig(case=9), seed=1)
    m = sim.sinr_map(25, aspect=1.5)
    z, beam = m["sinr_db"], m["beam"]
    assert z.shape == beam.shape == (25, 38) and len(m["x_km"]) == 38 and len(m["y_km"]) == 25
    assert np.all(np.isnan(z[beam < 0])) and np.all(np.isfinite(z[beam >= 0]))
    assert set(np.unique(beam[beam >= 0])) == set(range(sim.n_inner))
    assert m["beam_km"].shape == (sim.n_inner, 2) and len(m["beam_color"]) == sim.n_inner
    # LOS geometry over the beams spans what the users' calibration-like SINR spans (FRF 1: about -3 to +1 dB)
    lo, hi = np.nanpercentile(z, [5, 95])
    assert -4.5 < lo < -2.0 and 0.0 < hi < 2.0
    assert m["x_km"][-1] == pytest.approx(1.5 * m["y_km"][-1], rel=1e-6)
