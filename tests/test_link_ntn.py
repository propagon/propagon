"""Propagon Link 3.0 module 4: satellite links (TS 38.108, service link, pre-compensation)."""
import numpy as np
import pytest

from propagon.link import ntn
from propagon.link.conformance import check_frc, pusch_slot, run_harq
from propagon.link.dmrs import slot_grid
from propagon.link.estimation import (
    estimate_bundle,
    estimate_channel,
    estimate_frequency_offset,
)


def test_requirements_parsed():
    rs = ntn.pusch_requirements()
    assert len(rs) == 32
    kinds = {k: sum(r.kind == k for r in rs) for k in ("throughput", "repetition", "bundling")}
    assert kinds == {"throughput": 16, "repetition": 8, "bundling": 8}
    for r in rs:
        assert r.rv_sequence == (0, 2, 3, 1)
        assert r.n_tx == 1 and r.n_rx in (1, 2)
        if r.kind == "repetition":
            assert r.aggregation == 2 and r.target_bler == 0.01 and r.fraction is None
            assert r.frc.name.startswith("G-FR1-NTN-A3A")
        elif r.kind == "bundling":
            assert r.aggregation == (4 if r.scs_khz == 15 else 8) and r.bundling and r.fraction == 70
            assert r.frc.n_rb == 6
        else:
            assert r.aggregation == 1 and not r.bundling and r.fraction == 70
    r = ntn.pusch_requirements("8.2.4.2-1", n_rx=2)[0]
    assert r.snr_db == -8.5 and r.channel == "NTN-TDLA100-200"
    assert ntn.pusch_requirements("8.2.1.2-1", channel="NTN-TDLC5-200", n_rx=1)[0].snr_db == 1.6


def test_frcs_reproduced():
    fs = ntn.frcs()
    assert len(fs) == 8
    for f in fs:
        for k, (spec, ours) in check_frc(f).items():
            assert spec == ours, (f.name, k, spec, ours)


def test_ntn_channels():
    tdl, fd = ntn.ntn_channel("NTN-TDLC5-200")
    d, _p, k = tdl.taps()
    assert fd == 200.0 and d.size == 2
    assert 10 * np.log10(k[0]) == pytest.approx(-0.6 + 8.9, abs=1e-9)       # LOS over diffuse, tap 1
    assert tdl.rms_delay_spread() == pytest.approx(5e-9, rel=0.01)
    tdl, fd = ntn.ntn_channel("NTN-TDLA100-200")
    assert np.allclose(tdl.taps()[0], [0, 110e-9, 285e-9])
    assert tdl.rms_delay_spread() == pytest.approx(100e-9, rel=0.01)


def test_service_link_geometry():
    from propagon.ntn import satellite_doppler_hz, satellite_pass

    link = ntn.service_link(600e3, 2e9, max_elevation_deg=60, min_elevation_deg=10, step_s=5.0, heading_deg=30)
    assert link.elevation_deg.max() == pytest.approx(60, abs=1e-3)           # the UE stands 1.5 m up
    assert link.elevation_deg.min() >= 10 - 1e-3
    tr = satellite_pass(600e3, link.times, 60, heading_deg=30)
    p = link.geometry(link.times)[0]
    assert np.allclose(np.asarray(tr.positions), p, atol=1e-6)
    h = 1e-3
    a = ntn.service_link(600e3, 2e9, times=link.times + h, max_elevation_deg=60, heading_deg=30)
    b = ntn.service_link(600e3, 2e9, times=link.times - h, max_elevation_deg=60, heading_deg=30)
    assert np.allclose((a.distance_m - b.distance_m) / (2 * h), link.range_rate_mps, atol=1e-5)
    assert np.allclose((a.range_rate_mps - b.range_rate_mps) / (2 * h), link.range_accel_mps2, atol=1e-6)
    # an overhead pass: the Doppler at the horizon end is TR 38.811 6.9.2's
    over = ntn.service_link(600e3, 2e9, times=[0.0, ntn.visible_time(600e3, 90, 10)])
    assert over.elevation_deg[-1] == pytest.approx(10, abs=1e-3)
    assert abs(over.doppler_hz[-1]) == pytest.approx(float(satellite_doppler_hz(2e9, 10.0, 600e3)), rel=1e-3)
    assert over.doppler_hz[0] == pytest.approx(0, abs=1e-6)                 # closest approach
    assert over.doppler_hz[-1] < 0                                           # receding


def test_precompensation():
    link = ntn.service_link(600e3, 2e9, step_s=2.0)
    assert ntn.precompensate(link).summary()["max_abs_cfo_hz"] == pytest.approx(0, abs=1e-6)
    T = 0.1
    held = ntn.precompensate(link, update_interval_s=T)
    rate = np.max(np.abs(link.doppler_rate_hz_s))
    assert held.summary()["max_abs_cfo_hz"] == pytest.approx(rate * T, rel=0.01)
    drift = 2 * np.max(np.abs(link.range_rate_mps)) * T / 299_792_458.0
    assert held.summary()["max_abs_timing_us"] == pytest.approx(drift * 1e6, rel=0.01)
    lin = ntn.precompensate(link, update_interval_s=T, hold="linear")
    assert lin.summary()["max_abs_cfo_hz"] < 0.01 * held.summary()["max_abs_cfo_hz"]
    osc = ntn.precompensate(link, frequency_error_ppm=0.1)
    assert np.allclose(osc.residual_cfo_hz, 200.0)
    moving = ntn.service_link(600e3, 2e9, step_s=2.0, ue_velocity=(30.0, 0, 0))
    unknown = ntn.precompensate(moving, ue_velocity_known=False).summary()["max_abs_cfo_hz"]
    assert 150 < unknown < 2e9 * 30 / 299_792_458.0 + 1e-6
    assert ntn.precompensate(moving).summary()["max_abs_cfo_hz"] < 1e-6
    noisy = ntn.precompensate(link, gnss_error_m=10, ephemeris_error_m=10, rng=3).summary()
    assert 0 < noisy["max_abs_cfo_hz"] < 5 and noisy["max_abs_timing_us"] < 0.2


def test_harq_round_trip():
    reg = ntn.harq_round_trip(600e3, 30.0, payload="regenerative")
    tra = ntn.harq_round_trip(600e3, 30.0, payload="transparent")
    from propagon.ntn import slant_range

    assert reg["rtt_s"] == pytest.approx(2 * slant_range(30.0, 600e3) / 299_792_458.0)
    assert tra["rtt_s"] > 2.5 * reg["rtt_s"]
    assert reg["processes_needed"] == int(np.ceil(reg["rtt_s"] / 1e-3)) + 8
    assert tra["share"][32] == 1.0 and tra["share"][16] == pytest.approx(16 / tra["processes_needed"])
    geo = ntn.harq_round_trip(35786e3, 30.0)
    assert geo["rtt_s"] > 0.5 and geo["share"][32] < 0.1
    assert ntn.harq_round_trip(600e3, 30.0, scs_khz=30)["processes_needed"] > tra["processes_needed"]


def _bundle_slots(cfo, fd=5.0, snr_db=10.0, K=4, seed=0):
    req = ntn.pusch_requirements("8.2.5.2-1", n_rx=1)[0]
    car, ch = pusch_slot(req.frc, mapping="A")
    sg = slot_grid(car, ch)
    tdl, _ = ntn.ntn_channel("NTN-TDLA100-200")
    rng = np.random.default_rng(seed)
    slot_s = 1e-3
    t_sym = car.symbol_times(1, where="centre")
    times = np.concatenate([s * slot_s + t_sym for s in range(K)])
    c = tdl.channel(times=times, max_doppler=fd, n_rx=2, n_tx=1, rng=rng).coeff
    c = c * np.exp(2j * np.pi * cfo * times)[:, None, None, None]
    from propagon.link import channel as _ch
    from propagon.link.conformance import _freq_response
    from propagon.link.modulation import modulate, random_bits

    f = car.subcarrier_frequencies()
    ys, Hs = [], []
    n0 = 10 ** (-snr_db / 10)
    for a in range(K):
        H = _freq_response(c[a * 14:(a + 1) * 14], tdl.taps()[0], f)
        x = modulate(random_bits(sg.n_data_re * 2, rng), "qpsk")
        grid = sg.map(x[None])
        y = _ch.apply_channel_freq(grid, H)
        w = rng.standard_normal((2,) + y.shape)
        ys.append(y + np.sqrt(n0 / 2) * (w[0] + 1j * w[1]))
        Hs.append(H)
    return sg, ys, Hs


def test_frequency_offset_estimate():
    for cfo in (0.0, 150.0, -300.0):
        sg, ys, _ = _bundle_slots(cfo, snr_db=15.0, seed=1)
        ests = [estimate_channel(y, sg, occasions=True) for y in ys]
        assert estimate_frequency_offset(ests, sg, [0, 1, 2, 3]) == pytest.approx(cfo, abs=6.0)
        one = estimate_frequency_offset(ests[:1], sg, [0])                  # within one slot only
        assert one == pytest.approx(cfo, abs=40.0)


def test_bundle_with_offset():
    def nmse(est, Hs):
        e = [np.mean(np.abs(x.H[..., 0] - H[..., 0])[x.H[..., 0] != 0] ** 2) for x, H in zip(est, Hs)]
        return 10 * np.log10(np.mean(e))

    sg, ys, Hs = _bundle_slots(0.0, snr_db=0.0, seed=2)
    per_slot = nmse([estimate_channel(y, sg) for y in ys], Hs)
    b0 = estimate_bundle(ys, sg, [0, 1, 2, 3], 5.0)
    bundle = nmse(b0, Hs)
    assert bundle < per_slot - 1.5                                          # slow channel: bundling helps
    # the same slots with a 200 Hz offset on everything received (signal and noise rotate alike)
    t = sg.carrier.symbol_times(1, where="centre")
    rot = [np.exp(2j * np.pi * 200.0 * (a * 1e-3 + t)) for a in range(4)]
    ys2 = [y * r[None, None, :] for y, r in zip(ys, rot)]
    Hs2 = [H * r[:, None, None, None] for H, r in zip(Hs, rot)]
    ignored = nmse(estimate_bundle(ys2, sg, [0, 1, 2, 3], 5.0), Hs2)
    known = estimate_bundle(ys2, sg, [0, 1, 2, 3], 5.0, frequency_offset=200.0)
    est = estimate_bundle(ys2, sg, [0, 1, 2, 3], 5.0, frequency_offset="estimate")
    assert ignored > per_slot + 3                                           # the offset breaks the bundle
    for a in range(4):                                                      # exactly the offset-free filter, rotated
        assert np.allclose(known[a].H * np.conj(rot[a])[:, None, None, None], b0[a].H, atol=1e-10)
    assert nmse(known, Hs2) == pytest.approx(bundle, abs=1e-6)
    assert nmse(est, Hs2) < bundle + 0.5 and est[0].frequency_offset == pytest.approx(200.0, abs=15.0)


def test_aggregation_and_offset_in_harq():
    req = ntn.pusch_requirements("8.2.4.2-1", n_rx=2)[0]
    car, ch = pusch_slot(req.frc, mapping="A")
    r = run_harq(car, ch, req.frc.qm, req.frc.rate, [-10.0, 0.0], channel=ntn.ntn_channel(req.channel), n_rx=2,
                 n_tb=12, rng=1, rv_sequence=req.rv_sequence, aggregation=2)
    assert r.settings["aggregation"] == 2 and r.settings["rv"][:4] == [0, 2, 3, 1]
    assert r.throughput[1] == 1.0 and r.residual_bler[1] == 0.0
    assert r.throughput[0] <= r.throughput[1]
    b = ntn.pusch_requirements("8.2.5.2-1", n_rx=2)[0]
    car, ch = pusch_slot(b.frc, mapping="A")
    kw = {"channel": (ntn.ntn_channel(b.channel)[0], 5.0), "n_rx": 2, "n_tb": 10, "rng": 2, "rv_sequence": b.rv_sequence,
              "aggregation": 4, "bundling": True}
    bad = run_harq(car, ch, b.frc.qm, b.frc.rate, [3.0], cfo_hz=250.0, **kw)
    good = run_harq(car, ch, b.frc.qm, b.frc.rate, [3.0], cfo_hz=250.0, frequency_offset="estimate", **kw)
    assert good.throughput[0] >= 0.9 and bad.throughput[0] < 0.5
    assert good.settings["cfo_hz"] == 250.0 and good.settings["frequency_offset"] == "estimate"


def test_validate_one_row():
    req = ntn.pusch_requirements("8.2.1.2-1", n_rx=2, channel="NTN-TDLC5-200")[0]
    v = ntn.validate(req, n_tb=20, coarse_tb=10, rng=4)
    assert v.passed and v.margin_db > 0.5
    assert v.metric == "throughput" and v.as_dict()["requirement"]["frc"] == "G-FR1-NTN-A3-1"
