"""Propagon System module 2: network fast fading and traffic models."""
import numpy as np
import pytest

from propagon.antenna import AntennaArray
from propagon.system import Network, link_budget
from propagon.system.calibration import calibrate_full, config1_bs_array
from propagon.system.fading import NetworkChannel
from propagon.system.traffic import (FTPModel1, FTPModel2, FTPModel3, FullBuffer, Packets, PeriodicTraffic, XRTraffic,
                                     mixed_arrivals)


def _channel(fast=True, n_prb=12, seed=2):
    net = Network.preset("38.901-UMa", fc=6e9)
    arr = config1_bs_array(6e9)
    for c in net.cells:
        c.antenna = arr
    u = net.drop_ues(1, seed=seed)
    lb = link_budget(net, u, seed=seed, release=18)
    return NetworkChannel(lb, n_sites=3, ue_antenna=AntennaArray(1, 1, "X", "omni", fc=6e9), seed=3,
                          release=18, fast_antennas=fast, scs=15e3, n_prb=n_prb)


def test_shapes_and_port_pattern_accuracy():
    a, b = _channel(False), _channel(True)
    Ha, Hb = a.response(0.001), b.response(0.001)
    assert len(Ha) == 57 and Ha[0].shape == (9, 12, 2, 4)      # 3 sites x 3 sectors, 12 RBs, 2 UE x 4 BS ports
    err = [np.linalg.norm(x - y) / np.linalg.norm(x) for x, y in zip(Ha, Hb)]
    assert np.max(err) < 0.01


def test_wideband_power_tracks_large_scale():
    ch = _channel(True, n_prb=24)
    lb = ch.lb
    wb = ch.wideband_power_db(port=None, rx_sum=False)
    u = np.arange(len(lb.ues))
    s = lb.serving
    # all-port wideband gain vs large-scale path gain + port-0 gain: same mean within a few dB
    d = wb[u, s] - lb.coupling_db[u, s]
    assert abs(np.median(d)) < 6.0
    assert np.isnan(wb).sum() == wb.size - sum(len(x) for x in ch.links)


def test_doppler_and_time_variation():
    ch = _channel(True, n_prb=4)
    h0 = ch.response(0.0, users=[0])[0]
    h1 = ch.response(1e-4, users=[0])[0]
    h2 = ch.response(0.2, users=[0])[0]
    c01 = abs(np.vdot(h0, h1)) / np.linalg.norm(h0) / np.linalg.norm(h1)
    c02 = abs(np.vdot(h0, h2)) / np.linalg.norm(h0) / np.linalg.norm(h2)
    assert c01 > 0.99 and c02 < c01
    assert ch.residual_dbm().shape == (57,)


def test_full_calibration_38901():
    r = calibrate_full("UMa", 6e9, n_ue=300, drops=2, seed=5, n_prb=16)
    assert abs(r["coupling_loss"]["median_error_db"]) < 2.0
    assert abs(r["sir"]["median_error_db"]) < 1.5
    assert r["sir"]["max_error_db"] < 3.5


def test_xr_traffic_statistics():
    m = XRTraffic("VR", rate_mbps=30.0)
    assert m.mean_bytes == pytest.approx(30e6 / 60 / 8)
    p = m.arrivals(200, 2.0, seed=1)
    b = p.bits / 8
    assert b.min() >= 0.5 * m.mean_bytes and b.max() <= 1.5 * m.mean_bytes
    assert b.mean() == pytest.approx(m.mean_bytes, rel=0.01)
    assert b.std() / m.mean_bytes == pytest.approx(0.105, rel=0.05)
    assert np.all(p.pdb == 0.010)
    assert p.offered_bps(2.0, 200) == pytest.approx(30e6, rel=0.03)
    # jitter: arrivals of one user stay in order and within +/-4 ms of the frame grid
    t = np.sort(p.t[p.ue == 3])
    assert np.all(np.diff(t) > 0)
    k = np.round((t - t[0]) * 60)
    dev = (t - t[0]) - k / 60
    assert np.abs(dev).max() <= 0.0081
    assert XRTraffic("CG").pdb_ms == 15.0
    d = XRTraffic("AR", dual_eye=True, size_model="optional")
    assert d.packet_rate == 120 and d.size_params() == (0.04, 0.88, 1.12)


def test_ftp_models():
    p = FTPModel3(rate=2.0).arrivals(100, 10.0, seed=1)
    assert len(p) == pytest.approx(2000, rel=0.1) and np.all(p.bits == 4e6)
    assert np.all(np.diff(p.t) >= 0)
    p1 = FTPModel1(rate=0.5, file_bytes=0.5e6).arrivals(500, 20.0, seed=2, n_cells=57)
    assert len(p1) == pytest.approx(0.5 * 57 * 20, rel=0.1)
    m2 = FTPModel2()
    p2 = m2.arrivals(50, 100.0, seed=3)
    assert len(np.unique(p2.ue)) == len(p2)               # one first request per user
    assert m2.next_arrival(1.0, np.random.default_rng(0)) > 1.0
    assert FullBuffer().full_buffer and len(FullBuffer().arrivals(5, 1.0)) == 0


def test_periodic_and_mixed():
    pose = PeriodicTraffic.pose_ul()
    assert pose.direction == "UL" and pose.offered_bps_per_ue() == pytest.approx(200e3)
    au = PeriodicTraffic.audio(0.756)
    assert au.size_bytes == pytest.approx(0.756e6 * 10 / 1000 / 8)
    mix = mixed_arrivals([XRTraffic("VR"), au], 20, 1.0, seed=1, groups=[np.arange(10), np.arange(10, 20)])
    assert set(np.unique(mix.ue[mix.flow == 0])) <= set(range(10))
    assert set(np.unique(mix.ue[mix.flow == 1])) <= set(range(10, 20))
    assert len(mix.names) == 2
    assert mix.direction == "DL" and mix.flow_dir == ["DL", "DL"]
    both = mixed_arrivals([XRTraffic("AR"), pose], 5, 0.5, seed=2)
    assert both.direction == "mixed" and both.flow_dir == ["DL", "UL"]
    dl, ul = both.only("DL"), both.only("UL")
    assert len(dl) + len(ul) == len(both) and np.all(dl.flow == 0) and np.all(ul.flow == 1)
    assert ul.direction == "UL" and np.all(np.diff(ul.t) >= 0)


def test_named_flows():
    p = Packets.concat([FTPModel3(5.0).arrivals(4, 2.0, seed=1).named("files"),
                        PeriodicTraffic.pose_ul().arrivals(4, 2.0, seed=2).named("pose"),
                        FTPModel3(5.0, 1e5).arrivals(4, 2.0, seed=3).named("uploads", "UL")])
    assert p.names == ["files", "pose", "uploads"] and p.flow_dir == ["DL", "UL", "UL"] and p.direction == "mixed"
    both = p.only("UL").named("up")                       # several flows become one
    assert both.names == ["up"] and both.flow_dir == ["UL"] and not both.flow.any()
    assert len(both) == np.sum(p.flow > 0) and both.bits.sum() == p.bits[p.flow > 0].sum()
    with pytest.raises(ValueError):
        p.named("both directions")


def test_time_series_and_custom_frequencies():
    ch = _channel(True, n_prb=8)
    ts = np.array([0.0, 1e-3, 2.5e-3])
    Hs = ch.response(ts, users=[0, 5])
    assert Hs[0].shape == (3, 9, 8, 2, 4)
    for i, t in enumerate(ts):
        H1 = ch.response(t, users=[0, 5])
        for a, b in zip(Hs, H1):
            assert np.allclose(a[i], b, rtol=1e-10, atol=1e-14)
    f = np.array([-1e6, 0.0, 2.5e6])
    Hf = ch.response(0.0, users=[0], freqs=f)[0]
    assert Hf.shape == (9, 3, 2, 4)
    H_prb = ch.response(0.0, users=[0])[0]
    Hc = ch.response(0.0, users=[0], freqs=ch.f_prb)[0]
    assert np.allclose(Hc, H_prb)
    r = calibrate_full("InH", 6e9, n_ue=24, seed=1, n_prb=4, keep=True)
    assert len(r["values"]["sir"]) == r["n"] and len(r["serving"]) == len(r["channel"].lb.ues)
