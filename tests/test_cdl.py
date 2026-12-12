"""TR 38.901 Clause 7.7 link-level models (CDL/TDL), TS 36.104 EPA/EVA/ETU,
TR 37.885 V2X CDLs."""
import numpy as np
import pytest

from propagon import AntennaArray, arrayant
from propagon import cdl as C


def test_tables_are_normalised_and_tdl_matches_cdl():
    for m in C.MODELS:
        c, t = C.CDL.from_3gpp(m), C.TDL.from_3gpp(m)
        assert c.rms_delay_spread() == pytest.approx(100e-9, rel=0.01)
        assert t.rms_delay_spread() == pytest.approx(100e-9, rel=0.01)
        f = c.to_tdl()                         # Sec. 7.7.4 with isotropic filters
        n = min(len(f.delays), len(t.delays))
        assert np.allclose(f.powers_db[:n], t.powers_db[:n] - 10 * np.log10(
            (10 ** (t.powers_db / 10)).sum()), atol=1e-9)
        assert np.allclose(f.delays[:-1], t.delays[:-1])   # TDL-E's last tap is 0.01 off in the spec


def test_scale_factors_match_table_7_7_5_1_1():
    tab = C.tables()["angle_scale_factors"]
    for m in C.MODELS:
        c = C.CDL.from_3gpp(m)
        for kind, rows in tab[m].items():
            for desired, s in rows:
                x = c.scale_factor(kind, desired)
                if s is None:
                    assert x is None
                else:
                    tol = 0.025 if (m, kind) == ("D", "aoa") else 2e-4   # D/AOA 30 deg sits on a maximum
                    assert x == pytest.approx(s, abs=tol), (m, kind, desired)


def test_angle_scaling_and_translation():
    c = C.CDL.from_3gpp("A", asd=10, asa=45, zsa=10, zsd=3, mean_aoa=30, mean_zod=95)
    for k, v in (("aod", 10), ("aoa", 45), ("zoa", 10), ("zod", 3)):
        assert c.angle_spread(k) == pytest.approx(v, abs=1e-6)
    assert c.mean("aoa") == pytest.approx(30, abs=1e-6)
    assert c.mean("zod") == pytest.approx(95, abs=1e-6)
    d = C.CDL.from_3gpp("D", asa=20, keep_los=True)      # eq. 7.7-6 keeps the LOS angle
    assert C.wrap180(d.aoa[0] - C.CDL.from_3gpp("D").aoa[0]) == pytest.approx(0, abs=1e-9)
    with pytest.raises(ValueError):
        C.CDL.from_3gpp("D", asa=45)                      # "N/A" in Table 7.7.5.1-1


def test_k_factor_and_delay_renormalisation():
    for m in "DE":
        for k in (-3.0, 5.0, 20.0):
            c = C.CDL.from_3gpp(m, delay_spread=300e-9, k_factor_db=k)
            assert c.k_factor_db() == pytest.approx(k, abs=1e-9)
            assert c.rms_delay_spread() == pytest.approx(300e-9, rel=1e-9)
    with pytest.raises(ValueError):
        C.TDL.from_3gpp("A", k_factor_db=3)


def test_cdl_channel_power_doppler_and_arrays():
    c = C.CDL.from_3gpp("C", delay_spread=300e-9)
    p = [np.sum(np.abs(c.channel(3.5e9, rng=s).coeff[0]) ** 2) for s in range(600)]
    assert np.mean(p) == pytest.approx(1.0, abs=0.04)
    bs = AntennaArray(rows=2, cols=2, polarization="X", element="3gpp")
    ue = AntennaArray(rows=1, cols=2, polarization="VH")
    v = 30 / 3.6
    ch = c.channel(3.5e9, bs, ue, speed=v, times=np.arange(50) * 1e-4, rng=1)
    assert ch.coeff.shape == (50, 4, 8, c.n_clusters)
    fd = v * 3.5e9 / 299792458.0
    assert np.all(np.abs(ch.path_info["doppler"]) <= fd + 1e-9)
    pa = arrayant.generate("3gpp-3d", M=2, N=2, pol=3)
    assert c.channel(3.5e9, pa, None, rng=3).coeff.shape[1:3] == (1, pa.n_ports)
    # a LOS model: the specular path is deterministic apart from Doppler
    d = C.CDL.from_3gpp("D")
    a, b = d.channel(3.5e9, rng=1).coeff[0, 0, 0, 0], d.channel(3.5e9, rng=2).coeff[0, 0, 0, 0]
    assert a == pytest.approx(b)


def test_spatial_filter_and_window():
    c = C.CDL.from_3gpp("B")
    f = c.spatial_filter(tx_filter=("rect", 30), rx_filter=("sector", 65, 20))
    assert f.powers.sum() == pytest.approx(1.0) and len(f.delays) < c.n_clusters
    assert f.rms_delay_spread() < c.rms_delay_spread()
    w = c.window(200e-9)
    assert w.delays_s.max() <= 200e-9 and w.powers.sum() == pytest.approx(1.0)
    # pointing at an arbitrary direction with an isotropic filter changes nothing
    g = c.spatial_filter(tx_pointing=(90, 45))
    assert np.allclose(g.powers, c.powers)


def test_tdl_fading_statistics():
    t = C.TDL.from_3gpp("D", delay_spread=30e-9)
    ch = t.channel(3.5e9, speed=10, times=np.arange(40000) * 1e-3, rng=2)
    pw = np.mean(np.abs(ch.coeff[:, 0, 0, :]) ** 2, 0)
    _, ref, kk = t.taps()
    assert np.allclose(pw[:3], ref[:3], rtol=0.08)
    m = np.abs(ch.coeff[:, 0, 0, 0]) ** 2                  # moment-based K estimate
    g, v = m.mean(), m.var()
    k = np.sqrt(g * g - v) / (g - np.sqrt(g * g - v))
    assert 10 * np.log10(k) == pytest.approx(13.3, abs=0.5)
    assert 10 * np.log10(kk[0]) == pytest.approx(13.3, abs=0.05)


def test_lte_profiles_and_correlation():
    epa = C.TDL.from_3gpp("EPA")
    assert epa.delays_s[-1] == pytest.approx(410e-9)
    assert C.TDL.from_3gpp("ETU").delays_s[-1] == pytest.approx(5000e-9)
    R = C.correlation_36104(4, 0.9)
    assert R[0, 1] == pytest.approx(0.9 ** (1 / 9)) and R[0, 2] == pytest.approx(0.9 ** (4 / 9))
    Re, Ru = C.lte_correlation("medium", 2, 2)
    assert Re[0, 1] == pytest.approx(0.9) and Ru[0, 1] == pytest.approx(0.3)
    ch = C.TDL.from_3gpp("EVA").channel(n_rx=2, n_tx=2, rx_corr=Ru, tx_corr=Re, max_doppler=70,
                                        times=np.arange(20000) * 1e-3, rng=4)
    g = ch.coeff[:, :, :, 0]
    r_tx = np.mean(g[:, 0, 0] * g[:, 0, 1].conj()) / np.mean(np.abs(g[:, 0, 0]) ** 2)
    assert abs(r_tx) == pytest.approx(0.9, abs=0.05)


def test_v2x_cdls_and_dual_mobility():
    for m in C.V2X_MODELS:
        c = C.CDL.from_3gpp("V2X-" + m)
        assert c.is_los == (m != "Urban-NLOS")
        assert c.delays_s[1] >= 0
    c = C.CDL.from_3gpp("V2X-Highway-LOS")
    lam = 299792458.0 / 5.9e9
    ch = c.channel(5.9e9, speed=30, direction=(0, 90), tx_speed=30, tx_direction=(180, 90), rng=1)
    # LOS ray: AOA = -180 (behind the RX moving +x), AOD = 0 (ahead of the TX moving -x)
    assert ch.path_info["doppler"][0] == pytest.approx(-60 / lam)
    ch2 = c.channel(5.9e9, scatterer_speed=20, mobile_fraction=1.0, rng=1)
    assert np.any(np.abs(ch2.path_info["doppler"][1:]) > 0)
