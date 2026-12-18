"""Propagon Link 1.2 (Link 2.0 module 2): SS/PBCH blocks, cell search, beam management,
hybrid beamforming and near-field focusing."""
import numpy as np
import pytest

import propagon.link as L
from propagon import AntennaArray, xlmimo
from propagon.cdl import CDL, TDL
from propagon.link import beams as B
from propagon.link import ssb as S


# --- sequences, written out again from TS 38.211 7.4.2.2.1 and 7.4.2.3.1 --------------------------
def _mseq(init_rev, taps):
    x = list(reversed(init_rev))                 # init given as [x(6) .. x(0)]
    while len(x) < 127:
        i = len(x) - 7
        x.append(sum(x[i + t] for t in taps) % 2)
    return np.array(x)


def test_pss_and_sss_follow_the_spec_formulas():
    x = _mseq([1, 1, 1, 0, 1, 1, 0], (4, 0))
    x0 = _mseq([0, 0, 0, 0, 0, 0, 1], (4, 0))
    x1 = _mseq([0, 0, 0, 0, 0, 0, 1], (1, 0))
    n = np.arange(127)
    for n2 in range(3):
        assert np.array_equal(S.pss(n2), 1 - 2 * x[(n + 43 * n2) % 127])
        for n1 in (0, 111, 112, 335):
            m0, m1 = 15 * (n1 // 112) + 5 * n2, n1 % 112
            ref = (1 - 2 * x0[(n + m0) % 127]) * (1 - 2 * x1[(n + m1) % 127])
            assert np.array_equal(S.sss(n1, n2), ref)
    P = np.stack([S.pss(k) for k in range(3)])
    assert np.allclose(P @ P.T, 128 * np.eye(3) - 1)            # shifted m-sequences
    allsss = np.concatenate([S.sss(np.arange(336), k) for k in range(3)])
    assert len({tuple(r) for r in allsss.astype(int)}) == 1008
    assert S.cell_id(335, 2) == 1007 and S.split_cell_id(517) == (172, 1)
    with pytest.raises(ValueError):
        S.pss(3)


def test_pbch_dmrs_cinit_and_index():
    n = 517
    for i in range(8):
        assert S.pbch_dmrs_cinit(n, i) == 2 ** 11 * (i + 1) * (n // 4 + 1) + 2 ** 6 * (i + 1) + n % 4
    seqs = np.stack([S.pbch_dmrs(n, i) for i in range(8)])
    assert seqs.shape == (8, 144) and np.allclose(np.abs(seqs), 1)
    assert np.max(np.abs(seqs @ np.conj(seqs.T) - 144 * np.eye(8))) < 50
    assert S.i_ssb_bar(6, l_max=4, n_hf=1) == 6 and S.i_ssb_bar(13, l_max=64) == 5


def test_ssb_grid_follows_table_7_4_3_1_1():
    r = S.ssb_resources(6)                       # v = 2
    assert {k: v[0].size for k, v in r.items()} == {"pss": 127, "sss": 127, "zero": 130, "dmrs": 144, "pbch": 432}
    dk, dl = r["dmrs"]
    assert np.all(dk % 4 == 2) and set(dl.tolist()) == {1, 2, 3}
    assert np.all((dk[dl == 2] <= 46) | (dk[dl == 2] >= 194))
    pk, pl = r["pbch"]
    assert np.all(np.diff(pl) >= 0) and np.all(np.diff(pk[pl == 1]) > 0)     # first k, then l
    every = set()
    for k, l in r.values():
        every |= set(zip(k.tolist(), l.tolist()))
    assert len(every) == 127 + 127 + 130 + 144 + 432 == 240 * 4 - 0
    g = S.ssb_grid(6, i_ssb=3, pss_boost_db=3.0, rng=1)
    assert g.shape == (240, 4) and np.all(g[r["zero"]] == 0)
    assert np.isclose(np.mean(np.abs(g[r["pss"]]) ** 2), 10 ** 0.3)
    assert np.allclose(np.abs(g[r["pbch"]]), 1) and np.allclose(g[r["dmrs"]], S.pbch_dmrs(6, 3))


def test_mib_fields_come_from_ts38331():
    f = S.mib_fields()
    assert sum(w for _, w in f) == 24 and f[0] == ("message_choice", 1) and f[1] == ("systemFrameNumber", 6)
    b = S.mib_encode(sfn=0x2A7, scs_common=0, k_ssb=21, dmrs_type_a_position=1, coreset_zero=12,
                     search_space_zero=5, cell_barred=0, intra_freq_reselection=1)
    d = S.mib_decode(b)
    assert d["sfn_msb"] == 0x2A7 >> 4 and d["k_ssb"] == 21 % 16 and d["coreset_zero"] == 12
    assert d["search_space_zero"] == 5 and d["cell_barred"] == 0 and d["message_choice"] == 0


def test_pbch_payload_interleaver():
    G = L.tables.beam_tables()["pbch_interleaver"]
    assert sorted(G) == list(range(32)) and G[:4] == [16, 23, 18, 17]
    a = S.pbch_payload(np.zeros(24, np.int8), sfn=0b1011, half_frame=1)
    # SFN LSBs a-bar_{A..A+3} = 4th..1st LSB go to G(6..9) (after the 6 MIB SFN bits), HRF to G(10)
    assert [a[G[j]] for j in range(6, 10)] == [1, 0, 1, 1] and a[G[10]] == 1
    assert np.sum(a) == 4


@pytest.mark.parametrize("l_max", [4, 8, 64])
def test_bch_round_trip(l_max):
    rng = np.random.default_rng(l_max)
    for _ in range(4):
        nid, sfn, hf = int(rng.integers(0, 1008)), int(rng.integers(0, 1024)), int(rng.integers(0, 2))
        issb = int(rng.integers(0, l_max))
        mib = S.mib_encode(sfn=sfn, k_ssb=int(rng.integers(0, 16)), coreset_zero=int(rng.integers(0, 16)))
        bits = S.pbch_encode(mib, nid, sfn, hf, l_max, issb)
        assert bits.shape == (864,)
        r = S.pbch_decode(4.0 * (1 - 2 * bits.astype(float)), nid, l_max)
        assert bool(r.crc_ok) and np.array_equal(r.mib_bits, mib)
        assert int(r.sfn) == sfn and int(r.half_frame) == hf
        if l_max == 64:
            assert int(r.ssb_index_msb) == issb >> 3
    # PBCH scrambling: descrambling with another cell's sequence breaks the CRC
    sc = S.pbch_scrambling(nid, issb, l_max) ^ S.pbch_scrambling(nid + 1, issb, l_max)
    r = S.pbch_decode(4.0 * (1 - 2 * (bits ^ sc).astype(float)), nid, l_max)
    assert not bool(r.crc_ok)


def test_candidate_positions_of_ts38213():
    expect = {("A", 2.0, False, True): 4, ("A", 3.5, False, True): 8, ("A", 5.5, True, True): 10,
              ("B", 3.0, False, True): 4, ("B", 3.5, False, True): 8, ("C", 1.8, False, False): 4,
              ("C", 2.5, False, False): 8, ("C", 2.5, False, True): 4, ("C", 5.5, True, True): 20,
              ("D", 28.0, False, True): 64, ("E", 28.0, False, True): 64, ("F", 60.0, False, True): 64,
              ("G", 66.0, False, True): 64}
    for (case, fc, shared, paired), n in expect.items():
        c = S.ssb_candidates(case, fc, shared, paired)
        assert c.size == n, (case, fc)
        t = S.ssb_times(case, fc, shared, paired)
        assert np.all(np.diff(t) > 0) and t[-1] < 5e-3
    assert list(S.ssb_candidates("A", 2.0)) == [2, 8, 16, 22]
    assert list(S.ssb_candidates("B", 3.5)[:5]) == [4, 8, 16, 20, 32]
    with pytest.raises(ValueError):
        S.ssb_candidates("E", 60.0)                  # FR2-1 only
    with pytest.raises(ValueError):
        S.ssb_candidates("B", 5.0, shared_spectrum=True)
    assert np.isclose(S.ssb_times("A", 2.0, half_frame=1)[0] - S.ssb_times("A", 2.0)[0], 5e-3)


@pytest.mark.parametrize("scs,l_max,n_rx", [(30, 8, 1), (120, 64, 2), (15, 4, 1)])
def test_cell_search_finds_everything(scs, l_max, n_rx):
    rng = np.random.default_rng(scs)
    for _ in range(3):
        nid, issb, sfn, hf = int(rng.integers(0, 1008)), int(rng.integers(0, l_max)), int(rng.integers(0, 1024)), 1
        mib = S.mib_encode(sfn=sfn)
        bits = S.pbch_encode(mib, nid, sfn, hf, l_max, issb)
        x, car, k0 = S.ssb_waveform(nid, scs, 2, issb, l_max, hf, bits)
        off = int(rng.integers(0, 300))
        y = np.concatenate([np.zeros(off), x, np.zeros(100)])
        cfo = 0.3 * car.scs
        y = y * np.exp(2j * np.pi * cfo * np.arange(y.size) / car.sample_rate)
        y = L.awgn(np.stack([y] * n_rx), 5.0, rng=rng)
        res = S.cell_search(y, car, k0, l_max)
        assert res.n_id_cell == nid
        assert res.timing == off + car.symbol_starts(1)[2] + car.cp_samples(1)
        assert abs(res.cfo_hz - cfo) < 0.02 * car.scs
        assert res.ssb_index == issb and res.half_frame == hf
        assert bool(res.pbch.crc_ok) and res.pbch.mib()["sfn"] == sfn


def test_cell_search_rates_rise_with_snr():
    st = S.run_cell_search(snr_db=(-14, 0), trials=30, rng=3)
    assert st.success[1] >= 0.95 and st.success[0] <= 0.3
    assert np.all(st.success <= st.cell_id + 1e-12)
    st = S.run_cell_search(snr_db=(3,), trials=20, channel=TDL.from_3gpp("C", 300e-9), n_rx=2, cfo=0.2, rng=4)
    assert st.success[0] >= 0.9


# --- beams --------------------------------------------------------------------------------------
FC = 28e9
TX = AntennaArray(rows=8, cols=8, polarization="V", element="3gpp")
UE = AntennaArray(rows=1, cols=4, polarization="V")


def test_grid_beams_point_where_they_should():
    cb = B.grid_beams(TX, FC, 8, 2, (-60, 60), (90, 120))
    assert cb.n_beams == 16 and np.allclose(np.linalg.norm(cb.weights, axis=0), 1)
    a = B.array_response(TX, FC, cb.zenith, cb.azimuth)                     # (B, S)
    assert np.allclose(np.abs(np.sum(a * cb.weights.T, axis=1)) ** 2, 64)  # full array gain
    assert np.allclose(np.diff(cb.u[:8]), np.diff(cb.u[:8])[0])            # uniform in sin(az)
    wide = B.grid_beams(TX, FC, 8, 1, active=(2, 2))
    assert np.count_nonzero(np.abs(wide.weights[:, 0]) > 0) == 4
    az = np.linspace(-90, 90, 721)
    def hpbw(w):
        g = B.beam_gain(TX, FC, w, 90.0, az)[:, 0]
        return np.ptp(az[g >= g.max() / 2])
    nb = B.grid_beams(TX, FC, 1, 1, (0, 0))
    assert hpbw(B.grid_beams(TX, FC, 1, 1, (0, 0), active=(8, 2)).weights[:, 0]) > 3 * hpbw(nb.weights[:, 0])
    g0 = B.beam_gain(TX, FC, nb.weights[:, 0], 90.0, 0.0)
    assert np.isclose(10 * np.log10(g0[0]), 8 + 10 * np.log10(64), atol=0.05)   # 8 dBi element
    q = B.grid_beams(TX, FC, 8, 1, phase_bits=2).weights
    ph = np.angle(q[np.abs(q) > 0]) / (np.pi / 2)
    assert np.allclose(ph, np.round(ph))


def test_beam_channel_matches_frequency_response():
    ch = CDL.from_3gpp("B", 50e-9).channel(FC, tx_array=TX, rx_array=UE, rng=1)
    f = np.linspace(-5e6, 5e6, 7)
    tx, rx = B.grid_beams(TX, FC, 4, 1), B.grid_beams(UE, FC, 3, 1)
    h = B.beam_channel(ch, tx, rx, f)[0]
    H = B.channel_freq(ch, f)[0]
    assert np.allclose(h, np.einsum("uq,kus,sb->kqb", rx.weights, H, tx.weights))


def test_rsrp_measurement_and_report_mapping():
    rng = np.random.default_rng(0)
    h = (rng.standard_normal(127) + 1j * rng.standard_normal(127)) / np.sqrt(2)
    est = B.measure_rsrp(np.broadcast_to(h, (4000, 127)), 0.0, rng, group=1)
    assert abs(np.mean(est) / np.mean(np.abs(h) ** 2) - 1) < 0.02          # unbiased per RE
    flat = np.repeat(h[:11], 12)[:127]                                     # flat within each RB
    est = B.measure_rsrp(np.broadcast_to(flat, (4000, 127)), -5.0, rng)
    assert abs(np.mean(est) / (10 ** -0.5 * np.mean(np.abs(flat) ** 2)) - 1) < 0.03
    assert np.std(est) < np.std(B.measure_rsrp(np.broadcast_to(flat, (4000, 127)), -5.0, rng, group=1))
    assert list(B.rsrp_code([-141, -140.5, -140, -139.01, -45, -44, -30])) == [16, 16, 17, 17, 112, 113, 113]
    assert np.allclose(B.rsrp_value([17, 112]), [-139.5, -44.5])
    assert list(B.diff_rsrp_code([0, -1.99, -2, -3.9, -29.9, -30, -50])) == [0, 0, 1, 1, 14, 15, 15]
    rep = B.l1_rsrp_report([-90.2, -85.3, -99.0, -86.9, -120.0], 3)
    assert list(rep.indices) == [1, 3, 0] and rep.rsrp_code == 71
    assert list(rep.diff_codes) == [0, 2]
    assert rep.bits == 3 * 3 + 7 + 2 * 4
    assert abs(rep.rsrp_dbm[0] - -85.3) <= 0.5
    with pytest.raises(ValueError):
        B.l1_rsrp_report([-90.0], 5)


def test_beam_management_p1_p2_p3():
    rng = np.random.default_rng(7)
    ssb = B.grid_beams(TX, FC, 8, 2, (-60, 60), (90, 120), active=(4, 4))
    narrow = B.grid_beams(TX, FC, 32, 8, (-60, 60), (80, 130))
    ue = B.grid_beams(UE, FC, 8, 1, (-90, 90))
    g = []
    for _ in range(12):
        m = CDL.from_3gpp("D", 30e-9).scale_angles(mean_aod=float(rng.uniform(-45, 45)), mean_zod=100.0,
                                                    mean_aoa=float(rng.uniform(-50, 50)), mean_zoa=90.0)
        r = B.beam_management(m.channel(FC, tx_array=TX, rx_array=UE, rng=rng), ssb, narrow, ue, snr_db=0.0, rng=rng)
        g.append([r.gain_db[k] for k in ("p1", "p2", "p3", "exhaustive", "optimum")])
        assert r.gain_db["exhaustive"] <= r.gain_db["optimum"] + 1e-9
        assert r.resources["p1"] == 16 * 8 and r.resources["exhaustive"] == 256 * 8
        assert r.report.indices.size == 4 and r.choice["csirs"] in r.choice["candidates"]
    g = np.array(g)
    assert np.median(g[:, 1] - g[:, 0]) > 3            # narrow beams beat the wide SSB beams
    assert np.median(g[:, 3] - g[:, 2]) < 0.5          # P1-P2-P3 almost matches the exhaustive search
    assert np.median(g[:, 4]) > 10 * np.log10(64 * 4) - 3


def test_hybrid_precoding():
    rng = np.random.default_rng(2)
    ue = AntennaArray(rows=2, cols=4, polarization="V")
    m = CDL.from_3gpp("C", 100e-9).scale_angles(mean_aod=10.0, mean_zod=100.0, mean_aoa=-20.0, mean_zoa=90.0)
    ch = m.channel(FC, tx_array=TX, rx_array=ue, rng=rng)
    H = B.channel_freq(ch, (np.arange(32) - 16) * 360e3)[0]
    H = H / np.sqrt(np.mean(np.abs(H) ** 2))
    snr = (-20.0, 0.0)
    F, W = B.svd_beamforming(H, 2)
    s = np.linalg.svd(H, compute_uv=False)[:, :2]
    ref = [np.mean(np.sum(np.log2(1 + 10 ** (x / 10) / 2 * s ** 2), axis=1)) for x in snr]
    assert np.allclose(B.spectral_efficiency(H, F, W, snr), ref)
    dt = B.grid_beams(TX, FC, 32, 8, (-60, 60), (80, 130))
    dr = B.grid_beams(ue, FC, 16, 4, (-90, 90), (45, 135))
    se = {}
    for meth in ("omp", "beams", "subarray"):
        r = B.hybrid_precoding(H, 2, 4, dt, dr, method=meth)
        assert np.allclose(np.linalg.norm(r.F, axis=(1, 2)) ** 2, 2)
        assert np.allclose(np.abs(r.F_rf[np.abs(r.F_rf) > 0]), np.abs(r.F_rf[np.abs(r.F_rf) > 0]).max())
        se[meth] = B.spectral_efficiency(H, r.F, r.W, snr)
    dig = B.spectral_efficiency(H, F, W, snr)
    for meth, v in se.items():
        assert np.all(v <= dig + 1e-9) and np.all(v > 0.75 * dig), meth
    q = B.hybrid_precoding(H, 2, 4, dt, dr, method="omp", phase_bits=1)
    assert np.all(B.spectral_efficiency(H, q.F, q.W, snr) < se["omp"])
    sub = B.hybrid_precoding(H, 1, 4, method="subarray")
    assert np.count_nonzero(sub.F_rf) == 64 and sub.W_rf.shape == (8, 8)


def test_near_field_focusing_and_polar_codebook():
    N = 256
    pos = B.ula_positions(N, FC)
    arr = AntennaArray(rows=1, cols=N, fc=FC)
    d_r = xlmimo.rayleigh_distance(arr)
    assert np.isclose(d_r, 2 * (N - 1) ** 2 * (0.5 * B.C0 / FC) ** 2 / (B.C0 / FC))
    far = 1e7 * np.array([np.cos(0.3), np.sin(0.3), 0.0])
    a_sph = B.spherical_response(pos, FC, far)
    a_pw = np.exp(2j * np.pi * FC / B.C0 * pos @ (far / np.linalg.norm(far)))
    assert np.allclose(a_sph, a_pw, atol=1e-3)
    st, r = B.polar_codebook(N, FC, rho_min=3.0)
    assert np.sum(np.isinf(r)) == N and np.all(r[~np.isinf(r)] >= 3.0)
    assert np.allclose(st[:N], (2 * np.arange(N) - N + 1) / N)
    A = np.conj(B.spherical_response(pos, FC, B.polar_points(st, r))) / np.sqrt(N)
    Af = A[np.isinf(r)]
    st2, r2 = B.polar_codebook(N, FC, rho_min=3.0, oversample=2)
    A2 = np.conj(B.spherical_response(pos, FC, B.polar_points(st2, r2))) / np.sqrt(N)
    for dist, ang in ((4.0, 0.0), (8.0, 0.35), (15.0, -0.5), (60.0, 0.2)):
        x = dist * np.array([np.cos(ang), np.sin(ang), 0.0])
        a = B.spherical_response(pos, FC, x)
        assert np.isclose(np.abs(B.focus_beam(pos, FC, x) @ a) ** 2 / N, 1.0)
        best = np.max(np.abs(A @ a) ** 2) / N
        assert 10 * np.log10(best) > -5.0, (dist, ang)                # straddle loss of the grid
        assert 10 * np.log10(np.max(np.abs(A2 @ a) ** 2) / N) > -3.0, (dist, ang)
        if dist < d_r / 20:
            assert np.max(np.abs(Af @ a) ** 2) / N < 0.5 * best     # far-field beams lose focus
