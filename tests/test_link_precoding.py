"""Propagon Link 1.1 (Link 2.0 module 1): TS 38.214 CSI codebooks, PMI / rank selection, precoded link."""
import math

import numpy as np
import pytest

import propagon.link as L
from propagon import AntennaArray
from propagon.cdl import CDL, TDL
from propagon.link import precoding as pc


def _v(p, l, m):
    """v_{l,m} written out from 5.2.2.2.1: entry n1 N2 + n2 = exp(j 2 pi (l n1 / (O1 N1) + m n2 / (O2 N2)))."""
    return np.array([np.exp(2j * np.pi * (l * a / (p.o1 * p.n1) + (m * b / (p.o2 * p.n2) if p.n2 > 1 else 0)))
                     for a in range(p.n1) for b in range(p.n2)])


def _cdl_drops(n, n_rb=24, rx=None, seed=0):
    car = L.Carrier(scs_khz=30, n_rb=n_rb)
    tx = AntennaArray(rows=2, cols=4, polarization="X", element="3gpp")
    rx = rx or AntennaArray(rows=1, cols=2, polarization="X")
    cdl = CDL.from_3gpp("C", delay_spread=100e-9)
    perm = L.port_order(tx)
    out = []
    for k in range(n):
        ch = cdl.channel(3.5e9, tx_array=tx, rx_array=rx, rng=np.random.default_rng(seed + k))
        H = L.frequency_channel(ch, car, 1)[0][6::12][:, :, perm]
        out.append(H / np.sqrt(np.mean(np.abs(H) ** 2)))
    return out


# --- tables and layouts -------------------------------------------------------------------------
def test_panel_layouts_follow_table_5_2_2_2_1_2():
    assert pc.panel(4) == pc.Panel(2, 1, 4, 1)
    assert pc.panel(8) == pc.Panel(2, 2, 4, 4) and pc.panel(8, (4, 1)) == pc.Panel(4, 1, 4, 1)
    assert [(q.n1, q.n2) for q in pc.panels(32)] == [(4, 4), (8, 2), (16, 1)]
    assert all(q.ports == P for P in (4, 8, 12, 16, 24, 32) for q in pc.panels(P))
    assert len(pc.csi_tables()["panel"]) == 13
    with pytest.raises(ValueError):
        pc.panel(6)
    with pytest.raises(ValueError):
        pc.panel(8, (8, 1))
    # ports of a 2 x 4 cross-polarised array: polarisation, then column, then row
    tx = AntennaArray(rows=2, cols=4, polarization="X")
    assert L.port_order(tx).tolist() == [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]
    assert pc.array_panel(tx) == pc.panel(16, (4, 2))
    with pytest.raises(ValueError):
        L.port_order(AntennaArray(rows=2, cols=2, polarization="V"))


def test_enhanced_type2_tables():
    t = pc.csi_tables()
    assert t["etype2_param"][5] == [6, 4, "1/2", "1/4", "1/2"]
    assert t["etype2_param"][6][3] is None                       # paramCombination 7: no 3-4 layers
    assert np.allclose(t["etype2_p1"][1:], [2 ** (-(15 - k) / 4) for k in range(1, 16)])
    assert np.allclose(t["etype2_p2"], [2 ** (-(7 - k) / 2) for k in range(8)])
    assert t["type2_k2"] == {"2": 4, "3": 4, "4": 6}
    par = pc.etype2_parameters(6, 1, 13)
    assert par == {"L": 4, "p": 0.5, "beta": 0.5, "M": 7, "K0": 28}      # M = ceil(13/2), K0 = ceil(0.5*8*7)
    assert pc.etype2_parameters(6, 3, 13)["M"] == 4
    with pytest.raises(ValueError):
        pc.etype2_parameters(7, 3, 13)


def test_subbands_and_precoding_units():
    assert pc.subband_sizes(52) == [4, 8] and pc.subband_sizes(100) == [8, 16] and pc.subband_sizes(273) == [16, 32]
    with pytest.raises(ValueError):
        pc.subband_sizes(20)
    sb = pc.subbands(30, 8, start=3)                 # 5.2.1.4: first 8 - 3 % 8 = 5 PRBs, last (3 + 30) % 8 = 1
    assert [s.size for s in sb] == [5, 8, 8, 8, 1] and np.array_equal(np.concatenate(sb), np.arange(30))
    assert [s.size for s in pc.subbands(32, 8)] == [8, 8, 8, 8]
    assert [s.size for s in pc.subbands(10, None)] == [10]
    u = pc.etype2_units(30, 8, R=2, start=3)         # first subband: 3 % 8 < 4 -> 4 - 3 = 1 and 4 PRBs
    assert [x.size for x in u] == [1, 4, 4, 4, 4, 4, 4, 4, 1]
    u = pc.etype2_units(30, 8, R=2, start=6)         # 6 % 8 >= 4: one unit; last 1 + 35 % 8 = 4 <= 4: one unit
    assert [x.size for x in u] == [2, 4, 4, 4, 4, 4, 4, 4]
    assert np.array_equal(np.concatenate(u), np.arange(30))


# --- Type I ------------------------------------------------------------------------------------
def test_type1_two_ports_is_table_5_2_2_2_1_1():
    W = pc.type1_codebook(2, 1).W
    assert np.allclose(W[:, :, 0] * np.sqrt(2), [[1, 1], [1, 1j], [1, -1], [1, -1j]])
    W2 = pc.type1_codebook(2, 2).W
    assert np.allclose(W2 * 2, [[[1, 1], [1, -1]], [[1, 1], [1j, -1j]]])


@pytest.mark.parametrize("P", [4, 8, 12, 16, 24, 32])
def test_type1_codebooks_have_unit_power_and_orthogonal_layers(P):
    for q in pc.panels(P):
        for v in range(1, min(8, P) + 1):
            for mode in (1, 2):
                if mode == 2 and v > 2 and mode != 1:
                    pass
                cb = pc.type1_codebook(q, v, mode=mode)
                G = np.conj(np.swapaxes(cb.W, 1, 2)) @ cb.W
                assert np.allclose(G, np.eye(v) / v, atol=1e-12), (P, q, v, mode)
                r = pc.type1_ranges(q, v, mode)
                assert cb.size == math.prod(len(x) for x in r)


def test_type1_entries_match_the_spec_formulas():
    p = pc.panel(8)                                  # (2, 2), (4, 4)
    W = pc.type1_precoder(p, 1, 3, 5, 0, 2)          # mode 1: [v; phi_n v] / sqrt(P), phi_2 = -1
    v = _v(p, 3, 5)
    assert np.allclose(W[:, 0], np.concatenate([v, -v]) / np.sqrt(8))
    W = pc.type1_precoder(p, 1, 1, 2, 0, 13, mode=2)  # mode 2, N2 > 1: i2 = 13 -> (2 i11 + 1, 2 i12 + 1, n = 1)
    v = _v(p, 3, 5)
    assert np.allclose(W[:, 0], np.concatenate([v, 1j * v]) / np.sqrt(8))
    W = pc.type1_precoder(p, 2, 2, 1, 3, 1)          # N1 = N2: i13 = 3 -> (k1, k2) = (O1, O2)
    a, b = _v(p, 2, 1), _v(p, 6, 5)
    assert np.allclose(W, np.block([[a[:, None], b[:, None]], [1j * a[:, None], -1j * b[:, None]]]) / 4)
    q = pc.panel(16, (8, 1))                         # P >= 16, 3 layers: half beams with theta_p co-phasing
    W = pc.type1_precoder(q, 3, 5, 0, 2, 1)
    t = np.exp(2j * np.pi * 2 * 5 * np.arange(4) / 32)[:, None]
    th, f = np.exp(1j * np.pi * 2 / 4), 1j
    ref = np.block([[t, t, t], [th * t, -th * t, th * t], [f * t, f * t, -f * t], [f * th * t, -f * th * t, -f * th * t]])
    assert np.allclose(W, ref / np.sqrt(48))
    q = pc.panel(12, (3, 2))                         # 7 layers, N1 > 2, N2 = 2: (l, l+O1, l, l+O1; m, m, m+O2, m+O2)
    W = pc.type1_precoder(q, 7, 1, 3, 0, 1)
    a, b, c, d = _v(q, 1, 3), _v(q, 5, 3), _v(q, 1, 7), _v(q, 5, 7)
    col = lambda x: x[:, None]
    ref = np.block([[col(a), col(a), col(b), col(c), col(c), col(d), col(d)],
                    [1j * col(a), -1j * col(a), 1j * col(b), col(c), -col(c), col(d), -col(d)]])
    assert np.allclose(W, ref / np.sqrt(84))
    assert pc.type1_ranges(q, 7, 1)[1] == range(4)   # i12 = 0 .. N2 O2 / 2 - 1


def test_type1_pmi_search_is_exhaustive():
    rng = np.random.default_rng(3)
    H = (rng.standard_normal((12, 2, 8)) + 1j * rng.standard_normal((12, 2, 8))) / np.sqrt(2)
    n0 = 0.1
    units = pc.subbands(12, 4)
    rep = pc.select_type1(H, n0, 2, pc.panel(8), units=units)
    cb = pc.type1_codebook(8, 2)
    r = np.stack([pc.rate(H[u][:, None], cb.W[None], n0).sum(axis=0) for u in units])     # (units, K)
    key = [tuple(x) for x in cb.i1]
    best = max(set(key), key=lambda k: sum(max(r[s, j] for j in range(cb.size) if key[j] == k) for s in range(3)))
    assert (rep.i1["i11"], rep.i1["i12"], rep.i1["i13"]) == best
    for s in range(3):
        j = [j for j in range(cb.size) if key[j] == best]
        assert rep.i2[s] == cb.i2[j[int(np.argmax(r[s, j]))]]
    assert np.isclose(rep.rate, sum(r[s, j].max() for s in range(3) for j in [[j for j in range(cb.size) if key[j] == best]]))
    assert rep.bits == sum(cb.bits()[:1]) + 3 * cb.bits()[1]
    wb = pc.select_type1(H, n0, 2, pc.panel(8), units=units, wideband_i2=True)
    assert np.isclose(wb.rate, r.sum(axis=0).max())


def test_type1_finds_a_codebook_beam():
    p = pc.panel(16, (4, 2))
    w = pc.type1_precoder(p, 1, 9, 3, 0, 3)[:, 0]
    H = np.tile(np.conj(w)[None, None], (6, 1, 1))                  # one receive antenna, H = w^H
    rep = pc.select_type1(H, 1.0, 1, p)
    assert (rep.i1["i11"], rep.i1["i12"], rep.i2[0]) == (9, 3, 3)
    assert np.isclose(rep.rate, pc.svd_precoder(H, 1).rate)


# --- Type II and enhanced Type II ---------------------------------------------------------------
def test_type2_rebuilds_a_channel_on_its_grid():
    p = pc.panel(16, (4, 2))
    q1, q2, n1, n2 = 1, 2, np.array([3, 0]), np.array([0, 1])   # in the order of n = N1 n2 + n1 (3, 4)
    B = pc._basis(p, q1, q2, n1, n2)                             # (16, 4): 2 beams x 2 polarisations
    x = np.array([1.0, np.sqrt(0.5) * np.exp(1j * np.pi / 4), np.sqrt(0.25) * np.exp(3j * np.pi / 4), 0])
    h = np.conj(B @ x)
    H = np.tile(h[None, None], (8, 1, 1))
    rep = pc.type2_report(H, 0.1, 1, p, beams=2, n_psk=8)
    assert (rep.i1["q1"], rep.i1["q2"]) == (q1, q2)
    assert rep.i1["n1"] == n1.tolist() and rep.i1["n2"] == n2.tolist()
    assert rep.i1["k1"][0] == [7, 6, 5, 0] and rep.i1["i13"] == [0]
    w = rep.W[0][:, 0]
    assert np.isclose(abs(np.vdot(w, np.conj(h))) / np.linalg.norm(h), 1, atol=1e-12)
    assert np.isclose(rep.rate, pc.svd_precoder(H, 1, n0=0.1).rate)
    # 2 layers: unit power, orthogonal-ish columns; payload counts
    H2 = _cdl_drops(1)[0]
    r2 = pc.type2_report(H2, 0.1, 2, pc.panel(16, (4, 2)), units=pc.subbands(24, 4))
    assert np.allclose(np.linalg.norm(r2.W, axis=(1, 2)), 1) and r2.W.shape == (6, 16, 2)
    assert r2.bits > 2 * (3 + 3 * 7)
    with pytest.raises(ValueError):
        pc.type2_report(H2, 0.1, 3)


def test_enhanced_type2_rebuilds_a_channel_on_its_grid():
    p = pc.panel(8)                                              # (2, 2): L = 4 takes all four beams
    N3, n3a = 8, 3
    B = pc._basis(p, 2, 1, np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1]))
    # strongest beam 0 only at f = 0 (its phase is then the same in every unit); others use f = 0 and n3 = 3
    W2 = np.zeros((8, 2), complex)
    W2[0, 0] = 1
    # the coefficients at f = 0 and at n3 sit on different beams, so every unit's precoder has
    # the same norm and the unit-norm eigenvectors keep the two-tap structure exactly
    W2[1] = [0, 2 ** -1.5 * np.exp(2j * np.pi * 10 / 16)]
    W2[2] = [0.5 * np.exp(2j * np.pi * 3 / 16), 0]
    W2[5] = [2 ** -1.25 * np.exp(2j * np.pi * 7 / 16), 0]                  # other polarisation
    W2[6] = [0, 2 ** -1.75 * np.exp(2j * np.pi * 1 / 16)]
    y = np.exp(2j * np.pi * np.outer(np.arange(N3), [0, n3a]) / N3)
    H = np.stack([np.conj(B @ (W2 @ y[t]))[None] for t in range(N3)])   # (N3 PRBs, 1, 8)
    units = [np.array([t]) for t in range(N3)]
    rep = pc.etype2_report(H, 0.1, 1, p, param_combination=6, units=units)
    assert (rep.i1["q1"], rep.i1["q2"]) == (2, 1) and rep.i1["M"] == 4 and rep.i1["K0"] == 16
    assert rep.i1["n3"][0][:1] == [0] and n3a in rep.i1["n3"][0]
    assert rep.i1["k1"][0] == [15, 10]                # other polarisation: its strongest, 2^-1.25
    f = rep.i1["n3"][0].index(n3a)
    assert rep.i1["k2"][0][6][f] == 6 and rep.i1["c"][0][1][f] == 10 and sum(map(sum, rep.i1["bitmap"][0])) == 5
    for t in range(N3):
        w, h = rep.W[t][:, 0], H[t, 0]
        assert np.isclose(abs(np.vdot(w, np.conj(h))) / np.linalg.norm(h), 1, atol=1e-9)
    assert np.isclose(rep.rate, pc.svd_precoder(H, 1, units, n0=0.1).rate)


def test_codebooks_rank_against_the_unquantised_precoder():
    n0 = 0.1
    res = {}
    for H in _cdl_drops(4):
        units = pc.subbands(24, 4)
        for v in (1, 2):
            res.setdefault(("id", v), []).append(pc.csi_report(H, n0, v, pc.CSIConfig(codebook="identity")).rate)
            res.setdefault(("t1", v), []).append(pc.select_type1(H, n0, v, pc.panel(16, (4, 2)), units=units).rate)
            res.setdefault(("t2", v), []).append(pc.type2_report(H, n0, v, pc.panel(16, (4, 2)), units=units).rate)
            res.setdefault(("e2", v), []).append(pc.etype2_report(H, n0, v, pc.panel(16, (4, 2)), units=units).rate)
            res.setdefault(("svd", v), []).append(pc.svd_precoder(H, v, units, n0).rate)
    m = {k: float(np.mean(x)) / 24 for k, x in res.items()}
    for v in (1, 2):
        assert m[("id", v)] + 1 < m[("t1", v)] < m[("t2", v)] <= m[("svd", v)] + 1e-9
        assert m[("t1", v)] < m[("e2", v)] <= m[("svd", v)] + 1e-9
        assert m[("e2", v)] > 0.96 * m[("svd", v)] and m[("t2", v)] > 0.97 * m[("svd", v)]


def test_rank_selection():
    rng = np.random.default_rng(5)
    H = (rng.standard_normal((8, 4, 4)) + 1j * rng.standard_normal((8, 4, 4))) / np.sqrt(2)
    rr = pc.select_rank(H, 1e-3, pc.CSIConfig(codebook="svd", prg=None))
    assert rr.rank == 4 and set(rr.rates) == {1, 2, 3, 4}
    assert pc.select_rank(H, 10.0, pc.CSIConfig(codebook="svd", prg=None)).rank == 1   # low SNR: one layer
    h1 = H[:, :1]                                                  # one receive antenna: rank 1
    assert pc.select_rank(h1, 0.01, pc.CSIConfig(codebook="type1")).rank == 1
    assert pc.select_rank(H, 1e-3, pc.CSIConfig(codebook="type2")).rates.keys() == {1, 2}
    # enhanced Type II with paramCombination 7 or 8 (32 ports only) has no p_v for 3 or 4 layers
    H32 = (rng.standard_normal((24, 4, 32)) + 1j * rng.standard_normal((24, 4, 32))) / np.sqrt(2)
    cfg = pc.CSIConfig(codebook="etype2", subband_size=4, param_combination=7)
    assert pc.select_rank(H32, 1e-3, cfg).rates.keys() == {1, 2}
    assert pc.select_rank(H32, 1e-3, pc.CSIConfig(codebook="etype2", subband_size=4)).rates.keys() == {1, 2, 3, 4}


def test_zero_forcing_precoders():
    rng = np.random.default_rng(7)
    H = (rng.standard_normal((3, 8)) + 1j * rng.standard_normal((3, 8))) / np.sqrt(2)
    W = pc.zf_precoder(H)
    G = H @ W
    assert np.allclose(G - np.diag(np.diag(G)), 0, atol=1e-12) and np.isclose(np.linalg.norm(W), 1)
    Ws = pc.zf_precoder(H, power="stream")
    assert np.allclose(np.linalg.norm(Ws, axis=0), 1 / np.sqrt(3))
    assert np.allclose(pc.rzf_precoder(H, 1e-12), W, atol=1e-9)
    Wr = pc.rzf_precoder(H, 1.0)
    G = np.abs(H @ Wr) ** 2
    assert np.all(G.sum(axis=1) > np.diag(G))                     # RZF leaves some interference at low SNR


# --- the precoded link ------------------------------------------------------------------------
def _link_setup():
    car = L.Carrier(scs_khz=30, n_rb=24)
    tx = AntennaArray(rows=2, cols=4, polarization="X", element="3gpp")
    rx = AntennaArray(rows=1, cols=2, polarization="X")
    cdl = CDL.from_3gpp("C", delay_spread=100e-9)
    perm = tuple(L.port_order(tx).tolist())

    def fac(r, slots=1):
        return cdl.channel(3.5e9, tx_array=tx, rx_array=rx, rng=r, speed=3 / 3.6, times=L.channel_times(car, slots))
    return car, fac, perm


def test_precoded_link_gains_from_the_pmi():
    car, fac, perm = _link_setup()
    ch = L.SharedChannel(ports=(0, 1), start_symbol=2)
    run = lambda csi: L.run_coded(car, 15, "qam64", [0.0, 4.0], channel_factory=fac, n_blocks=8,
                                  pdsch=ch, rng=3, estimator="lmmse", csi=csi)
    ident = run(L.CSIConfig(codebook="identity", port_order=perm))
    t1 = run(L.CSIConfig(codebook="type1", port_order=perm))
    e2 = run(L.CSIConfig(codebook="etype2", subband_size=4, port_order=perm))
    assert np.all(ident.bler == 1) and t1.bler[1] < 0.5 and e2.bler[1] == 0
    assert t1.pmi_bits == 10 and e2.pmi_bits > 100 and e2.csi_rate > t1.csi_rate
    with pytest.raises(ValueError):           # precoding units of 2 PRBs inside PRGs of 4
        run(L.CSIConfig(codebook="etype2", subband_size=4, R=2, prg=4, port_order=perm))
    with pytest.raises(ValueError):
        L.run_coded(car, 9, csi=L.CSIConfig())                  # CSI needs a PDSCH


def test_two_codewords():
    car = L.Carrier(scs_khz=30, n_rb=12)
    tdl = TDL.from_3gpp("A", delay_spread=30e-9)

    def fac(r):
        return tdl.channel(fc=3.5e9, speed=3 / 3.6, times=L.channel_times(car), n_rx=8, n_tx=8, rng=r)
    ch = L.SharedChannel(ports=tuple(range(6)), start_symbol=2, dmrs=L.DMRSConfig(length=2))
    sg = L.slot_grid(car, ch)
    r = L.run_coded(car, 4, "qam64", [-5.0, 30.0], channel_factory=fac, n_blocks=4, pdsch=ch, rng=3, estimator="lmmse")
    assert sg.codeword_layers == (3, 3)
    assert r.tbs_codewords == tuple(sg.tbs(*L.mcs(4), codeword=c) for c in range(2)) and r.tbs == sum(r.tbs_codewords)
    assert r.G == 6 * sg.n_data_re * r.qm
    assert r.bler_codewords[0][1] == r.bler_codewords[1][1] == 0 and r.bler[0] == 1


def test_csi_ages_with_the_delay():
    car = L.Carrier(scs_khz=30, n_rb=24)
    tx = AntennaArray(rows=2, cols=4, polarization="X", element="3gpp")
    rx = AntennaArray(rows=1, cols=2, polarization="X")
    cdl = CDL.from_3gpp("C", delay_spread=100e-9)
    perm = L.port_order(tx)
    loss = []
    for d in (0, 8):
        x = []
        for k in range(4):
            ch = cdl.channel(3.5e9, tx_array=tx, rx_array=rx, rng=np.random.default_rng(k), speed=60 / 3.6,
                             times=L.channel_times(car, d + 1))
            csi = L.CSIConfig(codebook="etype2", subband_size=4, delay=d, port_order=tuple(perm.tolist()))
            W, _ = L.csi_precoder(ch, car, csi, 2, (0, 24))
            Hd = L.frequency_channel(ch, car, 1, start_time=d * 0.5e-3)[0]
            g = np.sqrt(np.mean(np.abs(L.frequency_channel(ch, car, 1)[0]) ** 2))
            x.append(L.rate(Hd[6::12] / g, W[6::12], 0.1).mean())
        loss.append(np.mean(x))
    assert loss[1] < loss[0] - 0.5


def test_prb_bundling_in_the_channel_estimate():
    car = L.Carrier(scs_khz=30, n_rb=24)
    ch = L.SharedChannel(ports=(0,), start_symbol=2)
    sg = L.slot_grid(car, ch)
    rng = np.random.default_rng(2)
    tdl = TDL.from_3gpp("A", delay_spread=30e-9)
    H = L.frequency_channel(tdl.channel(fc=3.5e9, n_rx=2, rng=rng), car, 1)
    step = np.repeat(np.exp(2j * np.pi * rng.random(12)), 24)          # a new precoder phase every 2 PRBs
    Heff = H * step[None, :, None, None]
    y = L.apply_channel_freq(sg.map(np.ones((1, sg.n_data_re))), Heff)
    y = L.awgn(y, n0=1e-3, rng=rng)
    plain = L.estimate_channel(y, sg, method="lmmse")
    bundled = L.estimate_channel(y, sg, method="lmmse", prg=2)
    assert bundled.nmse(Heff) < 0.1 * plain.nmse(Heff)
    assert abs(bundled.n0 / 1e-3 - 1) < 0.5
    ls = L.estimate_channel(y, sg, method="ls", prg=2)
    assert ls.nmse(Heff) < 0.1 * L.estimate_channel(y, sg, method="ls").nmse(Heff)
