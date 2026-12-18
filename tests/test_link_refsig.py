"""Propagon Link module 3: sequences, scrambling, DM-RS, PT-RS, CSI-RS, SRS (TS 38.211 V19.5.0)."""
import numpy as np
import pytest

import propagon.link as L
from propagon.link.tables import rs_tables


def _gold_reference(c_init, length, offset=0):
    """c(n) straight from the TS 38.211 5.2.1 recursions, one bit at a time."""
    total = 1600 + offset + length
    x1 = [1] + [0] * 30
    x2 = [(c_init >> i) & 1 for i in range(31)]
    for n in range(total):
        x1.append((x1[n + 3] + x1[n]) % 2)
        x2.append((x2[n + 3] + x2[n + 2] + x2[n + 1] + x2[n]) % 2)
    return np.array([(x1[n + 1600] + x2[n + 1600]) % 2 for n in range(offset, offset + length)], np.uint8)


def test_gold_sequence_matches_the_recursion():
    rng = np.random.default_rng(3)
    for _ in range(6):
        c, n, off = int(rng.integers(0, 2 ** 31)), int(rng.integers(1, 4000)), int(rng.integers(0, 2500))
        assert np.array_equal(L.gold_sequence(c, n, off), _gold_reference(c, n, off))
    cs = rng.integers(0, 2 ** 31, size=(2, 3))
    g = L.gold_sequence(cs, 300, 7)
    assert g.shape == (2, 3, 300)
    for i in range(2):
        for j in range(3):
            assert np.array_equal(g[i, j], _gold_reference(int(cs[i, j]), 300, 7))
    with pytest.raises(ValueError):
        L.gold_sequence(1 << 31, 10)


def test_qpsk_sequence():
    c = _gold_reference(12345, 40, 6).astype(int)
    r = L.qpsk_sequence(12345, 20, 3)
    assert np.allclose(r, ((1 - 2 * c[0::2]) + 1j * (1 - 2 * c[1::2])) / np.sqrt(2))


def test_low_papr_sequences():
    for m in (6, 12, 18, 24, 30, 36, 48, 60, 72, 96, 144, 300, 1632):
        for u in (0, 7, 29):
            r = L.low_papr_base(u, 0, m)
            assert r.shape == (m,) and np.allclose(np.abs(r), 1)
    # table sequences use the odd multiples of pi/4
    for m in (6, 12, 18, 24):
        ph = np.angle(L.low_papr_base(5, 0, m)) / (np.pi / 4)
        assert np.allclose(np.mod(np.round(ph), 2), 1) and np.allclose(ph, np.round(ph))
    phi = rs_tables()["low_papr_phi"]["12"][0]
    assert np.allclose(L.low_papr_base(0, 0, 12), np.exp(1j * np.pi * np.array(phi) / 4))
    # length 30 and Zadoff-Chu formulas
    n = np.arange(30)
    assert np.allclose(L.low_papr_base(4, 0, 30), np.exp(-1j * np.pi * 5 * (n + 1) * (n + 2) / 31))
    n = np.arange(36)                       # N_ZC = 31, u = 0: q̄ = 1, q = 1
    assert np.allclose(L.low_papr_base(0, 0, 36), np.exp(-1j * np.pi * (n % 31) * (n % 31 + 1) / 31))
    n = np.arange(48)                       # N_ZC = 47, u = 2: q̄ = 141/31 = 4.548, q = 5 (v=0), 5 - 1 = 4 (v=1)
    m = n % 47
    assert np.allclose(L.low_papr_base(2, 0, 96)[:1], 1)
    assert np.allclose(L.low_papr_base(2, 0, 48), np.exp(-1j * np.pi * 5 * m * (m + 1) / 47))
    n = np.arange(96)                       # N_ZC = 89, u = 2: q̄ = 267/31 = 8.613: q = 9, v=1: 9 + (-1)^17 = 8
    m = n % 89
    assert np.allclose(L.low_papr_base(2, 1, 96), np.exp(-1j * np.pi * 8 * m * (m + 1) / 89))
    with pytest.raises(ValueError):
        L.low_papr_base(0, 1, 60)           # v = 1 needs 6 RB or more
    with pytest.raises(ValueError):
        L.low_papr_base(0, 0, 9)            # lengths below 36 are 6, 12, 18, 24, 30
    # cyclic shifts 2 pi n / 12 are orthogonal over a length that is a multiple of 12
    a, b = L.low_papr_sequence(3, 0, 24, 2 * np.pi * 1 / 12), L.low_papr_sequence(3, 0, 24, 2 * np.pi * 7 / 12)
    assert abs(np.vdot(a, b)) < 1e-9


def test_scrambling():
    assert L.scrambling_cinit(0x4601, 17, q=1) == 0x4601 * 2 ** 15 + 2 ** 14 + 17
    assert L.scrambling_cinit(3, 5, rapid=9) == 3 * 2 ** 16 + 9 * 2 ** 10 + 5
    rng = np.random.default_rng(1)
    b = rng.integers(0, 2, 1000)
    c = L.scrambling_cinit(1234, 99)
    s = L.scramble(b, c)
    assert np.array_equal(s ^ L.gold_sequence(c, 1000), b)
    assert np.array_equal(L.scramble(s, c), b)
    llr = 4.0 * (1 - 2 * s.astype(int))     # LLR = log P(0)/P(1) of the scrambled bits
    assert np.array_equal(L.descramble(llr, c) < 0, b == 1)


@pytest.mark.parametrize("link,mapping,S,n,length,pos,ta,expect", [
    ("downlink", "A", 0, 14, 1, 2, 2, [2, 7, 11]),
    ("downlink", "A", 0, 14, 1, 3, 2, [2, 5, 8, 11]),
    ("downlink", "A", 0, 14, 1, 1, 3, [3, 11]),
    ("downlink", "A", 0, 12, 1, 1, 2, [2, 9]),
    ("downlink", "A", 1, 13, 2, 1, 2, [2, 10]),
    ("downlink", "B", 3, 7, 1, 1, 2, [3, 7]),
    ("downlink", "B", 2, 2, 1, 0, 2, [2]),
    ("downlink", "B", 0, 13, 1, 3, 2, [0, 3, 6, 9]),
    ("uplink", "A", 0, 14, 1, 1, 2, [2, 11]),
    ("uplink", "B", 0, 14, 1, 3, 2, [0, 3, 6, 9]),
    ("uplink", "B", 1, 12, 1, 2, 2, [1, 6, 11]),
    ("uplink", "A", 0, 14, 2, 1, 3, [3, 10]),
])
def test_dmrs_positions(link, mapping, S, n, length, pos, ta, expect):
    ch = L.SharedChannel(link=link, mapping=mapping, start_symbol=S, n_symbols=n,
                         dmrs=L.DMRSConfig(length=length, additional_position=pos, type_a_position=ta))
    assert L.dmrs_positions(ch) == expect


def test_dmrs_position_rules():
    with pytest.raises(ValueError):          # pos3 needs dmrs-TypeA-Position pos2
        L.dmrs_positions(L.SharedChannel(dmrs=L.DMRSConfig(additional_position=3, type_a_position=3)))
    with pytest.raises(ValueError):          # l_d = 3 with typeA pos3
        L.dmrs_positions(L.SharedChannel(n_symbols=3, dmrs=L.DMRSConfig(type_a_position=3)))
    with pytest.raises(ValueError):          # double-symbol type B needs more than 4 symbols
        L.dmrs_positions(L.SharedChannel(mapping="B", n_symbols=4, dmrs=L.DMRSConfig(length=2)))
    with pytest.raises(ValueError):          # PDSCH starting after the type-A DM-RS
        L.dmrs_positions(L.SharedChannel(start_symbol=3, n_symbols=11))


def _cfg(**kw):
    return L.DMRSConfig(**kw)


def test_dmrs_res_and_cdm_groups():
    c = L.Carrier(n_rb=2)
    g = L.slot_grid(c, L.SharedChannel(ports=(0, 2), dmrs=_cfg(additional_position=0)))
    k = np.arange(24)
    assert np.array_equal(np.abs(g.dmrs[0, :, 2]) > 0, k % 2 == 0)
    assert np.array_equal(np.abs(g.dmrs[1, :, 2]) > 0, k % 2 == 1)
    g = L.slot_grid(c, L.SharedChannel(ports=(0, 2, 4), dmrs=_cfg(config_type=2, additional_position=0)))
    for j, d in enumerate((0, 2, 4)):
        assert np.array_equal(np.abs(g.dmrs[j, :, 2]) > 0, np.isin(k % 6, (d, d + 1)))
    g = L.slot_grid(c, L.SharedChannel(ports=(0, 8), dmrs=_cfg(enhanced=True, additional_position=0)))
    assert np.array_equal(np.abs(g.dmrs[1, :, 2]) > 0, k % 2 == 0)
    g = L.slot_grid(c, L.SharedChannel(ports=(0, 12), dmrs=_cfg(config_type=2, enhanced=True, additional_position=0)))
    assert np.array_equal(np.abs(g.dmrs[1, :, 2]) > 0, np.isin(k % 12, (0, 1, 6, 7)))


@pytest.mark.parametrize("link,cfg,ports", [
    ("downlink", _cfg(), (0, 1, 2, 3)),
    ("downlink", _cfg(length=2), tuple(range(8))),
    ("downlink", _cfg(config_type=2, length=2), tuple(range(12))),
    ("downlink", _cfg(enhanced=True, length=2), tuple(range(16))),
    ("downlink", _cfg(config_type=2, enhanced=True, length=2), tuple(range(24))),
    ("uplink", _cfg(enhanced=True, length=2), tuple(range(16))),
    ("uplink", _cfg(config_type=2, enhanced=True, length=2), tuple(range(24))),
])
def test_dmrs_ports_are_orthogonal(link, cfg, ports):
    c = L.Carrier(n_rb=4)
    g = L.slot_grid(c, L.SharedChannel(link=link, ports=ports, dmrs=cfg))
    d = g.dmrs.reshape(len(ports), -1)
    gram = d @ d.conj().T
    n = np.count_nonzero(d[0])
    assert np.allclose(gram, np.eye(len(ports)) * n * g.beta_dmrs ** 2, atol=1e-9)
    # orthogonal on every 2 RB (whole CDM groups: 8 subcarriers for enhanced type 1), not only overall
    d = g.dmrs[:, 24:48]
    gram = d.reshape(len(ports), -1) @ d.reshape(len(ports), -1).conj().T
    assert np.allclose(gram - np.diag(np.diag(gram)), 0, atol=1e-9)


def test_dmrs_values_follow_the_sequence():
    c = L.Carrier(n_rb=3, n_start=5)
    cfg = _cfg(scrambling_id=(100, 200), n_scid=1, cdm_group_scrambling=True, additional_position=0)
    g = L.slot_grid(c, L.SharedChannel(ports=(0, 3), dmrs=cfg), slot=7, cell_id=3)
    # port 1000, CDM group 0: n̄ = n_SCID = 1 -> N_ID^1 = 200, λ̄ = 0
    ci = L.dmrs_cinit(7, 2, 200, 1, 0)
    assert ci == ((2 ** 17) * (14 * 7 + 2 + 1) * (2 * 200 + 1) + 2 * 200 + 1) % 2 ** 31
    r = L.qpsk_sequence(ci, 200)
    k_abs = 12 * 5 + np.arange(0, 36, 2)      # even subcarriers from CRB 5
    n, kp = k_abs // 4, (k_abs % 4) // 2
    assert np.allclose(g.dmrs[0, np.arange(0, 36, 2), 2], g.beta_dmrs * r[2 * n + kp])
    # port 1003, CDM group 1: n̄ = 1 - n_SCID = 0 -> N_ID^0 = 100, λ̄ = 1, w_f = +1 -1
    r = L.qpsk_sequence(L.dmrs_cinit(7, 2, 100, 0, 1), 200)
    k_abs = 12 * 5 + np.arange(1, 36, 2)
    n, kp = (k_abs - 1) // 4, ((k_abs - 1) % 4) // 2
    assert np.allclose(g.dmrs[1, np.arange(1, 36, 2), 2], g.beta_dmrs * (1 - 2 * kp) * r[2 * n + kp])


def test_uplink_double_symbol_uses_the_first_symbol():
    c = L.Carrier(n_rb=1)
    g = L.slot_grid(c, L.SharedChannel(link="uplink", ports=(0,), dmrs=_cfg(length=2, additional_position=0)))
    assert g.dmrs_symbols == [2, 3]
    assert np.allclose(g.dmrs[0, :, 2], g.dmrs[0, :, 3])       # w_t = +1 +1 and the same c_init
    g = L.slot_grid(c, L.SharedChannel(ports=(0,), dmrs=_cfg(length=2, additional_position=0)))
    assert not np.allclose(g.dmrs[0, :, 2], g.dmrs[0, :, 3])   # downlink: c_init per symbol


def test_overhead_and_power():
    c = L.Carrier(n_rb=10)
    g = L.slot_grid(c, L.SharedChannel())
    assert (g.n_dmrs_prb, g.cdm_groups_without_data) == (24, 2)
    assert np.isclose(g.beta_dmrs, 10 ** (3 / 20))
    assert g.n_data_re == 10 * (12 * 14 - 24)
    g = L.slot_grid(c, L.SharedChannel(ports=(0, 1, 2, 3, 4, 5), dmrs=_cfg(config_type=2, length=2)))
    assert (g.n_dmrs_prb, g.cdm_groups_without_data) == (48, 3)
    assert np.isclose(g.beta_dmrs, 10 ** (4.77 / 20))
    g = L.slot_grid(c, L.SharedChannel(mapping="B", n_symbols=2, dmrs=_cfg(additional_position=0)))
    assert (g.n_dmrs_prb, g.cdm_groups_without_data, g.beta_dmrs) == (6, 1, 1.0)
    assert g.tbs(2, 0.5) == L.transport_block_size(2, 0.5, 10, n_symb=2, n_dmrs_prb=6)
    with pytest.raises(ValueError):          # port 1002 is in CDM group 1
        L.slot_grid(c, L.SharedChannel(ports=(2,), dmrs=_cfg(cdm_groups_without_data=1)))
    with pytest.raises(ValueError):          # port 1004 needs double-symbol DM-RS
        L.slot_grid(c, L.SharedChannel(ports=(4,)))


def test_codewords_and_layer_limits():
    # TS 38.211 Table 7.3.1.3-1: codeword 0 takes floor(v/2) of the layers from 5 layers on
    assert [L.codeword_layers(v) for v in range(1, 9)] == [(1,), (2,), (3,), (4,), (2, 3), (3, 3), (3, 4), (4, 4)]
    with pytest.raises(ValueError):
        L.codeword_layers(9)
    c = L.Carrier(n_rb=10)
    g = L.slot_grid(c, L.SharedChannel(ports=tuple(range(8)), dmrs=_cfg(length=2)))
    assert g.codeword_layers == (4, 4)
    with pytest.raises(ValueError):          # two transport blocks: name the codeword
        g.tbs(6, 0.5)
    one = L.transport_block_size(6, 0.5, 10, n_symb=14, n_dmrs_prb=g.n_dmrs_prb, n_layers=4)
    assert g.tbs(6, 0.5, codeword=0) == g.tbs(6, 0.5, codeword=1) == one
    g = L.slot_grid(c, L.SharedChannel(ports=tuple(range(5)), dmrs=_cfg(length=2)))
    assert g.tbs(2, 0.5, codeword=0) < g.tbs(2, 0.5, codeword=1)   # 2 and 3 layers
    with pytest.raises(ValueError):
        g.tbs(2, 0.5, codeword=2)
    assert L.codeword_layers(4, "uplink") == (4,)
    with pytest.raises(ValueError):          # a PUSCH carries at most 4 layers
        L.codeword_layers(5, "uplink")
    # more ports than one user's layers are allowed in a slot (co-scheduled users), not in its TBS
    g = L.slot_grid(c, L.SharedChannel(link="uplink", ports=tuple(range(8)), dmrs=_cfg(length=2)))
    with pytest.raises(ValueError):
        g.tbs(2, 0.5)
    with pytest.raises(ValueError, match="4.1-2"):   # PT-RS power ratios stop at 6 layers
        L.slot_grid(c, L.SharedChannel(ports=tuple(range(8)), dmrs=_cfg(length=2), ptrs=L.PTRSConfig()))


def test_ptrs_time_and_frequency():
    assert L.ptrs_symbols(2, [(2, 3), (10, 11)], 14) == [0, 5, 7, 9, 13]
    assert L.ptrs_symbols(1, [(0, 0), (4, 4)], 7) == [1, 2, 3, 5, 6]
    assert L.ptrs_symbols(4, [(2, 2)], 14) == [0, 6, 10]
    assert L.ptrs_symbols(1, [(2, 2), (11, 11)], 14) == [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13]
    c = L.Carrier(n_rb=5)
    g = L.slot_grid(c, L.SharedChannel(rnti=3, ptrs=L.PTRSConfig(frequency_density=2)))
    # 5 RB, K = 2: k_ref^RB = n_RNTI mod (5 mod 2) = 0 -> RBs 0, 2, 4, k_ref^RE = 0 (port 1000, offset00)
    assert np.array_equal(np.flatnonzero(g.ptrs_re[:, 0]), [0, 24, 48])
    g = L.slot_grid(L.Carrier(n_rb=6), L.SharedChannel(rnti=5, ptrs=L.PTRSConfig(frequency_density=4, re_offset="10")))
    # 6 RB, K = 4: k_ref^RB = 5 mod (6 mod 4) = 1 -> RBs 1, 5; offset10 of port 1000 (type 1) = 6
    assert np.array_equal(np.flatnonzero(g.ptrs_re[:, 0]), [18, 66])
    # values: β_PT-RS r(2m + k') of the DM-RS sequence at l0
    l0 = g.dmrs_symbols[0]
    ks = np.flatnonzero(g.ptrs_re[:, 0])
    assert np.allclose(g.ptrs[0, ks, 0] / g.beta_ptrs, g.dmrs[0, ks, l0] / g.beta_dmrs)
    assert L.ptrs_density(9, 50) is None and L.ptrs_density(10, 50) == (1, 2) and L.ptrs_density(20, 2) is None
    assert L.ptrs_density(12, 40, (10, 15, 20), (20, 30)) == (4, 4)
    assert L.ptrs_density(17, 25, (10, 15, 20), (20, 30)) == (2, 2)
    assert L.ptrs_density(9, 25, (10, 15, 20), (20, 30)) is None


def test_slot_grid_mapping_round_trip():
    c = L.Carrier(n_rb=6)
    csi = L.csi_rs(c, L.CSIRSConfig(row=3, bitmap="000010", l0=12))
    ch = L.SharedChannel(rb_start=1, n_rb=4, start_symbol=1, n_symbols=13, ptrs=L.PTRSConfig(time_density=2))
    g = L.slot_grid(c, ch, reserved=csi.re)
    alloc = np.zeros(g.data.shape, bool)
    alloc[12:60, 1:14] = True
    assert not np.any(g.data & csi.re) and not np.any(g.data & g.ptrs_re) and not np.any(g.data & ~alloc)
    assert g.n_data_re == np.count_nonzero(alloc & (g.dmrs_group == 0) & ~g.ptrs_re & ~csi.re)
    x = np.arange(g.n_data_re) + 1j
    grid = g.map(x[None])
    assert np.array_equal(g.extract(grid)[0], x)
    ll = np.nonzero(g.data.T)[0]
    assert np.all(np.diff(ll) >= 0)          # k first, then l
    with pytest.raises(ValueError):          # CSI-RS on a DM-RS symbol
        L.slot_grid(c, ch, reserved=L.csi_rs(c, L.CSIRSConfig(row=3, l0=2)).re)


def _bitmap(row, n):
    nb = {1: 4, 2: 12, 4: 3}.get(row, 6)
    return ("0" * nb + "1" * n)[-nb:]


@pytest.mark.parametrize("row", range(1, 19))
def test_csi_rs_rows(row):
    spec = rs_tables()["csi_rs"]["rows"][row - 1]
    need = 1 + max(loc[0] for loc in spec["locations"])
    c = L.Carrier(n_rb=6)
    for rho in spec["density"]:
        x = L.csi_rs(c, L.CSIRSConfig(row=row, bitmap=_bitmap(row, need), l0=4, l1=9, density=rho, power=2.0))
        rbs = 6 if rho >= 1 else 3
        assert x.n_re == spec["ports"] * max(rho, 1) * rbs
        v = x.values.reshape(spec["ports"], -1)
        a = np.abs(x.values[:, x.re])
        size = len(spec["k_prime"]) * len(spec["l_prime"])
        assert np.all((a > 0).sum(axis=0) == size) and np.allclose(a[a > 0], 2.0)
        gram = v @ v.conj().T
        assert np.allclose(gram, np.eye(spec["ports"]) * gram[0, 0])
        assert len(x.ports) == spec["ports"] and x.ports[0] == 3000


def test_csi_rs_details():
    c = L.Carrier(n_rb=4, n_start=2)
    x = L.csi_rs(c, L.CSIRSConfig(row=2, bitmap="000000100000", l0=6, density=0.5, odd_prbs=True, scrambling_id=77), slot=3)
    rbs = np.flatnonzero(x.re[:, 6].reshape(4, 12).any(axis=1)) + 2
    assert list(rbs) == [3, 5]                             # odd common resource blocks
    assert list(np.flatnonzero(x.re[:, 6]) % 12) == [5, 5]
    ci = ((2 ** 10) * (14 * 3 + 6 + 1) * (2 * 77 + 1) + 77) % 2 ** 31
    r = L.qpsk_sequence(ci, 4)
    assert np.allclose(x.values[0, x.re[:, 6].nonzero()[0], 6], r[[1, 2]])   # m' = floor(n ρ) = 1, 2
    zp = L.csi_rs(c, L.CSIRSConfig(row=4, bitmap="010", zero_power=True))
    assert zp.n_re == 4 * 4 and not np.any(zp.values)
    assert list(np.flatnonzero(zp.re[:12, 13])) == [4, 5, 6, 7]               # k0 = 4 f(i), k0 and k0 + 2
    with pytest.raises(ValueError):
        L.csi_rs(c, L.CSIRSConfig(row=6, bitmap="000011"))                     # row 6 needs four k_i
    with pytest.raises(ValueError):
        L.csi_rs(c, L.CSIRSConfig(row=2, bitmap="000000000001", density=3))


@pytest.mark.parametrize("comb,ports", [(2, 1), (2, 2), (2, 4), (4, 4), (8, 4), (8, 8), (4, 8), (2, 8)])
def test_srs_combs_and_cyclic_shifts(comb, ports):
    c = L.Carrier(n_rb=52)
    cfg = L.SRSConfig(n_ports=ports, comb=comb, comb_offset=1, cyclic_shift=1, c_srs=11)
    s = L.srs(c, cfg)
    M = cfg.sequence_length
    assert M == 40 * 12 // comb
    for i in range(ports):
        k = np.flatnonzero(s.re[i, :, 13])
        assert k.size == M and np.all(np.diff(k) == comb)
    v = s.values.reshape(ports, -1)
    gram = v @ v.conj().T
    assert np.allclose(gram, np.eye(ports) * M / ports, atol=1e-9)


def test_srs_frequency_hopping_visits_every_subband():
    c = L.Carrier(n_rb=52)
    cfg = L.SRSConfig(c_srs=11, b_srs=2, b_hop=0, periodicity=2, offset=1)
    row = cfg.bandwidth_row()                  # [11, 40, 1, 20, 2, 4, 5, 4, 1]
    period = row[4] * row[6]
    starts = []
    for slot in range(1, 1 + 2 * period, 2):
        s = L.srs(c, cfg, slot=slot)
        assert s.transmitted
        starts.append(s.k0[0][0] // 12)
    assert sorted(starts) == list(range(0, 40, 4))
    assert not L.srs(c, cfg, slot=2).transmitted
    s = L.srs(c, L.SRSConfig(c_srs=11, b_srs=2, b_hop=0, n_symbols=4, start_position=3, repetition=2))
    assert s.n_srs == [0, 0, 1, 1] and s.k0[0] == s.k0[1] and s.k0[0] != s.k0[2]


def test_srs_sequence_group_and_hopping():
    c = L.Carrier(n_rb=52)
    s = L.srs(c, L.SRSConfig(sequence_id=47))
    assert s.u == [47 % 30] and s.v == [0]
    us = [L.srs(c, L.SRSConfig(sequence_id=47, hopping="groupHopping"), slot=n).u[0] for n in range(10)]
    assert len(set(us)) > 3
    cg = L.gold_sequence(47, 8 * (14 * 4 + 13) + 8)
    f = int(sum(int(cg[8 * (14 * 4 + 13) + m]) << m for m in range(8))) % 30
    assert us[4] == (f + 47) % 30
    vs = [L.srs(c, L.SRSConfig(sequence_id=5, hopping="sequenceHopping", c_srs=11), slot=n).v[0] for n in range(10)]
    assert set(vs) == {0, 1}                       # 40 RB at comb 2: M = 240 >= 72
    vs = [L.srs(c, L.SRSConfig(sequence_id=5, hopping="sequenceHopping", c_srs=1), slot=n).v[0] for n in range(10)]
    assert set(vs) == {0}                          # 8 RB at comb 2: M = 48 < 72, v = 0


def test_run_coded_with_reference_signals():
    c = L.Carrier(n_rb=12)
    ch = L.SharedChannel(start_symbol=2, n_symbols=12, ptrs=L.PTRSConfig())
    g = L.slot_grid(c, ch, cell_id=9)
    res = L.run_coded(c, mcs_index=5, snr_db=[-5, 12], n_blocks=4, rng=2, pdsch=ch, cell_id=9)
    assert res.tbs == g.tbs(2, L.mcs(5)[1]) and res.G == 2 * g.n_data_re
    assert res.bler[1] == 0 and res.bler[0] > 0
    res = L.run_coded(c, mcs_index=5, snr_db=[12], n_blocks=2, rng=2, pdsch=ch, domain="time")
    assert res.bler[0] == 0
