"""Propagon Link module 4: channel estimation from the DM-RS, noise estimation, MIMO detection."""
import itertools

import numpy as np
import pytest

import propagon.link as L
from propagon import cdl
from propagon.link import channel as C
from propagon.link.estimation import _groups, delay_profile, ls_blocks


def _rayleigh(rng, n, R, U):
    return (rng.standard_normal((n, R, U)) + 1j * rng.standard_normal((n, R, U))) / np.sqrt(2)


def _received(rng, sch, H, n0):
    pts, lab = L.constellation(sch)
    pts = np.asarray(pts)
    n, R, U = H.shape
    xi = rng.integers(pts.size, size=(n, U))
    noise = np.sqrt(n0 / 2) * (rng.standard_normal((n, R)) + 1j * rng.standard_normal((n, R)))
    y = np.einsum("nru,nu->nr", H, pts[xi]) + noise
    return y, np.asarray(lab).reshape(pts.size, -1)[xi]


# --- layer mapping and detection ----------------------------------------------------------------
def test_layer_mapping_follows_table_7_3_1_3_1():
    x = L.layer_map(np.arange(12), 3)
    assert x.shape == (3, 4)
    assert all(x[j, i] == 3 * i + j for j in range(3) for i in range(4))     # x^(j)(i) = d(v i + j)
    assert np.array_equal(L.layer_demap(x), np.arange(12))
    with pytest.raises(ValueError):
        L.layer_map(np.arange(10), 5)            # one codeword carries at most 4 layers
    with pytest.raises(ValueError):
        L.layer_map(np.arange(10), 3)


def test_ml_is_the_brute_force_max_log():
    rng = np.random.default_rng(1)
    H = _rayleigh(rng, 40, 2, 2)
    y, _ = _received(rng, "16qam", H, 0.1)
    llr = L.detect(y, H, 0.1, "16qam", "ml")
    pts, lab = L.constellation("16qam")
    pts, lab = np.asarray(pts), np.asarray(lab).reshape(16, 4)
    for n in range(5):
        d = {c: np.sum(np.abs(y[n] - H[n] @ pts[list(c)]) ** 2) for c in itertools.product(range(16), repeat=2)}
        for u, b in itertools.product(range(2), range(4)):
            d0 = min(v for c, v in d.items() if lab[c[u], b] == 0)
            d1 = min(v for c, v in d.items() if lab[c[u], b] == 1)
            assert np.isclose(llr[n, u, b], (d1 - d0) / 0.1)


def test_single_layer_ml_equals_the_max_log_demapper():
    rng = np.random.default_rng(2)
    H = _rayleigh(rng, 500, 1, 1)
    y, _ = _received(rng, "64qam", H, 0.05)
    ref = L.demodulate(y[:, 0] / H[:, 0, 0], "64qam", 0.05 / np.abs(H[:, 0, 0]) ** 2, "maxlog").reshape(500, 1, 6)
    assert np.allclose(L.detect(y, H, 0.05, "64qam", "ml"), ref)
    assert np.allclose(L.detect(y, H, 0.05, "64qam", "kbest", k=4), ref)
    assert np.allclose(L.detect(y, H, 0.05, "64qam", "mmse"), ref, atol=1e-6 * np.abs(ref).max())


@pytest.mark.parametrize("sch,U,R", [("qpsk", 2, 2), ("qpsk", 4, 4), ("16qam", 2, 3), ("16qam", 3, 3)])
def test_kbest_without_pruning_is_ml(sch, U, R):
    rng = np.random.default_rng(3)
    H = _rayleigh(rng, 300, R, U)
    y, _ = _received(rng, sch, H, 0.05)
    M = 4 if sch == "qpsk" else 16
    assert np.allclose(L.detect(y, H, 0.05, sch, "kbest", k=M ** (U - 1)), L.detect(y, H, 0.05, sch, "ml"))


def test_detectors_rank_ml_kbest_mmse_zf():
    rng = np.random.default_rng(4)
    H = _rayleigh(rng, 6000, 2, 2)
    y, bits = _received(rng, "16qam", H, 10 ** -1.6)
    ber = {m: np.mean((L.detect(y, H, 10 ** -1.6, "16qam", m, k=8) < 0) != bits) for m in ("ml", "kbest", "mmse", "zf")}
    assert ber["ml"] <= ber["kbest"] <= 1.05 * ber["ml"] + 1e-4
    assert ber["kbest"] < ber["mmse"] < ber["zf"]
    with pytest.raises(ValueError):          # K-best needs as many receive antennas as layers
        L.detect(y[:, :1], H[:, :1], 0.1, "16qam", "kbest")


# --- channel estimation -------------------------------------------------------------------------
CONFIGS = [(L.DMRSConfig(), (0,)), (L.DMRSConfig(), (0, 1)), (L.DMRSConfig(), (0, 1, 2, 3)),
           (L.DMRSConfig(length=2, additional_position=0), (0, 1, 4, 5)),
           (L.DMRSConfig(config_type=2), (0, 1, 2, 3, 4, 5)),
           (L.DMRSConfig(config_type=2, length=2, additional_position=0), (0, 1, 6, 7)),
           (L.DMRSConfig(enhanced=True), (0, 1, 2, 3)),
           (L.DMRSConfig(config_type=2, enhanced=True), (0, 1, 2, 3))]


@pytest.mark.parametrize("cfg,ports", CONFIGS)
def test_block_least_squares_separates_the_ports(cfg, ports):
    """Noise free, a channel constant over each CDM block: the block estimates are exact."""
    rng = np.random.default_rng(5)
    c = L.Carrier(n_rb=8)
    sg = L.slot_grid(c, L.SharedChannel(ports=ports, dmrs=cfg, start_symbol=2))
    v = len(ports)
    per = np.exp(2j * np.pi * rng.uniform(size=(2, v)))                   # one gain per rx antenna and layer
    H = np.broadcast_to(per, (14, c.n_sc, 2, v))
    y = C.apply_channel_freq(sg.map(np.zeros((v, sg.n_data_re))), H)
    blocks, res_e, _ = ls_blocks(y, sg)
    for j, b in enumerate(blocks):
        assert np.allclose(b["h"], per[:, j, None, None])
    assert res_e < 1e-20
    est = L.estimate_channel(y, sg, n0=1e-6, method="ls")
    assert np.allclose(est.H[2:], H[2:])


def test_block_structure_follows_the_cover_codes():
    c = L.Carrier(n_rb=4)
    for cfg, ports, nf, step in [(L.DMRSConfig(), (0,), 2, 4), (L.DMRSConfig(config_type=2), (0,), 2, 6),
                                 (L.DMRSConfig(enhanced=True), (0,), 4, 8),
                                 (L.DMRSConfig(config_type=2, enhanced=True), (0,), 4, 12)]:
        sg = L.slot_grid(c, L.SharedChannel(ports=ports, dmrs=cfg))
        (_, _, idx), = _groups(sg)
        assert idx.shape[1] == nf
        full = idx[(idx >= 0).all(axis=1)]
        assert np.all(np.diff(full.min(axis=1)) == step)


def test_noise_free_estimation_on_a_flat_channel_and_ls_error_theory():
    rng = np.random.default_rng(6)
    c = L.Carrier(bandwidth_mhz=20, scs_khz=30)
    sg = L.slot_grid(c, L.SharedChannel(ports=(0,), start_symbol=2))
    H = np.ones((14, c.n_sc, 1, 1), complex)
    rx = C.apply_channel_freq(sg.map(np.zeros((1, sg.n_data_re))), H)
    n0 = 1.0
    nm = {"ls": [], "lmmse": []}
    pred = []
    for _ in range(20):
        y = C.awgn(rx, n0=n0, rng=rng)
        for m, values in nm.items():
            e = L.estimate_channel(y, sg, n0=n0, method=m)
            values.append(e.nmse(H))
            if m == "ls":
                pred.append(e.err_var[0])
    # LS: n0 / (beta^2 N) at the blocks (beta^2 = 2, N = 2), then linear interpolation
    assert abs(10 * np.log10(np.mean(nm["ls"]) / np.mean(pred))) < 0.3
    assert np.isclose(ls_blocks(y, sg)[0][0]["g"][0, 10], 1 / (2 * sg.beta_dmrs ** 2))
    assert 10 * np.log10(np.mean(nm["ls"]) / np.mean(nm["lmmse"])) > 5      # LMMSE averages many blocks


@pytest.mark.parametrize("cfg,ports", [(L.DMRSConfig(), (0,)), (L.DMRSConfig(), (0, 1, 2, 3)),
                                       (L.DMRSConfig(enhanced=True), (0, 1, 2, 3)),
                                       (L.DMRSConfig(config_type=2, length=2, additional_position=0), tuple(range(6)))])
def test_noise_estimate(cfg, ports):
    rng = np.random.default_rng(7)
    c = L.Carrier(bandwidth_mhz=20, scs_khz=30)
    tdl = cdl.TDL.from_3gpp("C", delay_spread=300e-9)
    sg = L.slot_grid(c, L.SharedChannel(ports=ports, dmrs=cfg, start_symbol=2))
    v = len(ports)
    for snr in (0, 25):
        ratio = []
        for _ in range(3):
            ch = tdl.channel(fc=3.5e9, speed=1, times=C.channel_times(c), n_rx=2, n_tx=v, rng=rng)
            H = C.frequency_channel(ch, c)
            H /= np.sqrt(np.mean(np.abs(H) ** 2) * v)
            n0 = float(C.snr_to_n0(snr))
            y = C.awgn(C.apply_channel_freq(sg.map(np.zeros((v, sg.n_data_re))), H), n0=n0, rng=rng)
            ratio.append(L.estimate_noise(y, sg) / n0)
        assert 0.85 < np.mean(ratio) < 1.15


def test_delay_profile_finds_the_paths():
    c = L.Carrier(bandwidth_mhz=40, scs_khz=30)
    sg = L.slot_grid(c, L.SharedChannel(ports=(0,), start_symbol=2))
    f = c.subcarrier_frequencies()
    taus, gains = np.array([0.0, 1.0e-6]), np.array([1.0, 0.5])
    h = (gains[None] * np.exp(-2j * np.pi * f[:, None] * taus[None])).sum(axis=1)
    H = np.broadcast_to(h[None, :, None, None], (14, c.n_sc, 1, 1))
    y = C.apply_channel_freq(sg.map(np.zeros((1, sg.n_data_re))), H)
    blocks, _, _ = ls_blocks(y, sg)
    tau, p = delay_profile(blocks[0], 1e-6, c.scs, c.cp_samples(1) / c.sample_rate)
    near = [p[np.abs(tau - t) < 0.12e-6].sum() for t in taus]
    assert np.allclose(near, gains ** 2 / np.sum(gains ** 2), atol=0.06)


def test_lmmse_beats_ls_on_tdl_channels():
    c = L.Carrier(bandwidth_mhz=20, scs_khz=30)
    for name, ds in (("A", 30e-9), ("C", 300e-9)):
        tdl = cdl.TDL.from_3gpp(name, delay_spread=ds)

        def fac(r, tdl=tdl):
            return tdl.channel(fc=3.5e9, speed=30 / 3.6, times=C.channel_times(c), n_rx=2, n_tx=1, rng=r)
        r = L.run_estimation(c, L.SharedChannel(ports=(0,), start_symbol=2), [0, 10], channel_factory=fac,
                             n_drops=4, rng=8)
        gain = 10 * np.log10(r.nmse["ls"] / r.nmse["lmmse"])
        assert np.all(gain > 2.5)
        assert np.all(np.abs(10 * np.log10(r.nmse["ls"] / r.predicted["ls"])) < 1.0)   # noise-limited
        assert np.all(np.abs(r.n0_ratio - 1) < 0.1)


# --- coded link with estimated channels and several layers ---------------------------------------
def test_coded_link_with_estimation_and_two_layers():
    c = L.Carrier(n_rb=12, scs_khz=30)
    tdl = cdl.TDL.from_3gpp("A", delay_spread=30e-9)

    def fac(r, n_tx=1):
        return tdl.channel(fc=3.5e9, speed=3 / 3.6, times=C.channel_times(c), n_rx=2, n_tx=n_tx, rng=r)
    ch1 = L.SharedChannel(ports=(0,), start_symbol=2)
    out = {e: L.run_coded(c, 9, "qam64", [0.0, 3.0], channel_factory=fac, n_blocks=40, pdsch=ch1, rng=9,
                          estimator=e) for e in ("perfect", "ls", "lmmse")}
    assert out["perfect"].bler[0] < out["lmmse"].bler[0] < out["ls"].bler[0]
    assert out["perfect"].bler[1] == out["lmmse"].bler[1] == 0
    assert np.all(out["ls"].nmse > out["lmmse"].nmse) and out["perfect"].nmse is None
    ch2 = L.SharedChannel(ports=(0, 1), start_symbol=2)
    r2 = {d: L.run_coded(c, 9, "qam64", [8.0], channel_factory=lambda r: fac(r, 2), n_blocks=20, pdsch=ch2,
                         rng=10, detector=d, estimator="lmmse") for d in ("mmse", "kbest")}
    assert r2["mmse"].layers == 2 and r2["mmse"].tbs == L.slot_grid(c, ch2).tbs(*L.mcs(9))
    assert r2["kbest"].bler[0] <= r2["mmse"].bler[0]
    assert r2["mmse"].G == 2 * L.slot_grid(c, ch2).n_data_re * 2
    with pytest.raises(ValueError):          # estimation needs the DM-RS
        L.run_coded(c, 9, estimator="ls")
    with pytest.raises(ValueError):          # a fixed precoder and a CSI configuration at once
        L.run_coded(c, 9, channel_factory=lambda r: fac(r, 2), pdsch=ch2, precoder=np.eye(2),
                    csi=L.CSIConfig(codebook="identity"))
    with pytest.raises(ValueError):          # 2 layers on a 1-antenna channel
        L.run_coded(c, 9, "qam64", [5.0], channel_factory=fac, pdsch=ch2, n_blocks=1)
