"""Iterative receivers (Link 3.3): EP, MMSE-PIC, IDD, pilot interpolation, superimposed pilots.

1. Uncoded 4 x 8 MIMO with 16-QAM: bit error rate of LMMSE, expectation propagation (EP),
   K-best and ML;
2. MMSE-PIC: how much a prior on the bits helps, and self-iterations;
3. iterative detection and decoding (IDD): 4 users, 16 receive antennas, 16-QAM, rate 1/2 5G
   LDPC, block error rate of LMMSE, EP and IDD with 2 and 3 detector passes;
4. pilot interpolation on a TDL-C channel: nearest, linear, time-averaged and LMMSE, with and
   without the antennas (space-frequency LMMSE);
5. superimposed pilots against two pilot symbols, classical receivers, same data rate;
6. (needs PyTorch, ``--train``) a short training run of superimposed pilots with a learned
   power map and a neural receiver.

    python examples/link/18_iterative.py           # two to three minutes on a laptop CPU
"""
import sys
import time

import numpy as np

import propagon.link as L
from propagon.link import iterative as IT, pilots as P
from propagon.link.modulation import modulate
from propagon.link.neural import tdl_grid

rng = np.random.default_rng(3)


def mimo(n, R, U, scheme, n0):
    pts, lab = IT.points(scheme)
    idx = rng.integers(0, len(pts), (n, U))
    H = (rng.standard_normal((n, R, U)) + 1j * rng.standard_normal((n, R, U))) / np.sqrt(2)
    y = np.einsum("nru,nu->nr", H, pts[idx]) + np.sqrt(n0 / 2) * (rng.standard_normal((n, R)) + 1j * rng.standard_normal((n, R)))
    return y, H, lab[idx]


print("1. Uncoded 4 x 8 MIMO, 16-QAM, 20,000 vectors")
for snr in (10.0, 14.0):
    n0 = 10 ** (-snr / 10)
    y, H, bits = mimo(20000, 8, 4, "16qam", n0)
    ber = lambda llr: np.mean((llr < 0) != bits)
    row = {"LMMSE": L.detect(y, H, n0, "16qam", "mmse"), "EP": L.ep_detect(y, H, n0, "16qam"),
           "K-best 32": L.detect(y, H, n0, "16qam", "kbest", k=32)}
    row["ML"] = L.detect(y[:4000], H[:4000], n0, "16qam", "ml")
    print(f"   SNR {snr:4.1f} dB: " + ", ".join(f"{k} {np.mean((v < 0) != bits[:len(v)]):.2e}" for k, v in row.items()))

print("2. MMSE-PIC, 4 x 4, 16-QAM at 12 dB")
n0 = 10 ** (-1.2)
y, H, bits = mimo(20000, 4, 4, "16qam", n0)
ber = lambda llr: np.mean((llr < 0) != bits)
print(f"   no prior (= LMMSE) {ber(L.mmse_pic_detect(y, H, n0, '16qam')):.2e}, "
      f"3 self-iterations {ber(L.mmse_pic_detect(y, H, n0, '16qam', n_iter=3)):.2e}")
for strength in (1.0, 2.0, 4.0):
    prior = (1 - 2 * bits) * strength + rng.normal(0, np.sqrt(2 * strength), bits.shape)
    print(f"   prior LLRs of mean {strength:.0f}: {ber(L.mmse_pic_detect(y, H, n0, '16qam', prior)):.2e}")

print("3. IDD, 4 users x 16 antennas, 16-QAM, k = 1152, n = 2304, 192 blocks per point")
code = L.ldpc_block(1152, 2304, 4)
for eb in (-7.0, -6.0, -5.0):
    n0 = 1 / (10 ** (eb / 10) * 4 * 0.5)
    errs = {}
    t0 = time.time()
    for _ in range(3):
        bits, x = IT.transmit_blocks(code, "16qam", 64, 4, rng)
        H = IT.rayleigh_mimo(64, 576, 16, 4, rng)
        y = np.einsum("bnru,bnu->bnr", H, x) + np.sqrt(n0 / 2) * (rng.standard_normal((64, 576, 16)) + 1j * rng.standard_normal((64, 576, 16)))
        for name, kw in (("LMMSE", dict(n_idd=1)), ("EP", dict(n_idd=1, first="ep")), ("IDD 2", dict(n_idd=2)),
                         ("IDD 3", dict(n_idd=3))):
            bh, _ = L.idd_receive(y, H, n0, "16qam", code, **kw)
            errs[name] = errs.get(name, 0) + int(np.any(bh != bits, -1).sum())
    print(f"   Eb/N0 {eb:4.1f} dB: " + ", ".join(f"{k} {v / 768:.3f}" for k, v in errs.items()) + f"  ({time.time() - t0:.0f} s)")

print("4. Pilot interpolation, TDL-C 300 ns, 30 km/h at 3.5 GHz, 4 PRB, 2 pilot symbols, 4 antennas")
K, S, R = 48, 14, 4
pp = P.PilotPattern.block(K, S, 1, 2, (2, 11), rng=0)
Ts = 1 / 30e3 * (1 + 144 / 2048)
fd = 30 / 3.6 * 3.5e9 / 299792458.0
Rf = P.tdl_frequency_covariance("C", 300e-9, 30e3, K)
Rt = P.time_covariance(fd, Ts, S)
Rs = P.spatial_covariance(R, spread_deg=10.0)
w, V = np.linalg.eigh(Rs)
A = V @ np.diag(np.sqrt(np.maximum(w, 0))) @ V.conj().T
Htr = np.stack([tdl_grid("C", 300e-9, 30 / 3.6, 3.5e9, np.arange(S) * Ts, np.arange(K) * 30e3, R, rng=rng) for _ in range(32)])
Htr = np.einsum("...r,sr->...s", Htr, A)                                 # antennas with correlation Rs
for snr in (0.0, 10.0, 20.0):
    n0 = 10 ** (-snr / 10)
    Hg = np.transpose(Htr, (0, 3, 2, 1))
    y = Hg * pp.pilot_grid()[0] + np.sqrt(n0 / 2) * (rng.standard_normal(Hg.shape) + 1j * rng.standard_normal(Hg.shape))
    hl, el = P.ls_estimate(y, pp, n0)
    nmse = lambda h: 10 * np.log10(np.sum(np.abs(h[..., 0] - Htr) ** 2) / np.sum(np.abs(Htr) ** 2))
    out = {"nearest": P.interpolate(hl, pp, "nearest"), "linear": P.interpolate(hl, pp, "linear", edges="extrapolate"),
           "time average": P.interpolate(hl, pp, "linear", time_avg=True, edges="extrapolate"),
           "LMMSE": P.interpolate(hl, pp, "lmmse", el, freq_cov=Rf, time_cov=Rt),
           "LMMSE + space": P.interpolate(hl, pp, "lmmse", el, freq_cov=Rf, time_cov=Rt, space_cov=Rs)}
    print(f"   SNR {snr:4.1f} dB, NMSE dB: " + ", ".join(f"{k} {nmse(v):.1f}" for k, v in out.items()))

print("5. Superimposed pilots vs 2 pilot symbols, QPSK, TDL-C 300 ns, 120 km/h, 2 antennas, same bits per slot")
K, S, R = 72, 14, 2
Ts = 1 / 30e3 * (1 + 144 / 2048)
fd = 120 / 3.6 * 4e9 / 299792458.0
Rf = P.tdl_frequency_covariance("C", 300e-9, 30e3, K)
Rt = P.time_covariance(fd, Ts, S)
xp = P.qpsk_pilots(K, S, rng=1)
pp = P.PilotPattern(K, S, [np.arange(K)], [np.array([2, 11])], [xp[:, [2, 11]].T])
dm = pp.data_mask()
for snr in (5.0, 10.0, 15.0):
    n0 = 10 ** (-snr / 10)
    Hs = np.stack([np.transpose(tdl_grid("C", 300e-9, 120 / 3.6, 4e9, np.arange(S) * Ts, np.arange(K) * 30e3, R, rng=rng),
                                (2, 1, 0)) for _ in range(32)])                     # (B, R, K, S)
    w = np.sqrt(n0 / 2) * (rng.standard_normal(Hs.shape) + 1j * rng.standard_normal(Hs.shape))
    # pilot symbols: 12 data symbols per subcarrier
    bits = rng.integers(0, 2, (32, K, S, 2))
    x = modulate(bits.reshape(-1), "qpsk").reshape(32, K, S)
    x[:, ~dm] = xp[~dm]
    y = Hs * x[:, None] + w
    hl, el = P.ls_estimate(y, pp, n0)
    Hh = np.transpose(P.interpolate(hl, pp, "lmmse", el, freq_cov=Rf, time_cov=Rt)[..., 0], (0, 3, 2, 1))
    hn = np.sum(np.abs(Hh) ** 2, 1)
    z = np.sum(np.conj(Hh) * y, 1) / hn
    llr = IT.logits_to_llr(-np.abs(z[..., None] - IT.points("qpsk")[0]) ** 2 / (n0 / hn)[..., None], "qpsk")
    ber_p = np.mean(((llr < 0) != bits)[:, dm])
    # superimposed: every symbol carries data, the same 12/14 of the energy goes to data
    a = 2 / 14
    xs = P.superimpose(modulate(bits.reshape(-1), "qpsk").reshape(32, K, S), xp, a)
    ys = Hs * xs[:, None] + w
    res = []
    for it in (1, 3):
        ls, _ = P.superimposed_receive(ys, xp, a, n0, "qpsk", Rf, Rt, n_iter=it)
        res.append(np.mean((ls < 0) != bits))
    print(f"   SNR {snr:4.1f} dB: pilot symbols (12 data symbols) BER {ber_p:.2e}; superimposed (14 data symbols) "
          f"BER {res[0]:.2e}, 3 rounds {res[1]:.2e}")

if "--train" in sys.argv:
    print("6. Superimposed pilots + neural receiver, 300 training steps (PyTorch)")
    import torch
    from propagon.link.engine.superimposed import SuperimposedSystem, train_superimposed
    torch.set_num_threads(4)
    s = SuperimposedSystem(n_rb=6, channels=32)
    hist = train_superimposed(s, steps=300, batch=16, speeds_kmh=(0, 150), log_every=50)
    print("   BMD rate during training: " + ", ".join(f"{k}: {r:.3f}" for k, r in hist))
    print(f"   pilot share alpha: mean {float(s.pilots.alpha.mean()):.3f}")
