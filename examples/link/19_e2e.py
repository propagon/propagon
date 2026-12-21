"""End-to-end learning and other channels (Link 3.4).

1. Pulse shaping: a root-raised-cosine transmit filter and its matched filter, the residual
   inter-symbol interference and the leakage (ACLR) for several spans and windows;
2. discrete channels: a 5G LDPC code over the binary symmetric, Z and erasure channels;
3. the optical fibre: 16-QAM over 10 x 80 km of single-mode fibre with amplifiers, effective SNR
   after dispersion compensation and after digital back-propagation, over launch power;
4. constellations: mutual information and BMD rate of QAM, PSK and APSK on AWGN;
5. (needs PyTorch, ``--train``) geometric and probabilistic shaping learned on AWGN, and a
   transmitter trained without a channel model.

    python examples/link/19_e2e.py            # about a minute on a laptop CPU
    python examples/link/19_e2e.py --train    # plus about a minute of training
"""
import sys

import numpy as np

import propagon.link as L
from propagon.link import discrete as D, optical as O, pulse as P
from propagon.link.constellations import Constellation, awgn_bmd_rate, awgn_information

rng = np.random.default_rng(0)

print("1. Root raised cosine, roll-off 0.22, 8 samples per symbol")
for span in (4, 8, 16, 32):
    row = []
    for w in (None, "hann", "blackman"):
        f = P.Filter.rrc(span, 8, 0.22, window=w)
        fr, H = f.response(4096)
        stop = np.sum(np.abs(H[np.abs(fr) > 1]) ** 2) / np.sum(np.abs(H) ** 2)
        row.append(f"{w or 'no window'}: ISI {10 * np.log10(f.isi()):6.1f} dB, beyond 1/T {10 * np.log10(stop):6.1f} dB")
    print(f"   span {span:2d}: " + "; ".join(row))
rrc = P.Filter.rrc(16, 4, 0.22)
s = Constellation.qam(4).map(rng.integers(0, 2, (64, 4 * 1000)))
tx = rrc(P.upsample(s, 4), "full")
rx = P.downsample(rrc(tx, "full", conjugate=True), 4, offset=rrc.length - 1, n_symbols=1000)
print(f"   16-QAM through RRC + matched RRC: symbol error power {10 * np.log10(np.mean(np.abs(rx - s) ** 2)):.1f} dB, "
      f"ACLR {10 * np.log10(P.empirical_aclr(tx, 4)):.1f} dB (filter alone {10 * np.log10(rrc.aclr()):.1f} dB)")

print("2. 5G LDPC (k = 576, rate 1/2) over binary channels, 200 blocks")
code = L.ldpc_block(576, 1152, 1)
bits, cw = None, None
for name, ch, ps in (("BSC", D.bsc, (0.08, 0.10)), ("Z", D.z_channel, (0.15, 0.2)), ("BEC", D.bec, (0.35, 0.45))):
    out = []
    for p in ps:
        b = rng.integers(0, 2, (200, code.k))
        c = code.encode(b)
        llr = ch(c, p, rng, llr=True)
        _, info, _ = code.decode(np.clip(llr, -30, 30), 30)
        out.append(f"p = {p}: BLER {np.mean(np.any((info < 0) != b, -1)):.3f}")
    cap = {"BSC": D.bsc_capacity, "Z": lambda p: D.bmc_capacity(0, p)[0], "BEC": D.bec_capacity}[name]
    print(f"   {name}: " + ", ".join(out) + f"   (capacity at the first p: {float(cap(ps[0])):.3f})")

print("3. 16-QAM, 32 GBd, 10 x 80 km of fibre, EDFA noise figure 5 dB (effective SNR in dB)")
sps, Rs = 2, 32e9
dtn = 1 / (Rs * sps) / 1e-12
pul = P.Filter.rrc(32, sps, 0.1)
fib = O.SSFM(alpha=0.046, beta_2=-21.67, gamma=1.27, length=80, n_ssfm=40, sample_duration=dtn)
amp = O.EDFA(g=np.exp(0.046 * 80), f=10 ** 0.5, dt=1 / (Rs * sps))
c16 = Constellation.qam(4)


def eff_snr(y, s, p):
    z = pul(y, "same", conjugate=True)[..., ::sps] / np.sqrt(p)
    a = np.sum(np.conj(s) * z) / np.sum(np.abs(s) ** 2)
    return 10 * np.log10(np.mean(np.abs(s) ** 2) / np.mean(np.abs(z / a - s) ** 2))


for dbm in (-2, 2, 6):
    p = 1e-3 * 10 ** (dbm / 10)
    s = c16.points[rng.integers(0, 16, (4, 1024))]
    x = pul(P.upsample(s, sps), "same")
    x *= np.sqrt(p / np.mean(np.abs(x) ** 2))
    y = O.link(x, [fib], [amp], 10, rng)
    print(f"   {dbm:+d} dBm: dispersion compensation {eff_snr(O.cd_compensate(y, -21.67, 800, dtn), s, p):5.1f}, "
          f"DBP 1 step per span {eff_snr(O.dbp(y, fib, 10, steps_per_span=1), s, p):5.1f}, "
          f"DBP 20 steps {eff_snr(O.dbp(y, fib, 10, steps_per_span=20), s, p):5.1f}")

print("4. Constellations on AWGN (bits per symbol: mutual information / BMD rate)")
for name, c in (("8-PSK", Constellation.psk(3)), ("16-QAM", Constellation.qam(4)), ("16-APSK 4+12", Constellation.apsk()),
                ("64-QAM", Constellation.qam(6))):
    print(f"   {name:13s} " + ", ".join(f"{snr:4.0f} dB {awgn_information(c, snr):.3f} / {awgn_bmd_rate(c, snr):.3f}"
                                         for snr in (5.0, 10.0, 15.0, 20.0)))

if "--train" in sys.argv:
    import torch
    from propagon.link.engine import e2e as E
    torch.set_num_threads(4)
    print("5. Learned constellations")
    c = E.Constellation("16qam", center=True)
    E.train_geometric(c, 10.0, steps=600, lr=1e-2, n=128)
    print(f"   geometric shaping, 16 points at 10 dB: BMD rate {awgn_bmd_rate(Constellation.qam(4), 10.0):.4f} (16-QAM) -> "
          f"{awgn_bmd_rate(c.numpy(), 10.0):.4f}")
    c = E.Constellation("64qam", probabilistic=True)
    E.train_probabilistic(c, 12.0, steps=400)
    pr = c.probs.detach().numpy()
    print(f"   probabilistic shaping, 64-QAM at 12 dB: {awgn_bmd_rate(Constellation.qam(6), 12.0):.4f} (uniform) -> "
          f"{awgn_bmd_rate(c.numpy(), 12.0, probs=pr):.4f}, capacity {np.log2(1 + 10 ** 1.2):.4f}")
    n0 = 0.1
    t, d = E.Constellation(4, center=True), E.NeuralDemapper(4)
    E.train_rl(t, d, lambda x, g: x + np.sqrt(n0) * torch.randn(x.shape, dtype=x.dtype, generator=g), n0, steps=800)
    print(f"   transmitter trained without a channel model, 16 points at 10 dB: BMD rate {awgn_bmd_rate(t.numpy(), 10.0):.4f}")
