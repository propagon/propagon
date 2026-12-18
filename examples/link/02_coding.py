"""Propagon Link, module 2: NR channel coding (TS 38.212) with MCS and TBS (TS 38.214).

1. LDPC: a 640-bit transport block at rate 0.6 (base graph 2), BLER versus Es/N0 next to the
   finite-length normal approximation, and HARQ incremental redundancy (rv 0 then rv 2).
2. Polar: a 40-bit DCI with CA-SCL decoding for list sizes 1, 2 and 8.
3. UCI: 6 bits with the (32, K) Reed-Muller code, 100 bits with the polar code.
4. The full coded link: MCS 4 to 22 of the 64QAM table over AWGN and TDL-C, BLER and
   throughput of a 20 MHz carrier.

Powered by JuliaSpace LLC.
"""
from fractions import Fraction

import numpy as np

from propagon import cdl
from propagon import link as L

rng = np.random.default_rng(1)


def bpsk_llr(bits, snr_db):
    snr = 10 ** (snr_db / 10)
    return 4 * snr * (1 - 2.0 * bits + rng.normal(0, np.sqrt(1 / (2 * snr)), bits.shape))


# 1. LDPC transport block, BLER next to the normal approximation
A, R, G = 640, Fraction(602, 1024), 1056
lay = L.sch_layout(A, R, G, 2)
print(f"TB {A} bits -> BG{lay.bg}, Z = {lay.Z}, K = {lay.K} ({lay.n_filler} filler), N = {lay.N}, E = {lay.E}")
tb = rng.integers(0, 2, (300, A)).astype(np.int8)
for snr in (-1.5, -1.0, -0.5, 0.0, 0.5):
    res = L.sch_decode(bpsk_llr(L.sch_encode(tb, R, G, 2), snr), A, R, 2)
    print(f"  Es/N0 {snr:5.1f} dB: BLER {1 - res.tb_ok.mean():.3f}   normal approximation "
          f"{float(L.bler_normal_approx(A, G, snr)):.1e}   mean iterations {res.iterations.mean():.1f}")
r0 = L.sch_decode(bpsk_llr(L.sch_encode(tb, R, G, 2, rv=0), -3.0), A, R, 2, rv=0)
r2 = L.sch_decode(bpsk_llr(L.sch_encode(tb, R, G, 2, rv=2), -3.0), A, R, 2, rv=2, buffer=r0.buffer)
print(f"  HARQ at -3 dB: BLER after rv 0 {1 - r0.tb_ok.mean():.2f}, after rv 0 + rv 2 {1 - r2.tb_ok.mean():.2f}")

# 2. DCI: CRC-aided list decoding
A, E = 40, 216
a = rng.integers(0, 2, (400, A)).astype(np.int8)
f = L.dci_encode(a, E, rnti=0x4601)
for lst in (1, 2, 8):
    bits, ok = L.dci_decode(bpsk_llr(f, -5.0), A, rnti=0x4601, list_size=lst)
    print(f"DCI {A} bits in {E}: list {lst}: BLER {np.mean(~ok | np.any(bits != a, axis=1)):.3f}")

# 3. UCI: small block code and polar code
for A, E in ((6, 32), (100, 400)):
    a = rng.integers(0, 2, (400, A)).astype(np.int8)
    bits, ok = L.uci_decode(bpsk_llr(L.uci_encode(a, E), -2.0), A)
    print(f"UCI {A} bits in {E}: BLER {np.mean(np.any(bits != a, axis=1)):.3f} at Es/N0 -2 dB")

# 4. Coded link: BLER and throughput versus SNR
car = L.Carrier(bandwidth_mhz=20, scs_khz=30)
snr = np.arange(-4.0, 22.0, 2.0)
tdl = cdl.TDL.from_3gpp("C", delay_spread=100e-9)


def drop(r):
    return tdl.channel(fc=3.5e9, speed=3 / 3.6, times=L.channel_times(car, 1), rng=r)


for m in (4, 9, 15, 22):
    awgn = L.run_coded(car, m, "qam64", snr, n_blocks=4, rng=2)
    fading = L.run_coded(car, m, "qam64", snr, channel_factory=drop, n_blocks=8, rng=3)
    print(f"MCS {m:2d}: Qm {awgn.qm}, TBS {awgn.tbs}, {awgn.code_blocks} code blocks, BG{awgn.base_graph}")
    print("   AWGN  BLER", np.array2string(awgn.bler, precision=2))
    print("   TDL-C BLER", np.array2string(fading.bler, precision=2),
          f"| peak {awgn.throughput_mbps.max():.1f} Mbit/s")
