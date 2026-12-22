"""Every waveform and multiple access (Link 3.5).

1. Six ways to shape a multicarrier signal (CP-OFDM, WOLA, UFMC, filtered OFDM, FBMC, GFDM): overhead,
   interference they cause themselves, leakage into a neighbour, guard band for -45 dB;
2. two users with different subcarrier spacings side by side: interference against the guard band;
3. a coded link next to a neighbour that is not synchronised and 15 dB stronger, then alone on a 500 km/h train;
4. downlink NOMA against splitting the band between a near and a far user;
5. uplink NOMA of TR 38.812, 6 users on 6 resource blocks, against the 3GPP companies' results;
6. SCMA: six users on four resources, message passing against the union bound;
7. rate splitting, SDMA and NOMA with four antennas, with perfect and with imperfect channel knowledge;
8. carriers beyond NR: 400 MHz at 7 GHz, and the best subcarrier spacing at 140 GHz.

    python examples/link/20_waveforms_multiaccess.py       # about a minute and a half on a laptop CPU
"""
import numpy as np

from propagon.link import PhaseNoise, multicarrier as M, noma, ratesplitting as R, scma, waveforms as W
from propagon.link.widecarrier import WideCarrier, numerology_tradeoff

KINDS = ("cp-ofdm", "wola", "ufmc", "f-ofdm", "gfdm", "fbmc-hermite", "fbmc-phydyas")

# 1. The waveforms on 24 subcarriers of 15 kHz (2 resource blocks), 14 symbols
print("1. One slot of 24 subcarriers; prefix (or filter) 7 % of a symbol")
print("   waveform         efficiency  own SIR (dB)  leakage 1 subcarrier away (dB)  guard for -45 dB (kHz)")
for kind in KINDS:
    w = M.multicarrier(kind, 24, 14, 15e3, 128)
    sir = min(M.link_matrices(w).sir_db, 200)
    print(f"   {w.name:15s}  {w.efficiency:9.3f}  {'exact' if sir > 150 else f'{sir:.0f}':>11s}  {M.leakage(w, 1):25.1f}"
          f"  {M.guard_band(w) / 1e3:22.0f}")

# 2. A 30 kHz user beside a 15 kHz user, same power per hertz
print("\n2. Interference (dB) from a 30 kHz neighbour into a 15 kHz user, by guard band")
guards = [0, 1, 2, 4, 8]
print("   guard (kHz)    ", "  ".join(f"{15 * g:6d}" for g in guards))
for kind in KINDS:
    row = []
    for g in guards:
        victim = M.multicarrier(kind, 24, 14, 15e3, 128, first=-25 - g)
        other = M.multicarrier(kind, 12, 14, 30e3, 64, first=0)
        row.append(10 * np.log10(M.neighbour_interference(victim, other, 37).mean()))
    print(f"   {victim.name:15s}", "  ".join(f"{v:6.1f}" for v in row))

# 3. Coded links: 64QAM rate 1/2 beside a strong neighbour, 16QAM rate 1/2 on a train
print("\n3. Block error rate of 64QAM rate 1/2, AWGN, an unsynchronised neighbour 15 dB stronger, 15 kHz guard")


others = {}


def neighbour(w, rng):
    """The same waveform just above ``w``, at a random time offset, 15 dB stronger."""
    if w.name not in others:
        others[w.name] = M.multicarrier(w.kind if w.kind != "fbmc" else f"fbmc-{w.prototype}", 24, 14, 15e3, 128, first=1)
    return [(others[w.name], int(rng.integers(128)), 15.0)]


wfs = [M.multicarrier(k, 24, 14, 15e3, 128, first=-24) for k in KINDS]
snr = [10, 12, 14, 18, 22]
print("   SNR (dB)       ", "  ".join(f"{s:5d}" for s in snr))
for name, r in M.run_multicarrier(wfs, None, snr, mcs=(6, 0.5), n_frames=20, neighbour=neighbour, rng=1).items():
    print(f"   {name:15s} ", "  ".join(f"{b:5.2f}" for b in r.bler), f"  peak {r.peak_throughput:.2f} bit/s/Hz")
print("   Alone at 500 km/h, 4 GHz, TDL-C 300 ns, 16QAM rate 1/2: mean SINR (dB) after the receiver")
train = W.tdl_channel("C", 300e-9, 4e9, 500 / 3.6)
wfs = [M.multicarrier(k, 24, 14, 15e3, 64) for k in KINDS]
for name, r in M.run_multicarrier(wfs, train, [10, 20, 30], mcs=(4, 0.5), n_frames=20, rng=2).items():
    print(f"   {name:15s} ", "  ".join(f"{b:5.1f}" for b in r.sinr_db), "  BLER", "  ".join(f"{b:4.2f}" for b in r.bler))

# 4. Downlink NOMA, near user at 20 dB and far user at 0 dB
print("\n4. Downlink, near user 20 dB, far user 0 dB: near user's rate for the same far rate (bit/s/Hz)")
a = np.linspace(0, 1, 401)
near, far = noma.noma_rates(20, 0, a)
on, of = noma.oma_rates(20, 0, a)
for target in (0.25, 0.5, 0.75):
    print(f"   far {target:.2f}: NOMA {np.interp(target, far, near):.2f}, split band {np.interp(target, of, on):.2f}")
r = noma.run_downlink_noma(20, 3, 0.8, near=("16qam", 0.6), far=("qpsk", 0.4), n_blocks=20, rng=3)
print(f"   coded: near 16QAM 0.6 BLER {r.bler_near:.2f}, far QPSK 0.4 BLER {r.bler_far:.2f}, {r.throughput:.2f} bit per symbol")

# 5. Uplink NOMA, TR 38.812 case 2: 160-bit blocks, TDL-C 300 ns, 2 receive antennas
c = noma.noma_cases()[2]
ref = noma.company_results(2, 6)
print(f"\n5. Uplink, 6 users of {c.tbs} bits on 6 resource blocks: SNR at 10 % block errors")
for sf, spreading in ((1, "none"), (2, "chirp"), (4, "chirp")):
    r = noma.run_uplink_noma(6, c.tbs, [-7, -6, -5, -4, -3, -2], spreading, sf, n_slots=60, rng=4)
    print(f"   spreading {sf}, code rate {r.code_rate:.2f}: {r.snr_at_10pct:5.1f} dB")
print(f"   3GPP companies ({len(ref['required_snr_db'])} curves): {ref['low']:.1f} to {ref['high']:.1f} dB, median {ref['median']:.1f} dB")

# 6. SCMA, 6 users on 4 resources
cb = scma.scma_codebook("huang-c")
eb = [4, 6, 8, 10]
r = scma.run_scma(cb, eb, n_words=60000, rng=5)
print(f"\n6. SCMA, {cb.load:.0%} load, minimum distance {cb.min_distance():.2f}")
print("   Eb/N0 (dB)  ", eb, "\n   BER         ", " ".join(f"{b:.1e}" for b in r.ber),
      "\n   union bound ", " ".join(f"{b:.1e}" for b in cb.ber_bound(eb)))

# 7. Four antennas, two users 20 degrees of phase step apart, 20 dB
print("\n7. Four antennas, two users, 20 dB: sum rate (bit/s/Hz)")
rng = np.random.default_rng(6)
for deg in (10, 20, 40, 60):
    H = np.exp(-1j * np.outer([0, np.deg2rad(deg)], np.arange(4)))
    v = {s: R.optimize_precoders(H, 100.0, s) for s in R.SCHEMES}
    print(f"   phase step {deg:2d} deg: " + ", ".join(f"{s.upper()} {q.sum_rate:5.2f}" for s, q in v.items())
          + f", capacity {R.dpc_sum_rate(H, 100.0):5.2f}; common power {v['rsma'].common_power:.0%}")
gain = []
for _ in range(20):
    H = (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))) / np.sqrt(2)
    err = (rng.standard_normal((100, 2, 2)) + 1j * rng.standard_normal((100, 2, 2))) * np.sqrt(0.063 / 2)
    gain.append([R.optimize_precoders(H, 1000.0, s, samples=H + err, starts=0, n_iter=60).sum_rate for s in ("rsma", "sdma")])
g = np.mean(gain, axis=0)
print(f"   two antennas, 30 dB, channel error -12 dB: RSMA {g[0]:.2f}, SDMA {g[1]:.2f}")

# 8. Beyond NR's grid
c = WideCarrier(bandwidth_mhz=400, scs_khz=30)
print(f"\n8. 400 MHz at 30 kHz: {c.n_rb} resource blocks (NR stops at 275), {c.nfft}-point FFT")
pn = [PhaseNoise.from_3gpp("38.803-ex2", 140e9, s) for s in ("bs", "ue")]
print("   140 GHz, 2 GHz, 30 km/h, paths to 60 ns, 25 dB SNR:")
for t in numerology_tradeoff([120e3 * 2 ** k for k in range(7)], 2e9, 30 / 3.6 * 140e9 / 3e8, [0, 20e-9, 60e-9], [1, 0.1, 0.01], pn, 25):
    print(f"   {t.scs / 1e3:5.0f} kHz: phase noise {t.phase_noise_sir_db:5.1f} dB, delay {min(t.delay_sir_db, 99):5.1f} dB, "
          f"Doppler {t.doppler_sir_db:5.1f} dB, {t.efficiency:.2f} bit/s/Hz")
