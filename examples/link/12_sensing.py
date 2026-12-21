"""Propagon Link 2.2.0 (Link 3.0 module 2): sensing waveforms (joint communication and sensing).

The transmitter of a data frame listens to its echoes: a monostatic radar on the frames of
Propagon Link's 6G waveforms, at 28 GHz with 120 kHz subcarriers.

1. Range and velocity resolution of a 256 x 32 frame (30.72 MHz, 0.29 ms).
2. Ranging sidelobes of random data, the result of Liu et al. (arXiv:2407.06691): the exact mean
   periodic sidelobe of every waveform and constellation next to a Monte Carlo estimate.
3. One frame, three targets: CFAR detections and maximum-likelihood estimates with the three
   processing chains (matched filter, periodic matched filter, reciprocal filter).
4. Accuracy versus SNR: RMSE of range and velocity against the Cramer-Rao bound.
5. A weak target next to a strong one: the data sidelobes of single carrier, AFDM and 16QAM
   bury it; OFDM with QPSK, or the reciprocal filter, keeps it.
6. A TR 38.901 ISAC channel (UMi, a TRP sensing a car): static background 20 to 35 dB above
   the car, removed with the known frame, then detection, over eight random drops.

Run: python examples/link/12_sensing.py   (about 10 seconds)
"""
import numpy as np

from propagon.antenna import AntennaArray
from propagon.isac import ISACSimulation, SensingNode, SensingTarget
from propagon.link import sensing as S
from propagon.link import waveforms as W

# 1. A 256 x 32 OFDM frame at 28 GHz with 120 kHz subcarriers
FC, SCS = 28e9, 120e3

print("1. A 256 x 32 frame at 28 GHz, 120 kHz subcarriers")
w = W.OFDM(256, 32, SCS)
res = S.sensing_resolution(w, FC)
print(f"  {w}: {w.n_samples} samples, {w.duration * 1e3:.3f} ms")
print(f"  range resolution {res['range_resolution']:.2f} m, inside the prefix up to {res['prefix_range']:.0f} m, "
      f"one block {res['block_range']:.0f} m")
print(f"  velocity resolution {res['velocity_resolution']:.1f} m/s, unambiguous +-{res['max_velocity']:.0f} m/s")

print("\n2. Mean periodic ranging sidelobe, in units of 1/n (n = 512 symbols: 64 x 8), theory / Monte Carlo")
wfs = [W.waveform(k, 64, 8, SCS) for k in ("ofdm", "dfts-ofdm", "cp-otfs", "otfs", "afdm", "ocdm")]
cases = [("qpsk", 1.0), ("16qam", 1.0), ("256qam", 1.0), ("gaussian", 1.0), ("qpsk", 0.25)]
print("  " + " " * 12 + "".join(f"{s + ('' if a == 1 else ' 1/4'):>16s}" for s, a in cases))
print("  " + " " * 12 + "".join(f"{f'mu4 = {S.symbol_kurtosis(s, a):.3f}':>16s}" for s, a in cases))
for wf in wfs:
    row = []
    for s, a in cases:
        th = S.ranging_sidelobes_theory(wf, s, a)[1:].mean() * wf.n
        mc = S.ranging_sidelobes(wf, s, 400, a, rng=1)[1:].mean() * wf.n
        row.append(f"{th:7.3f} /{mc:6.3f}")
    print(f"  {wf.name:12s}" + "".join(f"{r:>16s}" for r in row))
print("  OFDM: (mu4 - 1); single carrier, CP-OTFS, AFDM, OCDM: 1; OTFS mixes both (OFDM's level every n_sub lags).")
print("  So OFDM is lowest for QAM and PSK (mu4 < 2) and single carrier for sparse symbols (mu4 > 2).")

print("\n3. One 16QAM frame, three targets, 4 receive antennas")
targets = [S.RadarTarget(42.0, -15.0, 20.0, -8.0), S.RadarTarget(70.0, 8.0, -10.0, -14.0),
           S.RadarTarget(160.0, 30.0, 35.0, -16.0)]
rng = np.random.default_rng(3)
s = w.modulate(S.random_symbols("16qam", w.n, rng))
paths = S.radar_paths(targets, FC, n_rx=4, rng=rng)
y = S.radar_echo(w, s, paths, 1.0, rng=rng)
phases = np.angle(paths.gain[0])
crb = S.sensing_crb(w, s, [S.RadarTarget(t.range, t.velocity, t.angle, t.snr_db, p) for t, p in zip(targets, phases)],
                    FC, 1.0, 4)
for t, c in zip(targets, crb):
    print(f"  truth {t.range:6.1f} m {t.velocity:6.1f} m/s {t.angle:6.1f} deg   bound +-{c[0]:.2f} m +-{c[1]:.2f} m/s "
          f"+-{c[2]:.2f} deg")
for proc in S.PROCESSING:
    rd = S.range_doppler(w, s, y, proc, 1.0, fc=FC, max_range=300.0)
    est = S.estimate_targets(w, s, y, rd, S.detect_targets(rd, 1e-6), FC, 1.0, p_fa=1e-6)
    print(f"  {proc:10s} peak {rd.snr_db.max():5.1f} dB: " +
          "; ".join(f"{e.range:.2f} m {e.velocity:.2f} m/s {e.angle:.2f} deg" for e in sorted(est, key=lambda e: e.range)))
print("  The estimates agree: the refinement fits the received samples, the processing only finds the cells.")
print("  Beyond the prefix (88 m) the cyclic and reciprocal maps lose a growing part of an echo to")
print("  inter-block interference (0.5 dB at 160 m, 1.8 dB at 300 m on this frame).")

print("\n4. Range and velocity RMSE / Cramer-Rao bound versus the per-sample SNR (one target, 60 frames)")
wfs = [W.waveform(k, 64, 32, SCS) for k in ("ofdm", "dfts-ofdm", "otfs", "afdm")]
snr = [-25.0, -20.0, -15.0, -10.0, -5.0]
out = S.run_sensing(wfs, [S.RadarTarget(60.0, 15.0, 0.0, -10.0)], snr, FC, "16qam", 1, "matched", 60, rng=4)
print(f"  SNR (dB) {snr}")
for name, r in out.items():
    print(f"  {name:11s} Pd {np.round(r.pd[:, 0], 2)}  range {np.round(r.rmse[:, 0, 0] / r.crb[:, 0, 0], 2)}  "
          f"velocity {np.round(r.rmse[:, 0, 1] / r.crb[:, 0, 1], 2)}")
print("  Once detected, every waveform reaches its bound (within the spread of 60 frames, about 10 %),")
print("  and the bounds of all waveforms are within 3 % of each other: same bandwidth, same duration.")

print("\n5. A target 29 dB weaker than its neighbour (30 m, +10 dB; 55 m, -19 dB per sample): detection probability")
wfs = {"OFDM": W.OFDM(256, 32, SCS), "DFT-s-OFDM": W.DFTsOFDM(256, 32, SCS), "AFDM": W.AFDM(256, 32, SCS)}
pair = [S.RadarTarget(30.0, 10.0, 0.0, 10.0), S.RadarTarget(55.0, -12.0, 0.0, -19.0)]
for scheme in ("qpsk", "16qam"):
    for proc in S.PROCESSING:
        r = S.run_sensing(wfs, pair, None, FC, scheme, 1, proc, 10, rng=5)
        print(f"  {scheme:6s} {proc:10s} " + "  ".join(
            f"{k} {'-' if v.processing == 'skipped' else f'{v.pd[0, 1]:.1f}'}" for k, v in r.items()))
print("  The strong echo's data sidelobes (Liu et al.) mask the weak one, except for OFDM with QPSK (none)")
print("  and with the reciprocal filter (no data sidelobes; for 16QAM 2.8 dB of noise enhancement).")

print("\n6. TR 38.901 ISAC channel, UMi at 28 GHz: a TRP 10 m high senses a car 43 m away at 20 m/s (40 dBm, NF 7 dB)")
fs = w.sample_rate
for seed in range(1, 9):
    sim = ISACSimulation("UMi", FC, seed=seed)
    trp = SensingNode([0, 0, 10.0], "trp", array=AntennaArray.omni("V"))
    car = SensingTarget([40.0, 15.0, 0], "vehicle", velocity=(-20.0, 0, 0))
    ch = sim.run(trp, None, [car], background=True)
    p, comp = S.isac_paths(ch, tx_power_dbm=40.0, noise_dbm=S.thermal_noise_dbm(fs, 7.0))
    s = w.modulate(S.random_symbols("qpsk", w.n, np.random.default_rng(seed)))
    y = S.radar_echo(w, s, p, 1.0, rng=seed)
    yc, _ = S.remove_static(w, s, y, max_range=400.0)
    rd = S.range_doppler(w, s, yc, "matched", 1.0, fc=FC, max_range=400.0)
    est = S.estimate_targets(w, s, yc, rd, S.detect_targets(rd, 1e-6), FC, 1.0, p_fa=1e-6)
    g = np.abs(p.gain[0]) ** 2
    i = np.flatnonzero(comp == 0)[np.argmax(g[comp == 0])]
    found = ", ".join(f"{e.range:.1f} m {e.velocity:.1f} m/s" for e in est) or "nothing"
    print(f"  drop {seed}: car {10 * np.log10(g[comp == 0].sum()):6.1f} dB, background {10 * np.log10(g[comp < 0].sum()):5.1f} dB "
          f"per sample; strongest car path {S.C * ch.delays[i] / 2:.1f} m {-S.C * ch.doppler[i] / (2 * FC):.1f} m/s; found: {found}")
print("  The car is found whenever its links are line of sight; NLOS drops leave it 60 dB or more below the noise.")
