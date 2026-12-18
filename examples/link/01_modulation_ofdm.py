"""Propagon Link, module 1: NR modulation and OFDM on Propagon channels.

Builds a 100 MHz, 30 kHz NR carrier (273 RB, TS 38.104), maps bits to 256QAM (TS 38.211
Clause 5.1), runs OFDM with WOLA windowing, passes the signal through a TDL-C channel at
120 km/h sample by sample, and compares the uncoded BER with the exact AWGN and Rayleigh
curves. Powered by JuliaSpace LLC.
"""
import numpy as np

from propagon import cdl
from propagon import link as L

c = L.Carrier(bandwidth_mhz=100, scs_khz=30)
print(c)
print("CP lengths (samples):", c.describe()["cp_samples"], "| slot:", c.slot_samples(), "samples")

# 1. AWGN: simulated BER equals the exact curve for every NR modulation
for scheme in ["qpsk", "16qam", "64qam", "256qam", "1024qam"]:
    r = L.run_uncoded(L.Carrier(n_rb=52, scs_khz=30), scheme, [10, 20, 30], domain="time", rng=1)
    print(f"{scheme:8s} sim {np.array2string(r.ber, precision=4)}  exact {np.array2string(r.reference['awgn'], precision=4)}")

# 2. Spectrum: windowing pulls in the out-of-band emission
g = L.modulate(L.random_bits(c.n_sc * 14 * 8, 2), "256qam").reshape(1, c.n_sc, 14, order="F")
for w in (0, 64):
    f, p = L.psd(L.ofdm_modulate(g, c, window=w)[0], c.sample_rate, 2048)
    oob = np.mean(p[np.abs(f) > 0.55 * c.occupied_bandwidth])
    print(f"window {w:3d} samples: mean out-of-band PSD {oob:6.1f} dB")

# 3. A fading, moving channel, sample by sample (Doppler -> inter-carrier interference)
tdl = cdl.TDL.from_3gpp("C", delay_spread=100e-9)
small = L.Carrier(n_rb=51, scs_khz=30)


def draw(rng, kmh=120.0):
    return tdl.channel(fc=3.5e9, speed=kmh / 3.6, times=L.channel_times(small, 2, per_sample=2), rng=rng)


r = L.run_uncoded(small, "16qam", [10, 20, 30, 40], channel_factory=draw, n_drops=4, n_slots=2,
                  domain="time", rng=3)
print("TDL-C 120 km/h, 16QAM BER:", np.array2string(r.ber, precision=4),
      "| flat Rayleigh:", np.array2string(r.reference["rayleigh_flat"], precision=4))
