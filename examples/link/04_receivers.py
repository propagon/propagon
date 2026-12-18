"""Propagon Link module 4: channel estimation from the DM-RS and MIMO detection.

1. How well the DM-RS estimates a TDL-C channel: least squares (LS) per CDM block with linear
   interpolation against LMMSE with the delay profile measured from the pilots.
2. Soft MIMO detectors on a 2x2 i.i.d. Rayleigh channel: ZF, MMSE, K-best and ML.
3. A coded 2-layer 16QAM link over TDL-C: perfect channel knowledge against LS and LMMSE
   estimates, with MMSE and K-best detection.

Run: python examples/link/04_receivers.py   (about 40 s)
"""
import numpy as np

import propagon.link as L
from propagon import cdl
from propagon.link import channel as C

c = L.Carrier(bandwidth_mhz=20, scs_khz=30)
tdl = cdl.TDL.from_3gpp("C", delay_spread=300e-9)


def drop(rng, n_tx=1, n_rx=2, speed_kmh=30):
    return tdl.channel(fc=3.5e9, speed=speed_kmh / 3.6, times=C.channel_times(c), n_rx=n_rx, n_tx=n_tx, rng=rng)


# 1. channel-estimation accuracy (NMSE of the estimated channel over the allocation)
pdsch = L.SharedChannel(ports=(0,), start_symbol=2)
r = L.run_estimation(c, pdsch, [0, 10, 20, 30], channel_factory=drop, n_drops=8, rng=1)
print("SNR (dB)        ", r.snr_db.tolist())
for m in ("ls", "lmmse"):
    print(f"NMSE {m:5s} (dB)  ", np.round(10 * np.log10(r.nmse[m]), 1).tolist(),
          " predicted", np.round(10 * np.log10(r.predicted[m]), 1).tolist())
print("estimated / true noise variance", np.round(r.n0_ratio, 2).tolist())

# 2. detectors: uncoded bit error rate, 2 layers of 16QAM, 2 receive antennas
rng = np.random.default_rng(2)
pts, lab = L.constellation("16qam")
pts, lab = np.asarray(pts), np.asarray(lab).reshape(16, 4)
n = 20000
H = (rng.standard_normal((n, 2, 2)) + 1j * rng.standard_normal((n, 2, 2))) / np.sqrt(2)
for snr in (10, 15, 20):
    n0 = 10 ** (-snr / 10) * 2                     # Es/N0 per receive antenna, two layers of unit power
    xi = rng.integers(16, size=(n, 2))
    y = np.einsum("nru,nu->nr", H, pts[xi]) + np.sqrt(n0 / 2) * (rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2)))
    ber = {m: np.mean((L.detect(y, H, n0, "16qam", m, k=8) < 0) != lab[xi]) for m in ("zf", "mmse", "kbest", "ml")}
    print(f"2x2 16QAM at {snr} dB, BER:", {m: f"{v:.4f}" for m, v in ber.items()})

# 3. coded 2-layer link: BLER with perfect and estimated channels
pdsch2 = L.SharedChannel(ports=(0, 1), start_symbol=2)
for est, det in (("perfect", "mmse"), ("ls", "mmse"), ("lmmse", "mmse"), ("lmmse", "kbest")):
    res = L.run_coded(c, 11, "qam64", [6, 7, 8, 9], channel_factory=lambda g: drop(g, n_tx=2),
                      n_blocks=30, pdsch=pdsch2, rng=3, estimator=est, detector=det, target_errors=15)
    print(f"2 layers, MCS 11, {est:7s} + {det:5s}: BLER {np.round(res.bler, 2).tolist()}, "
          f"TBS {res.tbs}, {res.throughput_mbps.max():.1f} Mbit/s at best")
