"""Propagon Link 3.0 module 3: neural receivers.

1. Train a small neural receiver (QPSK, one antenna) for a few hundred steps: the API.
2. The shipped 16QAM receiver (two antennas; tools/train_neural_receiver.py) against perfect
   CSI, LMMSE and LS on TDL-A 100 ns, a channel model it never saw: the BMD rate at 15 dB
   against speed with one and two DM-RS symbols, and per OFDM symbol at 120 km/h.
3. The coded link on 24 PRBs (the receiver was trained on 6): MCS 13 at 120 km/h with one DM-RS
   symbol, and MCS 10 at 500 km/h with two; with --full also MCS 13 at 30 km/h with one DM-RS
   symbol and at 120, 250 and 500 km/h with two.

Run: python examples/link/13_neural_receiver.py [--full]   (about 2 minutes; --full about 6)
"""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # four training threads on four cores

import numpy as np

import propagon.link as L
from propagon import cdl
from propagon.link import channel as C
from propagon.link import neural as N

# 1. training from scratch (6 PRBs at 30 kHz, TDL-B/C, 0-120 km/h, 0-16 dB)
small = N.NeuralReceiver(n_rx=1, scheme="qpsk", channels=16, dilations=((1, 1), (2, 2), (4, 2)), rng=1)
hist = N.train_receiver(small, steps=300, batch=16, speed=(0.0, 120 / 3.6), snr_db=(0.0, 16.0), workers=4,
                        log_every=100, rng=2)
print(f"{small}: BMD rate {np.round(hist.bmd_rate, 3).tolist()} after {hist.steps.tolist()} steps "
      f"({hist.seconds:.0f} s)")

# 2. the shipped receiver on an unseen channel model
rx = N.load_receiver("16qam")
print(rx, "trained", rx.info["training"]["steps"], "steps")
names = ("perfect", "lmmse", "ls", "neural")
for add in (0, 1):
    pdsch = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=add))
    print(f"BMD rate at 15 dB, TDL-A 100 ns, {add + 1} DM-RS symbol(s), speed: " + " / ".join(names))
    for v in (30, 120, 250, 500):
        r = N.evaluate_receivers(rx, pdsch=pdsch, n=24, model="A", speed=v / 3.6, snr_db=15.0, rng=[add, v, 15])
        print(f"  {v:3d} km/h: " + " / ".join(f"{r[k]['bmd_rate']:.3f}" for k in names)
              + f"   (best LLR scaling: LMMSE {r['lmmse']['scale']:.2f}, neural {r['neural']['scale']:.2f})")
r = N.evaluate_receivers(rx, n=24, model="A", speed=0.0, snr_db=5.0, rng=[0, 0, 5])
print("static channel at 5 dB, one DM-RS symbol: " + " / ".join(f"{r[k]['bmd_rate']:.3f}" for k in names))
r = N.evaluate_receivers(rx, n=24, model="A", speed=120 / 3.6, snr_db=15.0, rng=[0, 120, 15])
print("per OFDM symbol at 120 km/h (DM-RS on symbol 2):")
for k in ("lmmse", "neural"):
    print(f"  {k:7s}", np.round(r[k]["per_symbol"], 2).tolist())

# 3. coded link, common random numbers for every receiver


def at10(snr, bler):
    """The SNR of 10 % BLER, interpolated on log BLER."""
    for i, b in enumerate(bler):
        if b <= 0.1:
            if i == 0:
                return f"<= {snr[0]} dB"
            t = (np.log(bler[i - 1]) - np.log(0.1)) / (np.log(bler[i - 1]) - np.log(max(b, 1e-3)))
            return f"{snr[i - 1] + t * (snr[i] - snr[i - 1]):.1f} dB"
    return "not reached"


c = L.Carrier(n_rb=24, scs_khz=30)
tdl = cdl.TDL.from_3gpp("A", delay_spread=100e-9)
cases = [(13, 120, 0, [4, 5, 6, 7, 8, 9]), (10, 500, 1, [3, 6, 9, 12, 15, 18])]
if "--full" in sys.argv:
    cases = [(13, 30, 0, [2, 3, 4, 5, 6]), cases[0], (13, 120, 1, [1, 2, 3, 4, 5, 6]),
             (13, 250, 1, [2, 3, 4, 5, 6, 7]), (13, 500, 1, [6, 9, 12, 15, 18, 21]), cases[1]]
for mcs, v, add, snr in cases:
    pdsch = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=add))

    def drop(g, v=v):
        return tdl.channel(fc=4e9, speed=v / 3.6, times=C.channel_times(c), n_rx=2, rng=g)
    for name in ("perfect", "lmmse", "neural"):
        kw = {"receiver": rx} if name == "neural" else {"estimator": name}
        res = L.run_coded(c, mcs, "qam64", snr, channel_factory=drop, n_blocks=100, pdsch=pdsch, rng=13,
                          target_errors=25, **kw)
        print(f"MCS {mcs}, {v} km/h, {add + 1} DM-RS, {name:7s}: 10 % BLER at {at10(snr, res.bler)}, "
              f"BLER {np.round(res.bler, 3).tolist()} at {snr} dB")
