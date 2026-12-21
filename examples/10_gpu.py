"""GPU backends: the same frequency response on NumPy and, if installed, PyTorch/CuPy.

Run with:  python examples/10_gpu.py
"""
import time

import numpy as np

import propagon as pg

# 1. One link with a 64-port base station
sim = pg.Simulation("UMa", fc=3.5e9, seed=1)
bs = pg.Transmitter([0, 0, 25], pg.AntennaArray(4, 8, "X", "3gpp"))           # 64 ports
ue = pg.Receiver(pg.Track.linear([80, 40, 1.5], heading=0.0, distance=2.0, speed=3, spacing=0.1),
                 pg.AntennaArray(1, 2, "X", "omni"))                          # 4 ports
ch = sim.run(bs, ue)
print("coefficients (time, rx, tx, path):", ch.coeff.shape)
print("available backends:", pg.available_backends())

# 2. The same frequency response on every backend this machine has
ref = None
for name, devices in pg.available_backends().items():
    for dev in devices[:2]:
        for prec in ("double", "single"):
            with pg.use_backend(name, device=None if name == "numpy" else dev, precision=prec) as be:
                ch.frequency_response(100e6, 64)                                # warm-up
                t = time.perf_counter()
                H = ch.frequency_response(400e6, 3300)                          # 400 MHz, 3300 SC
                be.synchronize()
                dt = time.perf_counter() - t
            ref = H if ref is None else ref
            err = np.max(np.abs(H - ref)) / np.max(np.abs(ref))
            print(f"{name:6s} {be.device or 'cpu':7s} {be.precision:6s} {H.shape} "
                  f"{dt * 1e3:7.1f} ms   max rel. diff {err:.1e}")
