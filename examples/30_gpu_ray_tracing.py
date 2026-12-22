"""GPU ray tracing (2.4): the BVH engine, PyTorch or CuPy backends, many transmitters at once.

Runs on the CPU with NumPy as it is. With PyTorch installed it also runs on the
best device it finds (CUDA, Apple MPS or CPU threads).
"""
import time

import numpy as np

import propagon as pg

# 1. A 16 x 16 block city and 3000 random outdoor receivers
scene = pg.city_grid(16, 16, seed=1)                       # 256 blocks, 2560 triangles
rng = np.random.default_rng(0)
rx = np.c_[rng.uniform(-600, 600, (3000, 2)), np.full(3000, 1.5)]
rx = rx[scene.inside(rx) < 0]                              # outdoor receivers only
tx = np.array([5.0, 5.0, 30.0])

# 2. The bounding volume hierarchy against the 2.3 engine
for engine in ("brute", "bvh"):                            # 2.3 engine against 2.4
    rt = pg.RayTracer(scene, max_depth=2, diffraction=True, engine=engine)
    t = time.perf_counter()
    paths = rt.trace(tx, rx, fc=3.5e9)
    print(f"{engine:5s}: {time.perf_counter() - t:5.1f} s, {paths.n_paths.sum()} paths to {len(rx)} receivers")

# 3. On PyTorch, with a million launch rays (when PyTorch is installed)
backends = pg.available_backends()
if "torch" in backends:
    device = backends["torch"][-1]                         # cuda:0 / mps / cpu
    rt = pg.RayTracer(scene, max_depth=3, diffraction=True, n_rays=1_000_000)
    with pg.use_backend("torch", device=device):
        t = time.perf_counter()
        paths = rt.trace(tx, rx, fc=3.5e9)
        print(f"torch on {device}: depth 3, a million launch rays: {time.perf_counter() - t:.1f} s")

# four base stations in one launch: one Paths object per transmitter
sites = np.array([[5.0, 5.0, 30.0], [-155.0, 5.0, 25.0], [5.0, -155.0, 25.0], [165.0, 165.0, 25.0]])
rt = pg.RayTracer(scene, max_depth=2, diffraction=True)
all_paths = rt.trace_many(sites, rx, fc=3.5e9)
gain = np.max([p.gain_db() for p in all_paths], axis=0)    # best server gain per receiver
print("median best-server path gain:", round(float(np.median(gain[np.isfinite(gain)])), 1), "dB")
