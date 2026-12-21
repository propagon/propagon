"""Gradients through the ray tracer (2.8): tune two sites for coverage, learn a
wall material from measured channels, and learn how the walls scatter.

Every step re-runs the full ray tracer, so the path set always matches the
current geometry; PyTorch gives the gradients. Needs ``pip install torch``.
Runs on the CPU in about a minute.
"""
import numpy as np
import torch

import propagon as pg
from propagon import radiomap as rm
from propagon.difftrace import DiffArray, DiffTracer, diff_radio_map

torch.manual_seed(0)
fc = 3.5e9
scene = pg.city_grid(3, 3, seed=2)                     # streets along x, y = +-40
rt = pg.RayTracer(scene, max_depth=2)
dt = DiffTracer(rt, fc)

# 1. Bearing and downtilt of two sites that maximise street coverage above -85 dBm
x = np.linspace(-110, 110, 34)
street = rm.ground(x, x, 1.5, scene)
panel = DiffArray(pg.AntennaArray(4, 4, element="3gpp"), fc)
pos = torch.tensor([[0.0, 40.0, 25.0], [-40.0, -40.0, 22.0]])
ori = torch.tensor([[90.0, 0.0, 0.0], [90.0, 0.0, 0.0]], requires_grad=True)   # start: both face north, no tilt
opt = torch.optim.Adam([ori], lr=5.0)
for step in range(30):
    m = diff_radio_map(dt, pos, street, antennas=panel, orientations=ori)
    rss = m.rss_dbm(power_dbm=43.0, softmax_temperature=1.0)            # (2, cells)
    best = 3.0 * torch.logsumexp(rss / 3.0, 0)                          # soft best server
    cover = torch.sigmoid((best - (-85.0)) / 2.0)[torch.as_tensor(street.valid)]
    loss = -cover.mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        ori[:, 1].clamp_(-5, 25)
    if step % 6 == 0 or step == 29:
        hard = (best.detach()[torch.as_tensor(street.valid)] > -85).double().mean().item()
        print(f"step {step:2d}: coverage {hard:5.1%}, bearings {ori[:, 0].detach().numpy().round(1)}, "
              f"downtilts {ori[:, 1].detach().numpy().round(1)}")

# 2. Learn the permittivity and conductivity of the walls from "measured" channels
true_eps, true_sigma = 6.5, 0.35
rng = np.random.default_rng(3)
rx = np.c_[rng.uniform(-100, 100, 60), rng.choice([-40.0, 40.0], 60) + rng.uniform(-6, 6, 60), np.full(60, 1.5)]
freqs = torch.linspace(-50e6, 50e6, 32)
with torch.no_grad():
    dt.eps_r[0], dt.sigma[0] = true_eps, true_sigma
    H_meas = dt.trace([0.0, 40.0, 25.0], rx).channel(freqs)
    dt.eps_r[0], dt.sigma[0] = 4.0, 0.05                  # wrong start
params = dt.parameters("eps_r", "sigma")
opt = torch.optim.Adam(params, lr=0.1)
for step in range(80):
    H = dt.trace([0.0, 40.0, 25.0], rx).channel(freqs)
    loss = ((H.abs() - H_meas.abs()) ** 2).sum() / (H_meas.abs() ** 2).sum()
    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        dt.eps_r.clamp_(1.0, 20.0), dt.sigma.clamp_(1e-4, 5.0)
print(f"\nlearned wall material: eps_r {dt.eps_r[0].item():.2f} (true {true_eps}), "
      f"sigma {dt.sigma[0].item():.3f} S/m (true {true_sigma})")
for t in params:
    t.requires_grad_(False)

# 3. Learn the diffuse scattering of the walls (coefficient S and the lobe
#    exponent of the directive pattern) from received power at 320 points
rt3 = pg.RayTracer(scene, max_depth=1, scattering=True, scattering_pattern="directive", max_tiles=150)
dt3 = DiffTracer(rt3, fc)
rx3 = np.c_[rng.uniform(-100, 100, 160), rng.choice([-40.0, 40.0], 160) + rng.uniform(-8, 8, 160), np.full(160, 1.5)]
rx3 = np.r_[rx3, rx3[:, [1, 0, 2]]]                    # both street directions
with torch.no_grad():
    dt3.scattering_coefficient[0], dt3.alpha_r[0] = 0.5, 6.0       # the truth
    meas = dt3.trace([0.0, 40.0, 25.0], rx3).gain_db()
    dt3.scattering_coefficient[0], dt3.alpha_r[0] = 0.2, 2.0       # wrong start
ok = meas > -250
dt3.parameters("scattering_coefficient", "alpha_r")
opt = torch.optim.Adam([{"params": [dt3.scattering_coefficient], "lr": 0.05},
                        {"params": [dt3.alpha_r], "lr": 0.5}])
for step in range(60):
    loss = ((dt3.trace([0.0, 40.0, 25.0], rx3).gain_db() - meas)[ok] ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        dt3.scattering_coefficient.clamp_(0.01, 0.99), dt3.alpha_r.clamp_(1.0, 20.0)
print(f"\nlearned scattering: S {dt3.scattering_coefficient[0].item():.3f} (true 0.5), "
      f"alpha_r {dt3.alpha_r[0].item():.2f} (true 6), RMS error {loss.item() ** 0.5:.3f} dB")
