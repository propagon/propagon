"""Propagon System, module 2: users and traffic.

* Reproduces the TR 38.901 Table 7.8-2 full calibration (BS antenna
  configuration 1, fast fading) for UMa at 6 GHz and prints the gap to the
  3GPP company averages for coupling loss and wideband SIR.
* Builds fast-fading channels per resource block for a small UMa drop and
  shows how one user's channel changes over frequency and over 5 ms.
* Generates XR (TR 38.838) and FTP model 3 traffic and prints the offered
  load and packet statistics.
"""
import numpy as np

import propagon as pg
from propagon.system import (FTPModel3, Network, NetworkChannel, PeriodicTraffic, XRTraffic,
                             calibrate_full, link_budget, mixed_arrivals)

# 1. 3GPP full calibration (fast fading, BS config 1)
r = calibrate_full("UMa", 6e9, n_ue=570, drops=1, n_prb=26, seed=1)
for name, sign in (("coupling_loss", -1), ("sir", 1)):        # coupling loss is stored as a gain
    m = r[name]
    print(f"38.901 UMa 6 GHz {name}: median {sign * m['propagon'][9]:.1f} dB "
          f"(3GPP {sign * m['ref'][9]:.1f}), largest gap over the percentiles {m['max_error_db']:.1f} dB")

# 2. Fast-fading channels of a small drop
net = Network.preset("38.901-UMa", fc=3.5e9)
ues = net.drop_ues(per_cell=1, seed=2)
lb = link_budget(net, ues, seed=2)
ch = NetworkChannel(lb, n_sites=3, ue_antenna=pg.AntennaArray(1, 1, "X", "omni"), scs=30e3, seed=2)
H0, H5 = ch.response(0.0, users=[0])[0], ch.response(5e-3, users=[0])[0]
serving = int(np.where(ch.links[0] == lb.serving[0])[0][0])
g0 = 10 * np.log10((np.abs(H0[serving]) ** 2).sum((-1, -2)))      # per resource block (dB)
g5 = 10 * np.log10((np.abs(H5[serving]) ** 2).sum((-1, -2)))
print(f"user 0: {H0.shape[1]} resource blocks, serving-cell gain {g0.min():.1f} to {g0.max():.1f} dB "
      f"across the band; mean change after 5 ms {np.mean(np.abs(g5 - g0)):.2f} dB "
      f"at {ues.speed_kmh[0]:.0f} km/h")

# 3. Traffic
duration = 1.0
xr = XRTraffic("VR", rate_mbps=30).arrivals(n_ues=20, duration=duration, seed=3)
s = xr.summary(duration)
print(f"XR VR 30 Mbps: {s['packets']} packets from 20 users, mean {s['mean_bytes'] / 1e3:.1f} kB, "
      f"offered {s['offered_mbps']:.0f} Mbps")
ftp = FTPModel3(rate=2.0).arrivals(n_ues=20, duration=duration, seed=3)
print(f"FTP model 3 (2 files/s per user, 0.5 MB): {len(ftp)} files, "
      f"offered {ftp.offered_bps(duration) / 1e6:.0f} Mbps")
mix = mixed_arrivals([XRTraffic("AR", rate_mbps=30), PeriodicTraffic.pose_ul()], n_ues=20,
                     duration=duration, seed=3)
print("mixed XR AR + UL pose:", {n: int(np.sum(mix.flow == i)) for i, n in enumerate(mix.names)},
      f"(DL {len(mix.only('DL'))} / UL {len(mix.only('UL'))} packets)")
