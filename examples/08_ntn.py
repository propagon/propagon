"""Non-terrestrial networks (TR 38.811): a LEO pass and a GEO Ka-band drop.

1. A LEO satellite at 600 km passes over a pedestrian in an urban street at
   2 GHz (S band). The satellite steers its 10-wavelength reflector at the user;
   path loss, LOS state, delay and Doppler change along the pass.
2. Users in a suburban area see a GEO satellite at 30 deg elevation in the Ka band
   (20 GHz), with gaseous absorption and tropospheric scintillation.
3. The link-level NTN-TDL-C model with the satellite Doppler shift.
"""
import numpy as np

import propagon as pg
from propagon import ntn

# 1. LEO pass -----------------------------------------------------------------
ue_pos = (0.0, 0.0, 1.5)
t = np.arange(-120.0, 120.0, 0.5)
track = ntn.satellite_pass(600e3, t, max_elevation_deg=90, ue_position=ue_pos)
sat = pg.Transmitter(track=track, array=ntn.satellite_antenna(10), name="leo")
ue = pg.Receiver(pg.Track(np.tile(ue_pos, (t.size, 1)), t), pg.AntennaArray.omni())
sim = pg.Simulation("NTN-Urban", fc=2e9, seed=4)
ch = sim.run(sat, ue)
el = ntn.elevation_of(track.positions, ue_pos)
gain = 10 * np.log10((np.abs(ch.coeff) ** 2).sum(axis=(1, 2, 3)))
print("LEO pass, NTN-Urban, 2 GHz")
for seg in ch.segments:
    k = seg["start"]
    print(f"  t={t[k]:6.1f} s  elevation {el[k]:5.1f} deg  {seg['state']:4s}  "
          f"Doppler {ntn.satellite_doppler_hz(2e9, el[k], 600e3) * np.sign(-t[k]) / 1e3:6.1f} kHz  "
          f"channel gain {gain[k]:6.1f} dB")

# 2. GEO Ka-band drop ---------------------------------------------------------
sim = pg.Simulation("NTN-Suburban", fc=20e9, seed=5)
geo = ntn.satellite_transmitter(30.0, 0.0, 35786e3, (0, 0, 1.5),
                                array=ntn.satellite_antenna(peak_gain_dbi=58.5))
losses = []
for k in range(200):
    ls = sim.large_scale(geo, pg.Receiver(position=(30.0 * k, 0, 1.5), name=f"u{k}"))
    losses.append((ls["los"], ls["loss_db"][0]))
los = np.array([x[0] for x in losses])
loss = np.array([x[1] for x in losses])
print(f"\nGEO Ka band: LOS {los.mean():.0%} (table 91.9 %), median loss {np.median(loss):.1f} dB, "
      f"FSPL {ntn.free_space_loss_db(ntn.slant_range(30, 35786e3), 20):.1f} dB, "
      f"gas {pg.absorption.slant_path_loss_db(20, 30):.2f} dB, "
      f"scintillation {ntn.scintillation_loss_db(20, 30):.2f} dB")

# 3. Link level ---------------------------------------------------------------
tdl = ntn.ntn_tdl("NTN-TDL-C", delay_spread=50e-9, fc=2e9, times=np.arange(0, 0.01, 1e-5),
                  ue_speed=3 / 3.6, elevation_deg=50, altitude_m=600e3, rng=1)
print(f"\nNTN-TDL-C: taps at {np.round(tdl['delays'] * 1e9, 1)} ns, "
      f"satellite Doppler {tdl['doppler_sat'] / 1e3:.1f} kHz")
