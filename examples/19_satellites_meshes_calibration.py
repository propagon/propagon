"""Satellite constellations, mesh diffraction, analysis helpers and calibrations (v1.9)."""
import warnings

import numpy as np

import propagon as pg
from propagon import analysis as A
from propagon import mesh

warnings.simplefilter("ignore")

# --- a Walker-delta LEO constellation seen from Munich ---------------------------
leo = pg.Constellation.walker_delta(550e3, 53.0, n_planes=24, sats_per_plane=22, phasing=1,
                                    epoch="2026-12-12T08:00:00Z")
t = np.arange(0, 600, 10.0)
v = leo.ue_perspective(48.14, 11.58, 0.0, t, min_elevation_deg=25)
serv = leo.serving(48.14, 11.58, t, min_elevation_deg=25)
print(f"{leo.n_sat} satellites, period {leo.orbit_period()[0] / 60:.1f} min, "
      f"{v['visible'].any(1).sum()} visible above 25 deg in 10 min, serving now: {leo.names[serv[0]]}")
k = serv[0]
fd = -v["radial_velocity"][k] / 299792458.0 * 2e9
print(f"Doppler at 2 GHz over the pass: {fd.min() / 1e3:.1f} .. {fd.max() / 1e3:.1f} kHz")
# ... as a moving transmitter in a Propagon simulation
tr = leo.subset([k]).tracks(48.14, 11.58, t[:30], height_m=1.5)[0]
sim = pg.Simulation("NTN-Rural", fc=2e9, seed=1)
ch = sim.run(pg.Transmitter(track=tr, array=pg.ntn.satellite_antenna(10)),
             pg.Receiver(track=pg.Track(np.tile([0, 0, 1.5], (30, 1)), t[:30])))
print("satellite channel:", ch.coeff.shape)

# --- GEO from TLEs / GSO helper -------------------------------------------------
geo = pg.Constellation.gso(3, longitude_deg=19.2)
print("GSO sub-satellite longitudes:", np.round(geo.ground_track([0.0])[1][:, 0], 2))

# --- Fresnel-bundle diffraction over a building -----------------------------------
scene = pg.Scene()
scene.add_building([[200, -50], [260, -50], [260, 50], [200, 50]], height=22.0)
for h_rx in (10, 20, 30):
    L = mesh.diffraction_loss(scene, [0, 0, 25.0], [500, 0, h_rx], 3.5e9)
    print(f"RX at {h_rx} m: diffraction loss {L:.1f} dB")

# --- analysis helpers ---------------------------------------------------------------
rng = np.random.default_rng(0)
d = 10 ** rng.uniform(1, 3, 500)
f = 10 ** rng.uniform(0, 1.5, 500)
ds = 0.2 * np.log10(d) - 0.1 * np.log10(f) - 7 + rng.normal(0, 0.1, 500)
print("log2dfit:", {k: round(v, 3) for k, v in A.log2dfit(d, f, ds).items()})

# --- calibrations ---------------------------------------------------------------------
r = pg.ntn_calibration.run_ntn_calibration(6, ue_per_beam=50)
print("38.821 case 6 CL / SIR median:", np.round([r.percentiles("coupling_loss")[1],
                                                 r.percentiles("sir")[1]], 1),
      "3GPP:", pg.ntn_calibration.reference(6, "coupling_loss")[1],
      pg.ntn_calibration.reference(6, "sir")[1])
c = pg.calibration_36873.run_calibration_36873("3D-UMa", phase=1, antenna="K10M10", n_ue=1000)
print("36.873 phase 1 3D-UMa deviation from 3GPP (median |dB|):",
      {k: round(v, 2) for k, v in c.compare().items()})
