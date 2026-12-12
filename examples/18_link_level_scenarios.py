"""Link-level models (CDL/TDL) and the v1.8 scenario library."""
import numpy as np

import propagon as pg
from propagon import arrayant as aa
from propagon import cdl as C

# --- CDL-C, 300 ns, angles scaled to the system-level spreads of a UMa link ----
cdl = pg.CDL.from_3gpp("C", delay_spread=300e-9, asd=10, asa=45, zsa=10, zsd=3)
print("CDL-C spreads:", {k: round(cdl.angle_spread(k), 1) for k in ("aod", "aoa", "zod", "zoa")})
bs = pg.AntennaArray(rows=4, cols=4, polarization="X", element="3gpp")
ue = pg.AntennaArray(rows=1, cols=2, polarization="VH")
t = np.arange(0, 0.02, 0.5e-3)
ch = cdl.channel(3.5e9, bs, ue, speed=30 / 3.6, times=t, rng=1)
H = ch.frequency_response(20e6, 64)
print("H:", H.shape, f"mean gain {10 * np.log10(np.mean(np.abs(H) ** 2)):.1f} dB")

# --- spatial filter: a 30 deg beam at the BS turns CDL-A into a narrow TDL ------
a = pg.CDL.from_3gpp("A", delay_spread=100e-9)
beam = a.spatial_filter(tx_filter=("rect", 30))
print(f"CDL-A DS {a.rms_delay_spread() * 1e9:.0f} ns -> beamformed TDL "
      f"{beam.rms_delay_spread() * 1e9:.1f} ns with {len(beam.delays)} taps")

# --- LOS model with K = 3 dB and the LTE EVA profile with medium correlation ----
d = pg.CDL.from_3gpp("D", k_factor_db=3.0)
print(f"CDL-D K {d.k_factor_db():.1f} dB, DS {d.rms_delay_spread() * 1e9:.0f} ns")
Re, Ru = C.lte_correlation("medium", n_enb=2, n_ue=2)
eva = pg.TDL.from_3gpp("EVA").channel(max_doppler=70, n_rx=2, n_tx=2, rx_corr=Ru, tx_corr=Re,
                                      times=np.arange(0, 1, 1e-3), rng=2)
print("EVA channel:", eva.coeff.shape, f"DS {pg.TDL.from_3gpp('EVA').rms_delay_spread() * 1e9:.0f} ns")

# --- V2X highway with two moving cars and vehicle antennas -----------------------
car = aa.generate("vehicular", option=2, location="front-rooftop", fc=5.9e9)
tx = pg.Transmitter(track=pg.Track.linear([0, 0, 1.6], 0, 20, 0.5 * 299792458 / 5.9e9 * 4),
                    array=car)
rx = pg.Receiver(track=pg.Track.linear([80, 3.5, 1.6], 180, 20, 0.5 * 299792458 / 5.9e9 * 4),
                 array=car)
v = pg.Simulation("V2X-Highway", fc=5.9e9, seed=3).run(tx, rx)
print("V2X highway:", v.path_info.get("substate", v.state), v.coeff.shape)

# --- TR 36.873 3D-UMa and the measured industrial halls -------------------------
for name, fc, h in (("3D-UMa", 2e9, 25.0), ("Jaeckel2019_Industrial", 5.4e9, 4.0)):
    rx = pg.Receiver(track=pg.Track.linear([60, 20, 1.5 if h > 5 else 2.0], 0, 1, 0.1))
    c = pg.Simulation(name, fc=fc, seed=4).run(pg.Transmitter([0, 0, h]), rx)
    print(f"{name}: {c.state}, path loss {c.loss_db[0]:.1f} dB, DS {c.rms_delay_spread() * 1e9:.0f} ns")
