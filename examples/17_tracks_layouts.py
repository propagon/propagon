"""Tracks, layouts and channel tools (v1.7)."""
import tempfile
from pathlib import Path

import numpy as np

import propagon as pg

# a drive through a street grid with scenario changes along the way
tr = pg.Track.street(start=(-200, -150, 1.5), length=400, speed=10, rng=3)
tr.set_scenario(["UMa", ("UMa", "LOS"), "UMi"], rng=1)
ch = pg.Simulation("UMa", fc=3.5e9, seed=1).run(pg.Transmitter([0, 0, 25]), pg.Receiver(track=tr))
print("segments:", [(d["scenario"], d["state"]) for d in ch.segments])
print("received power every 50 m (dB):", np.round(ch.received_power_db()[::500], 1))

# variable speed: stop for 5 s in the middle, then interpolate the channel to 1 ms
short = pg.Track.linear([100, 0, 1.5], heading=90, distance=4, spacing=0.01)
short.set_movement_profile([0, 1, 6, 7], [0, 2, 2, 4])
c = pg.Simulation("UMa", fc=3.5e9, seed=2).run(pg.Transmitter([0, 0, 25]), pg.Receiver(track=short))
t = np.arange(0, 7, 1e-3)
ci = c.interpolate(times=t, method="cubic")
d = np.linalg.norm(np.diff(ci.rx_positions[1500:5500], axis=0), axis=1).sum()
print(f"interpolated {c.n_snapshots} -> {ci.n_snapshots} snapshots (1 ms); "
      f"movement during the stop: {d * 100:.1f} cm (one input sample)")

# post-processing
q = c.quantize_delays(sample_rate=122.88e6, max_taps=24)
print("quantized to", q.n_paths, "taps at", np.round(q.delays[0, :4] * 1e9, 1), "ns ...")
up = c.swap_tx_rx()
print("uplink antennas:", up.coeff.shape[1:3])

# a 7-site hexagonal network with 3 sectors, users with short tracks, pairing by power
lay = pg.Layout.generate("hexagonal", n_sites=7, isd=300, array=pg.AntennaArray(1, 1, "V", "3gpp"),
                         downtilt=8)
lay.randomize_rx(10, track_length=5, rng=4).set_pairing("power", threshold_db=6, max_links=2)
chans = lay.get_channels(seed=1)
print(f"{lay.n_tx} sectors, {lay.n_rx} users, {len(chans)} links")
x = y = np.linspace(-400, 400, 9)
best = lay.power_map(x, y, kind="sf", tx_power_dbm=46).max(axis=0)
print("best-server power (dBm), centre row:", np.round(best[4], 0))
f = Path(tempfile.gettempdir()) / "layout.kml"
lay.to_kml(f)
print("KML written:", f, "| read back:", pg.Layout.from_kml(f).n_rx, "users")
