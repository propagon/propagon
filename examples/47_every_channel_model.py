"""One link, many models: planning formulas, ITU-R terrain models, COST 2100 and measured statistics (2.21).

Runs on the CPU with NumPy in about half a minute and downloads nothing.
"""
import warnings

import numpy as np

import propagon as pg
from propagon import empirical, itu, tcsl, trains

# 1. Planning formulas: the median loss of a 900 MHz and a 1.8 GHz cell
d = np.array([1000.0, 3000.0, 5000.0])
rows = {
    "Okumura-Hata, 900 MHz": empirical.okumura_hata(d, 0.9e9, h_bs=30, h_ut=1.5),
    "COST 231-Hata, 1.8 GHz": empirical.cost231_hata(d, 1.8e9, h_bs=30, h_ut=1.5),
    "Walfisch-Ikegami, 1.8 GHz": empirical.walfisch_ikegami(d, 1.8e9, h_bs=30, h_ut=1.5, h_roof=15),
}
print("median loss at 1, 3 and 5 km")
for name, loss in rows.items():
    print(f"  {name:27s}" + "".join(f"{x:8.1f}" for x in loss) + " dB")

# 2. A hill in the way: three terrain models on the same 20 km profile
x = np.linspace(0, 20, 401)                                         # km
ground = 100 + 90 * np.exp(-((x - 8) / 1.5) ** 2) + 15 * np.sin(x)  # m
profile = pg.PathProfile(x, ground)
flat = pg.PathProfile.flat(20.0, 401, height=100.0)
for name, prof in (("over the hill", profile), ("flat ground", flat)):
    p1812 = itu.p1812(prof, 900e6, h_tx=30, h_rx=1.5).loss
    p452 = itu.p452(prof, 900e6, h_tx=30, h_rx=1.5).loss
    itm = pg.longley_rice(prof, 900e6, h_tx=30, h_rx=1.5).loss
    print(f"{name}: P.1812 {p1812:.1f} dB, P.452 {p452:.1f} dB, Longley-Rice {itm:.1f} dB")

# 3. The two ends of a link: clutter around the user and the wall of the building
clutter = itu.clutter_loss_terrestrial(3.5e9, 1000.0, percent=[10, 50, 90])
wall = [itu.building_entry_loss(3.5e9, 50, b) for b in ("traditional", "thermally-efficient")]
print("clutter loss at 3.5 GHz for 10, 50 and 90 % of places:", np.round(clutter, 1), "dB")
print(f"median entry loss: {wall[0]:.1f} dB into a traditional and {wall[1]:.1f} dB into an insulated building")

# 4. An aircraft at 10 km height, up to and beyond the radio horizon
km = np.array([100.0, 300.0, 500.0])
air = itu.p528(km, h1=15.0, h2=10000.0, fc=1.2e9)
print("aircraft at 100, 300 and 500 km:", np.round(air.loss, 1), "dB,", ", ".join(map(str, air.region)))

# 5. The IMT-2020 evaluation: models A and B of ITU-R M.2412 for the same city users
g = np.random.default_rng(1)
tx = pg.Transmitter(position=(0, 0, 25.0))
users = [pg.Receiver(position=(*(r * np.array([np.cos(a), np.sin(a)])), 1.5))
         for r, a in zip(g.uniform(60, 400, 60), g.uniform(0, 2 * np.pi, 60))]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for name in ("M.2412-UMa_A", "M.2412-UMa_B"):
        sim = pg.Simulation(name, fc=4e9, seed=3)
        loss = [float(sim.run(tx, u).loss_db[0]) for u in users]
        print(f"{name}: median path loss {np.median(loss):.1f} dB")

# 6. COST 2100: clusters belong to places, so a walking user sees them come and go
model = pg.COST2100Model("indoor-los", fc=2.6e9, bs=[0.0, 0.0, 2.0], area=((2, 8), (-8, 8)), seed=2)
walk = pg.Receiver(track=pg.Track.linear(start=[5.0, -5.0, 1.5], heading=90.0, distance=10.0, spacing=0.05, speed=1.0))
seen = model.visible(walk.track.positions)
ch = model.channel(walk)
print(f"COST 2100: {seen[0].sum()} clusters visible at the start; {int((seen[0] & seen[20]).sum())} of them still after "
      f"1 m and {int((seen[0] & seen[60]).sum())} after 3 m; {ch.n_paths} paths along the walk")

# 7. Measured statistics at 28 GHz for a user who walks 60 m down a street
street = pg.TCSLModel("UMa", seed=1)
stroll = pg.Receiver(track=pg.Track.linear(start=[120.0, 0.0, 1.5], heading=90.0, distance=60.0, spacing=0.1, speed=1.5))
ch = street.channel(tx, stroll, 28e9)
print("28 GHz walk:", " -> ".join(s["state"] for s in ch.segments), f"in {len(ch.segments)} segments, "
      f"loss {ch.loss_db.min():.0f} to {ch.loss_db.max():.0f} dB")
print(f"into a building with coated glass: {tcsl.o2i_loss_db(28e9, 'high'):.1f} dB more")

# 8. One strongest route: around a corner instead of through the walls
walls = np.array([[[0, 3], [20, 3]], [[0, 0], [17, 0]], [[20, 3], [20, -15]], [[17, 0], [17, -15]]], float)
plan = pg.DominantPathModel(walls, wall_loss=15.0, corner_loss=17.5)
route = plan.predict([1.0, 1.5], [[18.5, -12.0]], 3.5e9)
print(f"dominant path: {route.length[0]:.1f} m around {route.n_corners[0]} corner(s), "
      f"{route.wall_loss[0]:.0f} dB of walls, loss {route.loss[0]:.1f} dB")

# 9. Rail: a tunnel guides the wave, and a train at 500 km/h stresses the receiver
tube = pg.Tunnel(width=8.0, height=6.0)
free = 20 * np.log10(4 * np.pi * 1000 * 2.6e9 / pg.SPEED_OF_LIGHT)
inside = float(tube.loss([0.0, 0.0, 4.0], [[1000.0, 1.0, 3.0]], 2.6e9, coherent=False)[0])
t = np.linspace(0, 10, 2001)
taps = trains.hst_single_tap(t)
print(f"1 km of tunnel: {inside:.1f} dB, free space {free:.1f} dB")
print(f"train passing a mast: Doppler from {np.nanmax(taps.doppler):.0f} to {np.nanmin(taps.doppler):.0f} Hz")
