"""More scenarios (2.16): WINNER II, ITU-R M.2135, mmMAGIC, measured cities, device-to-device and satellites.

Runs on the CPU with NumPy in about half a minute.
"""
import numpy as np

import propagon as pg
from propagon import ntn
from propagon.scenarios.winner2 import WinnerB1

# 1. The new scenarios: path loss and delay spread at 200 m
names = ["WINNER-C2", "M.2135-UMa", "Berlin-UMa", "Dresden-UMa", "WINNER-B1", "M.2135-UMi", "mmMAGIC-UMi"]
print("scenario        P(LOS)   LOS dB  NLOS dB   median DS (LOS, NLOS)")
for name in names:
    sc = pg.get_scenario(name)
    h, fc = sc.h_bs_default, 2.6
    d3 = np.hypot(200.0, h - 1.5)
    los, nlos = (float(sc.pathloss(200.0, d3, h, 1.5, fc, los=s)[0]) for s in (True, False))
    ds = [10 ** sc.params(s, fc, 200.0, 1.5, h).mu["DS"] * 1e9 for s in ("LOS", "NLOS")]
    print(f"{name:14s} {float(sc.los_probability(200.0, 1.5)):7.2f} {los:8.1f} {nlos:8.1f}"
          f"   {ds[0]:5.0f} ns {ds[1]:5.0f} ns")

# 2. Round the corner: WINNER II B1 uses the two street legs of a Manhattan grid
b1 = WinnerB1(street_bearing_deg=0.0)
for y in (0.0, 10.0, 25.0, 50.0, 100.0):
    pl, _ = b1.pathloss_xy(100.0, y, np.hypot(100.0, y), 10.0, 1.5, 5.0, los=False)
    print(f"100 m along the street, {y:5.0f} m into the side street: {float(pl):6.1f} dB")

# 3. A millimetre-wave link into a building with the mmMAGIC penetration loss
tx = pg.Transmitter([0.0, 0.0, 10.0])
for efficient in (False, True):
    loss = [pg.Simulation("mmMAGIC-UMi", fc=28e9, seed=s).large_scale(
        tx, pg.Receiver(position=[60.0, 10.0, 1.5], indoor=True, high_loss=efficient))["loss_db"][0]
        for s in range(200)]
    print(f"28 GHz into a {'thermally efficient' if efficient else 'traditional'} building: "
          f"median loss {np.median(loss):.0f} dB")

# 4. Two people walking: a device-to-device link of TR 36.843
walk = pg.Track.linear(start=[0.0, 0.0, 1.5], heading=np.pi / 2, distance=10.0, speed=1.4, spacing=0.05)
other = pg.Track.linear(start=[50.0, 5.0, 1.5], heading=0.0, distance=10.0, speed=1.4, spacing=0.05)
ch = pg.Simulation("D2D-Urban", fc=2e9, seed=3).run(pg.Transmitter(track=walk), pg.Receiver(other))
print("D2D link:", ch.state, ch.shape, f"power {np.median(ch.received_power_db()):.0f} dB")

# 5. A satellite at 40 degrees elevation, with the QuaDRiGa satellite parameters
sat = pg.Transmitter(position=ntn.satellite_position(40.0, altitude_m=600e3))
for env in ("DenseUrban", "Urban", "Suburban", "Rural"):
    sc = pg.get_scenario("Jaeckel2020_NTN_" + env)
    ch = pg.Simulation(sc, fc=2e9, seed=5).run(sat, pg.Receiver(position=[0.0, 0.0, 1.5]))
    print(f"{env:11s} {ch.state:4s} loss {-ch.received_power_db()[0]:.0f} dB")

# 6. Driving under that satellite: the two-state fading of ITU-R P.681
for env in ("urban", "suburban", "rural-wooded"):
    lms = pg.LandMobileSatellite(env, elevation_deg=40.0, fc=2.2e9)
    drive = lms.simulate(5000.0, seed=1)
    good, _ = lms.state_probability()
    print(f"{env:13s} clear {good:.0%} of the way, level below -10 dB for "
          f"{np.mean(drive.level_db < -10):.0%} (predicted {float(lms.cdf(np.array([-10.0]))[0]):.0%})")
