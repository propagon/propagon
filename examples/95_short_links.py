"""Short links with the ITU models: inside a building (P.1238-13) and in the streets of a town (P.1411-13).

Runs in a few seconds. python examples/95_short_links.py
"""
import numpy as np

from propagon import itu
from propagon.scenarios import get_scenario

# 1. An office floor at 28 GHz, with and without line of sight, next to the office model of 3GPP
d = np.array([5.0, 10.0, 20.0])
office = get_scenario("InH-Office-Open")
for los in (True, False):
    gpp = office.pathloss(d, d, 3.0, 1.0, 28.0, los)[0]
    print("office", "in sight " if los else "hidden   ", itu.p1238(d, 28e9, los=los).round(1), "dB, 3GPP", np.round(gpp, 1), "dB")

# 2. Two floors further down at 1.9 GHz
print(f"two floors cost {itu.p1238_floor_loss(1.9e9, 2):.0f} dB in an office and "
      f"{itu.p1238_floor_loss(1.9e9, 2, 'residential'):.0f} dB in a house")

# 3. A thousand places in a street, 100 m away and hidden behind buildings
places = itu.p1411(np.full(1000, 100.0), 28e9, los=False, rng=1)
print(f"town, hidden, 100 m: {np.percentile(places, 10):.0f} to {np.percentile(places, 90):.0f} dB at 80 % of the places")

# 4. Walk round a corner 60 m from a small base station on a lamp post, 3.5 GHz, street 20 m wide
for x in (5, 15, 25, 41, 80, 150):
    print(f"{x:4d} m into the side street: {itu.p1411_corner(60.0, x, 3.5e9, w1=20.0):6.1f} dB")

# 5. A mast over the roofs (15 m) of a town, and two devices among houses
for h in (12, 18, 30):
    print(f"mast of {h} m: {itu.p1411_over_roofs(400.0, 3.5e9, h, h_roof=15.0):.0f} dB at 400 m")
loss, parts = itu.p1411_residential(150.0, 5e9, corners=[(90, 100, 110)], parts=True)
print("among houses:", round(loss), "dB;", ", ".join(f"{k} {parts[k]:.0f}" for k in ("road", "houses", "roofs")))
