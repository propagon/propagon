"""How far apart may the masts of a settlement stand? Networks on Mars and the Moon.

"Mars-plains", "Mars-hills" and "Moon-pole" are channel models like "UMa", made from links that
were computed on real ground (propagon.scenarios.worlds). Here seven masts of 10 m with 10 W and
plain antennas serve people with a radio of 0.2 W. Counts the ground on which the radio of a
person still reaches a mast with 10 MHz of bandwidth, enough for video. Runs offline in seconds.
python examples/102_network_on_mars_and_the_moon.py
"""
import numpy as np

from propagon.scenarios import get_scenario
from propagon.system import Network, link_budget

NOISE = -174 + 10 * np.log10(10e6) + 3.0       # dBm in 10 MHz, receiver of 3 dB
NEEDED = 3.0                                   # dB above the noise
GAIN = 3.0 + 0.0                               # dBi, mast and person
ALLOWED = 23.0 + GAIN - NOISE - NEEDED         # the largest loss (dB) between the two

print(f"Loss that the radio of a person can bear: {ALLOWED:.0f} dB\n")
print("Share of the ground with service         distance between the masts")
print(f"{'':36s}" + "".join(f"{d / 1000:7.0f} km" for d in (1000, 2000, 3000, 4000)))
for name in ("Mars-plains", "Mars-hills", "Moon-pole"):
    for fc in (400e6, 2.4e9):
        row = []
        for apart in (1000, 2000, 3000, 4000):
            net = Network.hexagonal(isd=apart, n_rings=1, sectors=1, scenario=name, h_bs=10.0, fc=fc)
            people = net.drop_ues(n=4000, seed=1)
            loss = link_budget(net, people, seed=2).pathloss_db.min(1)
            row.append(100 * np.mean(loss < ALLOWED))
        print(f"{name:14s} {fc / 1e9:4.1f} GHz, masts of 10 m  " + "".join(f"{v:7.0f} % " for v in row))

s = get_scenario("Mars-hills")
print("\nA mast of 10 m among the hills of Mars is in view of", ", ".join(f"{100 * s.los_probability(d, 1.5, 10.0):.0f} % at {d / 1000:g} km" for d in (300, 1000, 3000)))
