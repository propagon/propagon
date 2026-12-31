"""Plug in a channel model of your own (propagon.models)."""
import numpy as np

import propagon as pg
from propagon import models
from propagon.system import Network, link_budget, rt_link_budget, rt_users


# 1. A model from formulas or measurements. What it does not say comes from "UMi"
@models.channel_model("Harbour", like="UMi", source="made up for this example", frequency_ghz=(3.3, 3.8))
class Harbour:
    def line_of_sight(self, link):
        return np.exp(-link.distance_2d / 400)                  # open water: long views

    def path_loss(self, link):                                  # dB, and the shadowing in dB
        n = np.where(link.los, 20.5, 31.0)
        loss = 32.4 + n * np.log10(link.distance_3d) + 20 * np.log10(link.frequency_ghz)
        return loss, np.where(link.los, 3.0, 6.0)

    def parameters(self, link):                                 # echoes from cranes and ships
        return dict(DS=(-6.9, 0.3), n_clusters=8) if link.state == "LOS" else {}


# 2. Let Propagon check it before you use it
print(models.check("Harbour"))

# 3. Its name now works like the name of any scenario: one link ...
tx = pg.Transmitter(position=np.array([0.0, 0.0, 10.0]))
rx = pg.Receiver(position=np.array([60.0, 20.0, 1.5]))
for name in ("UMi", "Harbour"):
    ch = pg.Simulation(name, fc=3.5e9, seed=4).run(tx, rx)
    print(f"{name:8s} {ch.state:5s} loss {ch.loss_db[0]:6.1f} dB, delay spread {1e9 * ch.lsp['DS']:.0f} ns")

# 4. ... and a whole network, with the same users in the same places
for name in ("UMi", "Harbour"):
    net = Network.hexagonal(isd=300, n_rings=1, sectors=3, h_bs=10, scenario=name, fc=3.5e9, bandwidth=100e6)
    lb = link_budget(net, net.drop_ues(per_cell=10, seed=1), seed=1)
    print(f"{name:8s} median coupling loss {np.median(-lb.coupling_serving_db):.1f} dB, median SINR {np.median(lb.sinr_db()):.1f} dB")


# 5. The other kind: a program of your own that computes the paths of a link
@models.path_model("Two rays", source="direct path and sea")
def two_rays(tx, rx, fc, rng):
    down = np.array([1, 1, -1])
    ways = np.array([rx - tx, rx * down - tx])                  # direct, and to the mirror image below the water
    back = np.array([tx - rx, tx * down - rx])
    d = np.linalg.norm(ways, axis=1)
    gain = -20 * np.log10(4 * np.pi * d * fc / 299_792_458.0) - np.array([0.0, 1.0])
    return models.rays(gain, d / 299_792_458.0, ways, back, los=[True, False], phase_deg=[0, 180])


print(models.check("Two rays"))

# 6. It stands in for the ray tracer, here in a network of two sites
sites = [pg.Site([0.0, 0.0, 20.0]), pg.Site([400.0, 0.0, 20.0])]
net = Network.from_sites(sites, fc=3.5e9, bandwidth=20e6)
lb = rt_link_budget(net, rt_users(n=20, area=((20, 380), (-100, 100)), seed=1), tracer=models.tracer("Two rays"))
print(f"Two rays median SINR {np.median(lb.sinr_db()):.1f} dB")
