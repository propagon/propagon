"""Parameter tables: define, edit, save and load your own propagation environments.

Every scenario can be described by a flat table of named parameters (LSP
distributions, correlations, cluster settings and a path-loss model). Propagon
ships the TR 38.901 tables in this form and reads the common
`key = value % comment` text format, so parameter files you already own load too.
"""
import numpy as np

import propagon as pg
from propagon.scenarios.generic import bundled_scenario, bundled_table, list_tables

print("bundled tables:", ", ".join(list_tables()))

# 1. Start from the 38.901 UMa NLOS table and make a "denser city" variant.
nlos = bundled_table("3GPP_38.901_UMa_NLOS").copy()
nlos.name = "DenseCity_NLOS"
nlos["DS_mu"] += 0.15             # 40 % larger median delay spread
nlos["SF_sigma"] = 8.0            # stronger shadowing
nlos["PL_Bn"] += 3.0              # 3 dB more NLOS path loss
los = bundled_table("3GPP_38.901_UMa_LOS")
city = pg.GenericScenario({"LOS": los, "NLOS": nlos}, los_probability="UMa", name="DenseCity")

# 2. Save it (JSON, or the text format) and load it back.
nlos.write_conf("/tmp/DenseCity_NLOS.conf", reference="example")
again = pg.read_conf("/tmp/DenseCity_NLOS.conf")
print("round trip DS_mu:", again["DS_mu"])

# 3. Compare the two environments on the same links.
rng = np.random.default_rng(0)
tx = pg.Transmitter([0, 0, 25])
for sc in (bundled_scenario("3GPP_38.901_UMa"), city):
    sim = pg.Simulation(sc, fc=3.5e9, seed=1)
    ds, pl = [], []
    for k in range(200):
        r, a = rng.uniform(50, 500), rng.uniform(0, 2 * np.pi)
        ch = sim.run(tx, pg.Receiver(position=[r * np.cos(a), r * np.sin(a), 1.5], name=f"u{k}"))
        ds.append(ch.lsp["DS"] * 1e9)
        pl.append(ch.loss_db[0])
    print(f"{sc.name:18s} median DS {np.median(ds):5.0f} ns, median loss {np.median(pl):5.1f} dB")

# 4. Utility tables and the 3GPP baseline mode.
fs = pg.Simulation("Freespace", fc=28e9, atmosphere=None)
ch = fs.run(tx, pg.Receiver(position=[100, 0, 1.5]))
print(f"free space at 28 GHz, 102.7 m: {-20 * np.log10(abs(ch.coeff[0, 0, 0, 0])):.2f} dB")

sim = pg.Simulation("UMi", fc=3.5e9, seed=3, use_3gpp_baseline=True, absolute_delays=False)
track = pg.Track.linear([80, 0, 1.5], heading=90, distance=2.0, spacing=0.1)
ch = sim.run(pg.Transmitter([0, 0, 10]), pg.Receiver(track=track.resample(sim.samples_per_meter)))
print("baseline mode:", ch.shape, "first delay", ch.delays[0, 0], "s")
