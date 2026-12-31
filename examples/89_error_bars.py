"""Error bars: how sure is a simulated number? (about 20 s)

Three answers: an error rate from a few blocks, network results from a few user drops, and a coverage map with the
shadow fading of its 3GPP scenario. The first two say how well the simulation is known. The third says how far real
levels can be from the map in a place like the scenario's."""
import numpy as np

import propagon as pg
from propagon.link import Carrier, run_coded
from propagon.system import Network, kpis, run_drops

# 1. Block error rate: seeing no error does not mean that there is none
r = run_coded(Carrier(n_rb=6, scs_khz=15), mcs_index=4, snr_db=(-3, -2, -1, 0, 1), n_blocks=100, rng=1)
print("SNR (dB)   block error rate, 95 % interval")
for s, b, lo, hi in zip(r.snr_db, r.bler, *r.bler_interval()):
    print(f"{s:6.1f}     {b:.3f}  ({lo:.3f} to {hi:.3f})")

# 2. Network results: the drops are the independent repeats
net = Network.hexagonal(n_rings=0)
runs = run_drops(net, n_drops=10, per_cell=8, n_slots=60)
for n in (3, 10):
    print(f"\nAverage spectral efficiency over {n} drops: {kpis(runs[:n]).intervals()['se_avg']}")

# 3. A coverage map of the 3GPP path loss, with the spread that its scenario states
x = np.linspace(-500, 500, 51)
cov = pg.coverage_map([pg.Site([-250, 0, 25]), pg.Site([250, 0, 25])], x, x, fc=3.5e9, method="3gpp", scenario="UMa",
                      scene=pg.Scene())
bars = cov.error_bars()
i = np.unravel_index(np.argmin(cov.best_rx_dbm), cov.best_rx_dbm.shape)
print(f"\nError from: {bars.error.source}, {bars.error.sd_db} dB with and without line of sight")
print(f"Weakest point: {cov.best_rx_dbm[i]:.1f} dBm on the map, really {bars.low_dbm[i]:.1f} to {bars.high_dbm[i]:.1f} dBm")
print(f"Share above -50 dBm: {cov.coverage(rx_dbm=-50):.3f} on the map, expected {bars.coverage(rx_dbm=-50)}")
