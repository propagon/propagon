"""Propagon System, module 1: network layouts and the large-scale link budget.

* Reproduces the TR 38.901 Table 7.8-1 coupling-loss and geometry calibration
  with the system-level layout engine and prints the gap to the 3GPP average.
* Builds the IMT-2020 Dense Urban-eMBB two-layer network (Report ITU-R
  M.2412: 19 macro sites x 3 TRxPs at 200 m ISD plus 3 micro sites per macro
  TRxP), drops 10 UEs per TRxP and shows how a range-extension bias moves
  users to the micro layer.
* Computes a spatially consistent best-server / SINR map.
"""
import numpy as np

from propagon.system import Network, calibrate_layout, link_budget, sinr_map

for scen in ("UMa", "UMi", "InH"):
    r = calibrate_layout(scen, 6e9, drops=6, seed=1)
    print(f"38.901 {scen} 6 GHz: coupling loss median {-r['coupling_loss']['propagon'][9]:.1f} dB "
          f"(3GPP {-r['coupling_loss']['ref'][9]:.1f}), geometry median {r['geometry']['propagon'][9]:.1f} dB "
          f"(3GPP {r['geometry']['ref'][9]:.1f})")

net = Network.preset("M.2412-DenseUrban-C", seed=1)
print(net.summary())
ues = net.drop_ues(seed=1)
for bias in (0.0, 6.0):
    lb = link_budget(net, ues, seed=1, bias_db={"micro": bias})
    s = lb.summary()
    print(f"micro bias {bias:.0f} dB: {s['layers']['micro']['share'] * 100:.0f} % of UEs on micro cells, "
          f"SINR 5/50/95 % = {s['sinr_db']['p5']}/{s['sinr_db']['p50']}/{s['sinr_db']['p95']} dB")

m = sinr_map(Network.preset("38.901-UMa", fc=3.5e9), np.linspace(-500, 500, 51), np.linspace(-500, 500, 51))
print("map: median SINR %.1f dB, cells serving the map: %d" % (np.median(m["sinr_db"]), len(np.unique(m["best_server"]))))
