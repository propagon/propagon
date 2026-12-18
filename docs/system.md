# Propagon System

Propagon System is the system-level simulator built on Propagon channels. It is a separate
product line with its own versions (System 1.0 multi-cell networks, 2.0 mobility and advanced
RAN, 3.0 6G network digital twin). It ships in the `propagon` package as `propagon.system`;
`propagon.system.__version__` is the System version. Release notes: [system-changelog.md](system-changelog.md).

## Module 1: layouts (System 0.1)

```python
from propagon.system import Network, DropRule, link_budget, sinr_map, calibrate_layout

net = Network.preset("M.2412-DenseUrban-C")      # 57 macro TRxPs + 171 micro sites
ues = net.drop_ues(seed=1)                       # 10 UEs per TRxP, 80 % indoor, 20 % in cars
lb = link_budget(net, ues, seed=1, bias_db={"micro": 6})
lb.serving, lb.coupling_serving_db, lb.sinr_db(), lb.geometry_db, lb.summary()
m = sinr_map(net, x, y)                          # spatially consistent best-server / SINR maps
```

**Layouts.** `Network.hexagonal(isd, n_rings, sectors, ...)` (19 sites x 3 sectors with the
geographical wrap-around of TR 38.901 Table 7.8-1 by default), `Network.indoor(...)` (one floor,
grid of ceiling sites), `Network.from_sites(sites)` (any `propagon.coverage.Site` list, for example
sites planned on a real 3D map) and `Network.add_small_cells(per_cell, ...)` (micro sites dropped
in every macro sector).

**Presets.**

| Preset | Source | Layout |
|---|---|---|
| `38.901-UMa`, `38.901-UMi`, `38.901-InH` | TR 38.901 V19.5.0 Table 7.8-1 | 19 x 3 at ISD 500 / 200 m, InH 12 sites x 3 sectors on 120 m x 50 m; (10, 1, 1) column, 102 / 110 degree tilt; 49 / 44 / 24 dBm (35 dBm above 10 GHz); 20 / 100 MHz; UT NF 9 dB; 80 % indoor, 50 % high-loss |
| `M.2412-InH-A/B/C` | Report ITU-R M.2412-0 Table 5a, Sec. 8.3.1 | 12 ceiling TRxPs 20 m apart; 4 / 30 / 70 GHz; 24 / 23 / 21 dBm; 5 dBi elements; UE NF 7 / 10 / 10 dB |
| `M.2412-DenseUrban-A/B/C` | Table 5b, Sec. 8.3.2 | macro ISD 200 m, 25 m; 4 / 30 GHz; C adds 3 micro sites per macro TRxP (10 m, 33 dBm) with UEs clustered around them |
| `M.2412-Rural-A/B/C` | Table 5c, Sec. 8.3.3 | ISD 1732 m (C: 6000 m), 35 m, 0.7 / 4 GHz, 49 dBm, RMa |
| `M.2412-UMa-mMTC-A/B`, `M.2412-UMa-URLLC-A/B` | Table 5d/e, Sec. 8.3.4 | ISD 500 / 1732 m, 25 m |

Choices the sources leave open are Propagon's and are listed in `net.info["source"]`: the
micro-site placement (uniform in the macro sector's third of the hexagon, 40 m from the macro
site and 20 m apart), one TRxP per micro site with a 5 dBi omni antenna (as in TR 36.872) on the
macro carrier, the 40 m UE cluster radius, and electrical tilts
for the large rural and URLLC cells.

**Users.** `DropRule` sets the indoor share, the in-car share of outdoor users, the high-loss
share, the building height N_fl ~ U(4, 8) and floor n_fl ~ U(1, N_fl) with height 3 (n_fl - 1)
+ 1.5 m, the indoor distance min(U(0, 25), U(0, 25)) m, the minimum distance to any site and
clustered (hotspot) drops around small cells.

**Link budget.** For every UE and cell: TR 38.901 path loss and LOS probability (with the
indoor distance removed), shadow fading drawn together with the other six large-scale
parameters with the Table 7.5-6 cross-correlations (one draw per UE and site, shared by the
site's sectors), O2I loss (one per UE, low / high / low-A), car penetration loss N(9, 5^2) dB
and the BS array gain in the LOS direction. Association by RSRP (per 15 kHz) with a per-layer
bias, or by coupling loss as in the calibration. SINR counts every co-channel cell as an
interferer, scaled by its load; `geometry_db` is the SIR. `spatial_consistency=True` (used by
`sinr_map`) draws the LOS state and shadowing from 2-D random fields per site with the scenario
decorrelation distances; `los_mode="expected"` with `shadowing=False` gives smooth average maps
(LOS-probability weighted path gain).

**Check.** `calibrate_layout("UMa" | "UMi" | "InH", fc)` compares coupling loss and geometry
with the company averages of the TR 38.901 campaign (R1-165974/R1-165975/R1-1700990). With
20 drops (about 34 000 users): InH within 0.2 dB everywhere; UMa and UMi geometry within 0.6 dB
of the 3GPP curve at every percentile; coupling loss 0.8 to 1.4 dB lower than the average
(the same direction as the outdoor delay-spread gap noted for the channel model).

Example: `examples/system/01_layouts.py`. Tests: `tests/test_system_layout.py`.
