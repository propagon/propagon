# Propagon

**Open-source Python channel model simulator for 6G.** Powered by JuliaSpace LLC.

Propagon generates realistic, spatially consistent MIMO radio channels for link- and
system-level simulation. Milestone 1 implements the 3GPP TR 38.901 geometry-based
stochastic channel model (GSCM) with QuaDRiGa-style drifting, in pure Python and NumPy.
Later milestones add sub-THz, RIS, near-field / XL-MIMO, NTN (TR 38.811) and ISAC.

Website, docs and in-browser demos: https://propagon.github.io

## Install

```bash
pip install -e .          # from a clone; PyPI release follows the alpha
```

Only NumPy is required.

## Quick start

```python
import propagon as pg

sim = pg.Simulation("UMa", fc=3.5e9, seed=7)
bs = pg.Transmitter([0, 0, 25], pg.AntennaArray(4, 4, "X", "3gpp"), orientation=(0, 10, 0))
ue = pg.Receiver(pg.Track.linear([120, 40, 1.5], heading=90, distance=10, speed=3, spacing=0.02),
                 pg.AntennaArray(1, 2, "X", "omni"))

ch = sim.run(bs, ue)                    # coefficients (time, rx, tx, path) + delays
H = ch.frequency_response(100e6, 273)   # OFDM channel (time, subcarrier, rx, tx)
```

## What is in the package (v0.6)

| Module | What it does |
|---|---|
| `scenarios` | TR 38.901 UMa, UMi-Street Canyon, RMa, InH-Office (mixed/open) and InF indoor factory (SL, DL, SH, DH, HH): LOS probability, path loss, O2I loss, LSP and SSP tables |
| `random_fields` | Sum-of-sinusoids Gaussian fields with exact exponential autocorrelation for spatially consistent LSPs, shadowing and LOS state |
| `clusters` | Cluster delays, powers, angles, ray offsets, sub-clusters, XPR and phases (Sec. 7.5 steps 5-10) |
| `antenna` | 38.901 element, dipole and omni patterns; planar arrays with V, H, VH and +/-45 deg polarisation; electrical tilt; full GCS/LCS polarisation rotation |
| `simulation` | Channel coefficients with geometric drifting: every ray is anchored to a last-bounce scatterer, so delays, angles, phases and Doppler evolve smoothly along tracks; optional spherical waves |
| `simulation.run` segments | Long tracks are split into overlapping segments (default 20 m). Each segment has its own LOS state, LSPs and clusters, and neighbours are cross-faded, so a drive can pass smoothly from NLOS to LOS and back |
| `run_multifrequency` | One link at several carriers with the same LOS state, random fields and random draws (TR 38.901 Sec. 7.6.5) |
| Dual mobility | A `Transmitter` can move along its own `Track` (vehicle-to-vehicle, drones). Rays use a first-bounce scatterer at the TX side and a last-bounce scatterer at the RX side, so Doppler from both ends follows from geometry |
| `absorption` | ITU-R P.676 line-by-line oxygen and water-vapour absorption (1-1000 GHz), applied per path; carriers up to 1 THz |
| `ris` | Reconfigurable intelligent surfaces: element-wise cascaded channel in the near and far field, focusing, steering and quantised phase profiles; `Simulation.run_ris` |
| `xlmimo` | Near field and XL-MIMO: exact spherical wavefronts at both array ends, cluster visibility regions across large arrays, Rayleigh distance |
| `calibration` | Reproduces the TR 38.901 Sec. 7.8.1 calibration and bundles the 3GPP reference curves |

## Validation

`pytest` runs 72 tests, including a comparison with the 3GPP calibration campaign.
Median coupling loss is within 2 dB and geometry within 0.6 dB of the 3GPP average for
UMa, UMi and InH at 6, 30 and 70 GHz. Angle spreads are within about 10 % for UMa and UMi and
the InH delay spread within 1 ns. Known differences: InH azimuth spreads stay below the 3GPP
averages (serving links have high shadowing and therefore high K-factor), and outdoor delay
spreads are 14 to 25 % low. See the docs for details.

```bash
pytest -q
python examples/02_calibration.py
python examples/03_long_drive.py
python tools/calibration_report.py report.json
```

## Relation to QuaDRiGa

Propagon follows the same modelling ideas as QuaDRiGa (Fraunhofer HHI): 3GPP-compatible
GSCM, spatially consistent large-scale parameters and drifting of scatterers along user
tracks. It is an independent implementation written from the 3GPP specifications and the
published literature; it contains no QuaDRiGa code.

## License

Apache-2.0. © 2026 JuliaSpace LLC.
