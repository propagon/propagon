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

## What is in the package (v0.9)

| Module | What it does |
|---|---|
| `scenarios` | TR 38.901 V19 (Release 19) UMa, UMi-Street Canyon, RMa, InH-Office (mixed/open), InF indoor factory (SL, DL, SH, DH, HH) and SMa suburban macro: LOS probability, path loss, O2I (low, high, low-A) and car loss, LSP and SSP tables. `release=18` gives the earlier UMa/UMi tables |
| Rel-19 options | 7-24 GHz (FR3) tables, number-of-clusters variability, polarization power variability, 3GPP near-field scatterer distances, stochastic SNS at the BS and hand-grip SNS at the UT, handheld UT element pattern |
| `ntn` | Non-terrestrial networks (TR 38.811): satellite and HAPS scenarios for dense urban, urban, suburban and rural users in the S and Ka bands, slant-path absorption, scintillation, building entry loss, Bessel satellite antenna, orbits with geometric Doppler, Faraday rotation, NTN-TDL/CDL |
| `isac` | Integrated sensing and communication (TR 38.901 Rel-19 Clause 7.9): monostatic and bistatic TRP/UE sensing of people, cars, AGVs; RCS models 1 and 2, multi-point targets, background reference points, wall reflections, range-Doppler maps, calibration against the 3GPP ISAC campaign |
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
| `calibration` | Reproduces the TR 38.901 Sec. 7.8 calibrations (original campaign and the Rel-19 7-24 GHz campaign of R1-2506406) and bundles the 3GPP reference curves |

## Validation

`pytest` runs 155 tests, including comparisons with both 3GPP calibration campaigns, a
check of the Rel-19 tables against text extracted from the official TR 38.901 V19.5.0 file
and checks of the NTN model against the TR 38.811 tables and formulas.
ISAC: the large-scale coupling loss of TRP monostatic and TRP-TRP sensing is within 1 dB of
the 3GPP campaign (R1-2509126) for UMa and UMi, and the monostatic background within 2 dB.
Rel-19 (7 GHz): median coupling loss within 0.7 dB for UMa/UMi and 2.5 dB for SMa, ASA and
ZSA within 5 %.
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
