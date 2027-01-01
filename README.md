# Propagon

**Open-source Python channel model simulator for 6G.** Powered by JuliaSpace LLC.

Propagon generates realistic, spatially consistent MIMO radio channels for link- and
system-level simulation. It implements the 3GPP TR 38.901 geometry-based stochastic
channel model (GSCM, Release 19) with QuaDRiGa-style drifting in Python and NumPy, plus
sub-THz, RIS, near-field / XL-MIMO, NTN (TR 38.811) and ISAC, with optional GPU acceleration.

Website, docs and in-browser demos: https://propagon.github.io

## Install

```bash
pip install propagon                # NumPy only
pip install "propagon[torch]"       # + GPU backend via PyTorch (CUDA, Apple MPS or CPU)
pip install "propagon[cupy]"        # + GPU backend via CuPy (CUDA 12)
pip install "propagon[fast]"        # + compiled ray queries, radio maps and full-wave solvers (numba, SciPy)
pip install -e ".[dev]"             # from a clone, with test and build tools
```

Python 3.10 or newer. Only NumPy is required.

Take the newest version. [Which version?](https://propagon.github.io/docs/known-issues/) lists what every version
corrected and the known errors that are still in it.

Or run it with [Docker](https://www.docker.com), with NumPy, numba, SciPy, Matplotlib and the city tools installed, on
Intel, AMD and ARM machines:

```bash
docker run -it --rm ghcr.io/propagon/propagon                                       # Python, ready for "import propagon"
docker run --rm -v "$PWD:/work" ghcr.io/propagon/propagon propagon run setup.toml   # a setup file in this folder
docker run --rm -v "$PWD:/work" ghcr.io/propagon/propagon:9.4.1 python study.py     # your script, with a fixed version
```

On Linux, add `--user "$(id -u):$(id -g)"` to own the files it writes. The image has no GPU packages. The live twin
and the scene editor open a page on your own computer: install Propagon with pip for those.

## GPU acceleration

Channel generation (large-scale parameters, clusters, rays) is light and stays in NumPy.
The heavy part of a wideband MIMO study is turning path coefficients into frequency
responses, impulse responses and range-Doppler maps. That stage runs on the selected backend:

```python
pg.set_backend("torch", device="cuda", precision="single")   # or "cupy", or "numpy"
H = ch.frequency_response(400e6, 3300)                        # computed on the GPU, NumPy out
Ht = ch.frequency_response(400e6, 3300, as_numpy=False)       # stays on the GPU as a tensor
Hb = pg.batch_frequency_response(channels, 100e6, 273)        # many links in one call

with pg.use_backend("numpy"):                                 # temporary switch
    H64 = ch.frequency_response(400e6, 3300)
```

The contraction is a batched matrix product, chunked to bound device memory
(`max_elements`). Phases are formed in double precision even in single-precision mode, so
`precision="single"` stays within 1e-6 of the double result. `pg.available_backends()`
lists what is usable on the machine.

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

## What is in the package (v1.1)

| Module | What it does |
|---|---|
| `scenarios` | TR 38.901 V19 (Release 19) UMa, UMi-Street Canyon, RMa, InH-Office (mixed/open), InF indoor factory (SL, DL, SH, DH, HH) and SMa suburban macro: LOS probability, path loss, O2I (low, high, low-A) and car loss, LSP and SSP tables. `release=18` gives the earlier UMa/UMi tables |
| Rel-19 options | 7-24 GHz (FR3) tables, number-of-clusters variability, polarization power variability, 3GPP near-field scatterer distances, stochastic SNS at the BS and hand-grip SNS at the UT, handheld UT element pattern |
| `ntn` | Non-terrestrial networks (TR 38.811): satellite and HAPS scenarios for dense urban, urban, suburban and rural users in the S and Ka bands, slant-path absorption, scintillation, building entry loss, Bessel satellite antenna, orbits with geometric Doppler, Faraday rotation, NTN-TDL/CDL |
| `isac` | Integrated sensing and communication (TR 38.901 Rel-19 Clause 7.9): monostatic and bistatic TRP/UE sensing of people, cars, AGVs and drones; RCS models 1 and 2, multi-point targets, background reference points, wall reflections, range-Doppler maps, calibration against the 3GPP ISAC campaign |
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
| `scene`, `materials` | Site-specific 3D scenes: OpenStreetMap buildings (file or live Overpass download), OBJ/PLY meshes, generated grid cities, TR 38.901 Table 7.6.8-1 materials, vectorised ray casting, LOS maps; `Simulation(scene=)` takes the LOS state and indoor users from the map |
| `backend` | Compute backends for the frequency-domain stages: NumPy, PyTorch (CUDA, MPS, CPU) and CuPy; single or double precision; chunking; batched multi-link responses |
| `calibration` | Reproduces the TR 38.901 Sec. 7.8 calibrations (original campaign and the Rel-19 7-24 GHz campaign of R1-2506406) and bundles the 3GPP reference curves |

## Validation

`pytest` runs more than 340 tests, including comparisons with both 3GPP calibration campaigns, a
check of the Rel-19 tables against text extracted from the official TR 38.901 V19.5.0 file
and checks of the NTN model against the TR 38.811 tables and formulas.
ISAC: the large-scale coupling loss of TRP monostatic and TRP-TRP sensing is within 1 dB of
the 3GPP campaign (R1-2509126) for UMa and UMi, and the monostatic background within 2 dB.
Rel-19 (7 GHz): median coupling loss within about 1 dB for UMa/UMi and 3 dB for SMa, ASA and
ZSA within about 6 %.
Median coupling loss is within 1 dB and geometry within 1.2 dB of the 3GPP average for
UMa, UMi and InH at 6, 30 and 70 GHz, and ASD, ASA and ZSA are mostly within about 10 %. In the
fast-fading campaign the largest singular value is within 0.1 dB at the median, and the smallest within 1.1 dB
outdoors and 3 dB indoors. Known differences: delay spreads are 14 to 23 % low (they depend on how
the companies applied shadow fading) and UMa ZSD is 2.3 against 1.9 deg in the large-scale campaign. See
the docs for details.

Against other tools: one ray-traced city scenario runs end to end in Propagon Link, Sionna,
NeoRadium and the MATLAB 5G Toolbox on every release, with the same data and noise, and is
compared block by block ([docs/cross-tool.json](docs/cross-tool.json),
`tools/cross_tool_validation.py`). [docs/generator-checklist.json](docs/generator-checklist.json)
lists the features of today's dataset generators with their Propagon equivalent.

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

### QuaDRiGa parity track (v1.3 to v1.9)

Before more 2.0 features, Propagon is being brought to full feature parity with
QuaDRiGa v2.8.1. The item-by-item checklist is in
[docs/quadriga-parity.md](docs/quadriga-parity.md) (`python tools/parity_status.py`
recounts it). v1.3 adds the parameter-table engine and the simulation settings:

```python
sim = pg.Simulation("3GPP_38.901_UMa", fc=3.5e9)          # bundled parameter-table family
p = pg.params.load("my_scenario.json")                    # or key = value .conf text
p["DS_mu"] = -6.2; sim = pg.Simulation(p, fc=3.5e9)       # edit any of ~140 parameters
sim = pg.Simulation("Freespace", fc=28e9, use_3gpp_baseline=True, absolute_delays=False)
```

v1.4 adds spatial consistency of the small-scale parameters and more ways to generate paths:

```python
sim = pg.Simulation("UMi", fc=28e9, ssf_consistency=True,        # TR 38.901 7.6.3.1
                    autocorrelation="comb", sos_dims=3,           # smooth 3-D SoS fields
                    absolute_toa=True, drifting="multi",           # 7.6.9, multi-bounce
                    subpath_method="wideband", bandwidth=800e6)   # 7.6.2.2 rays
sdc = pg.scatterer_channel(sim, tx, rx, [[30, 20, 5]])            # deterministic scatterer
ch = pg.add_paths(sim.run(tx, rx), sdc)                           # mixed channel
maps = pg.lsp_map(sim, tx, x, y)                                  # LSP maps
```

v1.5 adds the ground reflection, geometric polarization and the multi-frequency alternative
generation method:

```python
sim = pg.Simulation("UMi", fc=28e9, ground_reflection="wet-ground",   # TR 38.901 7.6.8
                    polarization="geometric")                        # Jones matrices per ray
two_ray = pg.Simulation("TwoRayGR", fc=28e9).run(tx, rx)             # LOS + ground
chs = sim.run_multifrequency(tx, rx, [2e9, 6e9, 28e9],
                             method="alternative")                   # 7.6.5.1: shared delays/angles
```

v1.6 adds a pattern-based antenna toolbox:

```python
from propagon import arrayant as aa
bs = aa.generate("3gpp-mmw", M=4, N=4, Mg=2, Ng=2, fc=28e9, pol=6, tilt_deg=6)
ue = aa.generate("lhcp-rhcp-dipole")                    # circular polarization, 2 ports
meas = aa.import_pattern(f_theta, f_phi, az, el)          # measured patterns
arrays, layout = pg.read_qdant("antenna.qdant")           # QDANT XML files
tx = pg.Transmitter([0, 0, 25], array=bs.rotate(z_deg=30))
```

v1.7 adds tracks with scenario changes, network layouts and channel tools:

```python
tr = pg.Track.street(length=500, rng=1).set_scenario(["UMa", ("UMi", "LOS")])
lay = pg.Layout.generate("hexagonal", n_sites=19, isd=500).randomize_rx(100)
lay.set_pairing("power", threshold_db=6); chans = lay.get_channels(seed=1)
lay.to_kml("net.kml")                                    # view in Google Earth
ch = chans[("MT1", "BS1-1")].interpolate(times=t).quantize_delays(122.88e6)
```

v1.8 adds the link-level models and more scenario families:

```python
cdl = pg.CDL.from_3gpp("C", delay_spread=300e-9, asd=10, asa=45)   # TR 38.901 7.7
ch = cdl.channel(3.5e9, bs_array, ue_array, speed=30 / 3.6, times=t)
tdl = cdl.spatial_filter(tx_filter=("rect", 30))                   # 7.7.4
eva = pg.TDL.from_3gpp("EVA").channel(max_doppler=70, n_rx=2, n_tx=2,
                                      rx_corr=Ru, tx_corr=Re)      # TS 36.104
sim = pg.Simulation("V2X-Highway", fc=5.9e9)   # also "3D-UMa", "3D-UMi", "V2X-Urban",
                                               # "Jaeckel2019_Industrial"
car = aa.generate("vehicular", option=2, location="front-rooftop", fc=5.9e9)
```

v2.17 adds editable builders. `pg.Builder(sim, tx, rx)` holds the large-scale parameters, clusters
and scatterer positions of every link, so you can change them, add clusters at chosen places or
combine two scenarios before the channels are made (`examples/43_builders.py`). Links can be
spatially consistent at both ends, and long tracks can be streamed segment by segment.

v2.19 completes the QuaDRiGa checklist: MATLAB channel files (`pg.save_channels`), plots
(`pip install "propagon[plot]"`, `pg.plotting`), several carriers in one simulation, antennas inside KML
files, building-loss options and the import of any ray tracer's path list
(`examples/44_drive_plots_matlab.py`). The fast-fading calibration of TR 38.901, with its singular
values, runs with `calibration.run_full_calibration`.

v2.21 adds every other widely used channel model (`examples/47_every_channel_model.py`):

```python
sim = pg.Simulation("M.2412-UMa_A", fc=4e9)                          # IMT-2020 models A and B
cost = pg.COST2100Model("outdoor-nlos", bs=[[0, 0, 10], [80, 0, 10]], bs_common=0.3)
hill = pg.PathProfile(km, metres)                                    # or .from_terrain(terrain, a, b)
pg.itu.p1812(hill, 900e6, h_tx=30, h_rx=1.5).loss                    # also p452, p528, p1546, ...
pg.itu.p1411(150, 28e9, los=False)                                   # short links in towns, p1238 indoors
pg.longley_rice(hill, 900e6, h_tx=30, h_rx=1.5).loss
walk = pg.TCSLModel("UMa", seed=1).channel(tx, rx, 28e9)             # measured statistics, moving user
```

The METIS channel model is missing: its parameter tables (deliverable D1.4) are no longer published.
[docs/scenario-coverage.md](docs/scenario-coverage.md) lists all scenarios.

v2.16 adds the last scenario families:

```python
sim = pg.Simulation("WINNER-C2", fc=2.6e9)     # also WINNER-A1/B1/B3/B4/C1/C4/D1, "M.2135-UMa", ...,
                                               # "mmMAGIC-UMi", "mmMAGIC-Indoor", "Berlin-UMa",
                                               # "Dresden-UMa", "D2D-Urban", "Jaeckel2020_NTN_Urban"
lms = pg.LandMobileSatellite("suburban", elevation_deg=40, fc=2.2e9)   # ITU-R P.681 fading
drive = lms.simulate(5000.0, seed=1)
```

v1.9 completes the QuaDRiGa-parity track with satellites, meshes and calibrations:

```python
leo = pg.Constellation.walker_delta(550e3, 53, n_planes=24, sats_per_plane=22, phasing=1,
                                    epoch="2026-12-12T08:00:00Z")    # or .gso(), .from_tle(text)
view = leo.ue_perspective(48.14, 11.58, 0, times, min_elevation_deg=25)
tracks = leo.tracks(48.14, 11.58, times, min_elevation_deg=25)      # -> Transmitter(track=...)
loss = pg.mesh.diffraction_loss(scene, tx, rx, fc=3.5e9)            # Fresnel-zone ray bundle
ang = pg.analysis.estimate_angles(ch, rx_array)                     # path angles from coefficients
pg.ntn_calibration.run_ntn_calibration(case=6)                      # TR 38.821 SLS calibration
pg.calibration_36873.run_calibration_36873("3D-UMa", phase=2)       # TR 36.873 calibration
```

## Site maps (2.0, first module)

```python
scene = pg.fetch_osm(40.7484, -73.9857, radius_m=300)   # buildings from OpenStreetMap
m = scene.los_map([0, 0, 25], x, y, z=1.5)                # 1 LOS, 0 NLOS, -1 indoors
sim = pg.Simulation("UMi", fc=28e9, scene=scene)          # LOS state from the map

# anywhere on Earth: any lat/lon box, tiles cached in ~/.cache/propagon
loop = pg.fetch_osm_bbox(41.875, -87.635, 41.885, -87.620)
doc = pg.fetch_overture(41.862, -87.632, 41.885, -87.617)   # Overture Maps (pip install pyarrow shapely)
chicago = pg.from_geojson(doc, center=(41.8685, -87.6244), radius_m=450)
```

Map data from OpenStreetMap is (c) OpenStreetMap contributors, ODbL. Overture Maps
buildings are (c) OpenStreetMap contributors, Overture Maps Foundation, ODbL, with
further sources listed in `propagon.ATTRIBUTION["overture"]`.

## Ray tracing (2.0, module 2)

```python
rt = pg.RayTracer(scene, max_depth=2, diffraction=True, scattering=True)
paths = rt.trace([0, 0, 25], rx_points, fc=28e9)        # LOS, reflections, UTD diffraction, scattering
paths.gain_db(), paths.delay_spread(), paths.summary()
ch = paths.to_channel(tx_array=bs_array, rx_index=[0])[0]  # a Channel: frequency/impulse response
cov = rt.coverage([0, 0, 25], x, y, z=1.5, fc=28e9)      # path-gain map
```

## Materials and terrain (2.0, module 3)

```python
pg.get_material("itu-glass").transmission_loss_db(28e9)          # ITU-R P.2040-4 Table 3 classes
pg.layered_material("double-glazing", [("itu-glass", 0.004), ("itu-vacuum", 0.016), ("itu-glass", 0.004)])
terrain = pg.fetch_dem(37.735, -122.475, 37.770, -122.425)        # Copernicus DEM, anywhere on Earth
scene = pg.from_geojson("city.geojson", terrain=terrain)          # buildings stand on the terrain
loss = pg.terrain.terrain_loss_map(terrain, [0, 0, 30], x, y)     # ITU-R P.526 Bullington
```

Terrain data: produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus
Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all
rights reserved (`propagon.terrain.ATTRIBUTION`).

## Coverage and site planning (2.0, module 4)

```python
sites = pg.Site.tri_sector([12, -20, 25], power_dbm=40, downtilt_deg=8)
cov = pg.coverage_map(sites, x, y, fc=3.5e9, scene=scene, method="raytrace")   # or method="3gpp"
cov.best_rx_dbm, cov.best_server, cov.sinr_db, cov.serving("delay_spread"), cov.summary()
plan = pg.plan_sites(pg.roof_candidates(scene), x, y, n_sites=3, fc=28e9, scene=scene,
                     objective="coverage", rx_dbm=-70)                         # greedy rooftop sites
```

## Error bars (which number is how uncertain)

Two different things make a simulated number uncertain, and they are kept apart:

* **Random runs.** Another seed gives another number. More runs make the interval narrower.
* **Model error.** The real level at a place differs from the predicted one. More runs do not help.

```python
from propagon import uncertainty as un

r = run_coded(carrier, n_blocks=100); r.bler_interval()          # no error in 100 blocks: a rate of 0 to 3.7 %, not "0"
kpis(run_drops(net, n_drops=8)).intervals()["se_avg"]            # value, low, high; kpis(...).table() prints them too
un.mean_interval(one_value_per_seed)                             # any number of your own, from whole independent runs
un.paired_difference(a, b)                                       # two variants run with the same seeds

cov = pg.coverage_map(sites, x, y, method="3gpp", scenario="UMa")
bars = cov.error_bars()                                          # shadow fading (and line of sight) of the scenario
bars.low_dbm, bars.high_dbm, bars.probability(rx_dbm=-100)       # per point
bars.coverage(rx_dbm=-100)                                       # share of the area, with its interval

err = pg.ModelError.from_comparison(predicted_dbm, measured_dbm, los=los, positions=xy, place=city)
pg.coverage_map(sites, x, y, scene=scene).error_bars(err)        # ray tracing: the error comes from measurements
paths.gain_interval(err)                                         # and for single links
```

The ray tracer has no built-in accuracy: without a `ModelError` its maps refuse to give error bars.
`un.measured_errors()` lists the errors that Propagon's own comparisons with measurements found, each with its source. So
far these are two drives over farm land, and one transmitter in central London: with the map of the city libraries and with the
town from a laser survey, each with the settings of the libraries and with `atlas.TOWN_TRACER` ("Ray tracing against a measured city" below). An error from one place says nothing
about how much places differ, so give `place=` when you have measured several. In a setup file, `[coverage]` takes `error_bars = true` (3GPP
path loss) or `error_sd_db`, `error_mean_db` and `error_corr_distance_m`.

`tools/check_error_bars.py` counts how often the 95 % intervals hold the truth (`docs/error-bars.json`): 93 to 99.5 % for link
error rates, 92 to 98 % for network KPIs over 3 to 10 drops, 95 % for the levels and 92 to 95 % for the shares of 3GPP maps.
The truth is there the simulator run for long, or the 3GPP model with its shadowing, not a real network.

## Hybrid channels (2.0, module 5)

```python
paths = pg.RayTracer(scene, max_depth=2, diffraction=True).trace(tx, rx, fc=28e9)
hyb = pg.HybridModel("UMi", no_path="3gpp").apply(paths)   # TR 38.901 Clause 8: + random clusters
hyb.delay_spread(), hyb.info["links"], hyb.to_channel(tx_array=bs)
cov = pg.coverage_map(sites, x, y, fc=28e9, scene=scene, method="hybrid", scenario="UMi")
```

## Measurement calibration (2.0, module 6)

```python
meas = pg.Measurement(tx_gps, rx_gps, 6.75e9, delays=mpc_delays, powers_db=mpc_powers_db)
loc = pg.calibrate_location(rt, meas, "both", d_max=7.0)       # fix GPS errors by PDP alignment
res = pg.calibrate_materials(rt, measurements, ["concrete", "itu-glass"], fit="eps")
res.scales, res.rmse_before, res.rmse_after
```

## Measurement-based statistical model (2.0, module 7)

```python
m = pg.TCSLModel("UMi", seed=1)                   # or "InH"; 0.5-150 GHz
ch = m.generate(d=120.0, fc=16.95e9, los=False)    # time clusters + spatial lobes
ch.delay_spread(), ch.angular_spread("aoa"), ch.omni_pdp()
paths = m.paths(tx, rx, 28e9, xpr_db=20)            # Paths: arrays, MIMO, blockage, coverage
paths, loss = pg.environment.blockage_model_b(paths, [[39.5, 0.0]], "human")
pg.rain_loss(73e9, 25, 200), pg.foliage_path_loss(28e9, 10, 5)
```

Delay spreads are calibrated to the medians the parameter papers report (`ds_calibration=False`
keeps the published procedure unscaled). Indoor channels below 28 GHz use the lobe angular
spreads measured at 6.75 and 16.95 GHz.

## AI/ML datasets (3.0, module 1)

Datasets for the three AI/ML use cases of 3GPP TR 38.843, built with its evaluation assumptions
(Tables 6.2.1-1, 6.3.1-1 and 6.4.1-1), with the study's metrics:

```python
from propagon import ai
csi = ai.csi_dataset(1000)                          # H (U, T, PRB, rx, 32 ports), eigenvectors W per subband
pred = ai.csi_dataset(500, purpose="prediction", speed_kmh=[30, 60])   # CSI every 5 ms
bm = ai.beam_dataset(1000)                          # L1-RSRP of 32 Tx x 8 Rx beams at 30 GHz, Set A / Set B
bmt = ai.beam_dataset(500, mode="temporal")         # UE trajectories (Clause 6.3.1 options 1-3)
pos = ai.positioning_dataset(1000)                  # InF-DH, 18 TRPs, CIRs with absolute time of arrival
csi.save("csi.npz"); ai.load_dataset("csi.npz"); csi.split(0.2); csi.to_torch("H", "W")
ai.sgcs(W_hat, csi["W"]); ai.beam_metrics(scores, bm["rsrp_dbm"][:, 0])   # SGCS, Top-1, Top-K/1
```

```bash
propagon dataset beam -n 1000 --out beams.npz      # csi, csi-prediction, beam, beam-temporal, positioning
```

## Ray tracing against a measured city

Ofcom measured the signal of one transmitter, 25 m high, on the streets of central London in spring 2017, at six frequencies from
449 MHz to 5.85 GHz. Traced with the settings of the city libraries, and with nothing in the ray tracer adjusted to the measurements, the errors 30 to
1,000 m from the transmitter are (rms, some 12,000 values at 5,000 places):

| town | transmitter | ray tracer | TR 38.901 UMa formula |
|---|---|---|---|
| city library: the map of today, heights from open data | as published | 15.4 dB | 11.9 dB |
| the same | on the station's deck | 14.0 dB | 11.2 dB |
| London of 2015, from a laser survey | as published | 13.0 dB | 11.8 dB |
| the same | on the station's deck | 10.2 dB, mean +0.6 dB | 10.5 dB, mean -6.4 dB |

A positive mean is a signal predicted too strong. Two things in the lower rows differ from today's map and from the data file. Neither was
chosen by the error of the ray tracer:

- The town. Whole blocks next to the transmitter were torn down after the measurements to make room for a new railway station. The map of
  today lacks them, and a laser survey of February 2015 still has them.
- The transmitter. The published position is a building 24 m high, while the van with the mast stood "on a raised structure". By the heights
  in the document this structure is 8 m high, as is the deck of Euston station. `tools/find_city_transmitter.py` finds the spot on the deck without
  tracing rays: from there, the loss over the roofs of the survey explains best how the measured loss changes over the town. It is 86 m from the
  published point, give or take 10 m, and a search of the whole neighbourhood leads to the same place. The search leaves out the yard of the deck
  and a bridge 360 m away. In open view there, the measured loss is that of empty space within 2 dB (median). The spot is thus an estimate from
  the measurements, but not from the error of the ray tracer. At the same 600 places the eight next best spots gave 9.9 to 12.2 dB, and the one
  used here 10.5 dB.

What to expect from this:

- With the right town and spot, the ray tracer is as good as the formula. Its mean is right, while the formula is 6 dB too weak, but its single
  places scatter more (10.2 against 8.4 dB). Behind buildings it is better up to 300 m (7.6 against 13.1 dB) and worse beyond 700 m
  (10.8 against 7.8 dB).
- The map and the position matter most: together they take the error from 15.4 to 10.2 dB. The scene has no trees. For 7 % of the
  values it shows the transmitter in open view, while the survey has something in the way, in half of the cases a tree. There the signal
  comes out 14 dB too strong.
- For 9 % of the values the tracer finds no path at all, nearly always behind two or more roof edges: with these settings it follows waves
  around one edge only. These values are not in the table.
- The formula is made for 0.5 to 100 GHz, thus 449 MHz lies just below its range. It uses the view of the transmitter in the same scene.
- This is one transmitter in one town.

Numbers per frequency and distance: `docs/city-measurements.json`. Checks: `tools/check_city.py` and
`tools/find_city_transmitter.py`, with the two open data sets they name.

### Trees, several bounces and waves over the roofs

Three additions, off by default, close part of these gaps: trees from the open map of their heights by Meta and the World Resources
Institute, scattered paths with up to three contacts, and waves that bend over several roofs.

```python
import propagon as pg
from propagon import atlas
scene, sources = atlas.city_scene(51.5305, -0.134, 1100, trees=True)          # sources: whom to name for the data
mast, phone = [-20, -84, scene.floor(-20, -84) + 25], [120, 80, scene.floor(120, 80) + 1.5]
paths = pg.RayTracer(scene, **atlas.TOWN_TRACER).trace(mast, [phone], 2.6e9)
```

Errors (rms) at places that had a path before, so that all columns cover the same ones:

| town | transmitter | ray tracer before | with the three | TR 38.901 UMa formula |
|---|---|---|---|---|
| city library | as published | 15.4 dB | 11.9 dB | 11.9 dB |
| the same | on the station's deck | 14.0 dB | 11.8 dB | 11.2 dB |
| London of 2015 | as published | 13.0 dB | 10.2 dB | 11.8 dB |
| the same | on the station's deck | 10.2 dB | 8.5 dB | 10.5 dB |
| of these, places without a part in the choice of the methods | | 10.4 dB | 8.5 dB | 10.5 dB |
| Vienna, 163 stations, levels fitted | | 11.1 dB | 9.8 dB | 10.5 dB |

- No value in the methods was taken from the measurements. But which parts to add was decided after the first comparison, with 1,200 places
  of London. The other 4,042 places have a row of their own.
- With the London of 2015 and the transmitter on the deck, the gain is 1.8 dB (95 % interval 1.2 to 2.4 dB) over the ray tracer before, and
  2.0 dB (0.6 to 3.4 dB) over the formula. At 600 places it is 0.9 to 1.8 dB over the ray tracer before for each of the nine likely spots of the
  transmitter, and the lead over the formula holds for eight of them. Most of the gain comes from the bounces, and 0.1 dB from the waves over the
  roofs. The trees alone lower the scatter, but leave the mean 3 dB too weak until the bounces are added.
- The 9 % of the values that had no path before now have one, but it is 18 dB too weak on average (rms 22.5 dB, formula 6.3 dB). Over all values
  together the ray tracer gets 10.5 dB and the formula 10.2 dB. These dark places are far away: behind buildings the error is 6.5 dB up to
  300 m (formula 13.1), 7.3 dB up to 700 m (11.1), and 13.3 dB beyond (7.5).
- Where the scene shows open view and the survey has something in the way, the signal is still 11 dB too strong (formula: 10 dB).
- Vienna is an open drive test of the networks there ([Wiedner, TU Wien](https://doi.org/10.5281/zenodo.18322065), CC BY 4.0). The
  positions of its stations are estimates, and nobody says how much power they sent. Thus level, direction and tilt were fitted for each
  cell, in the same way for every column. This row shows that the additions help in another town (by 1.3 dB, 95 % interval 1.1 to
  1.4 dB), not how well a level is met. The loss of free space alone does best there (9.2 dB).
- A trace takes about twice as long as with the settings of the city libraries.

How it works, and what it leaves out: "Whole towns" in `docs/model.md`. Example: `examples/99_whole_town.py`. Checks: `tools/check_city.py --town`,
`tools/check_vienna.py`, and `tools/check_roofs.py` for the waves over the roofs, against full solutions of Maxwell's equations.

## Absorbers, fast radio maps, compiled ray queries and images (2.13.1)

A perfect absorber material, a shoot-and-bounce radio map mode, compiled ray queries on all CPU
cores (`pip install propagon[fast]`) and ray-traced images with shadows, sky light, radio maps
and paths:

```python
scene.add_object(pg.objects.box(name="wall", position=(0, -40, 0), length=0.5, width=12, height=8,
                                material="absorber"))              # every ray that touches it ends
m = rm.radio_map(sites, rm.ground(x, y, 1.5, scene), 3.5e9, tracer=rt,
                 method="sbr", samples=10_000_000)                 # 10 million rays, ~1 s on 4 cores
img = pg.render(scene, pg.Camera.overview(scene), paths=paths, radio_map=m, filename="city.png")
```

On the shared Sionna RT checks (`tools/compare_sionna_gaps.py`, same CPU, numbers in
`docs/gaps-benchmark.json`): absorber paths 588 of 589 the same; SBR radio map cells 0.02 dB
apart (median) with the same 10 million rays, 1.0 s against Sionna's 0.47 s; path tracing on the
5,760-triangle city 1.9 s against 3.5 s and mixed reflection-diffraction paths 4.1 s against
14.1 s, with the same paths as before.

## Scene files, 3D viewer and radar (2.9)

Read and write Mitsuba XML (Sionna RT, Blender) and glTF scenes, view them in 3D, and trace radar
echoes of any mesh, TR 38.901 target or point target:

```python
scene = pg.load_scene("munich/munich.xml")              # also .glb/.gltf, .obj/.ply/.stl, .osm, .geojson
pg.save_scene(scene, "out/scene.glb")                   # or .xml (Mitsuba + PLY), .ply, .obj
paths = pg.RayTracer(scene, max_depth=2).trace(tx, rx, 3.5e9)
pg.show(scene, paths=paths, radio_map=rmap)             # interactive 3D view in a notebook or a page
S = pg.radar.rcs(car, 77e9, incident=[[-1, 0, 0]])     # physical-optics RCS
echoes = pg.radar.radar_echoes(rt, radar_pos, [radar_pos], "car", 77e9) # delay, Doppler, power
```

## Gradients through the ray tracer (2.8)

`DiffTracer` re-runs the full ray tracer at every step and rebuilds every path (reflection,
refraction, diffraction, scattering and mixed paths) in PyTorch, so gradients flow to positions,
velocities, object poses, materials, scattering parameters, antennas and precoders, and to radio
maps (`pip install propagon[torch]`):

```python
import torch
from propagon.difftrace import DiffTracer, DiffArray, diff_radio_map
dt = DiffTracer(rt, fc=3.5e9)                           # rt = RayTracer(scene, ...)
eps, sigma = dt.parameters("eps_r", "sigma")             # per material; also thickness, roughness, ...
P = dt.trace(tx, rx)                                     # tensors in, DiffPaths out
loss = (P.channel(freqs).abs() - H_meas.abs()).pow(2).sum()
loss.backward()                                          # d loss / d eps_r, sigma, tx, rx, ...
m = diff_radio_map(dt, sites, surface, antennas=DiffArray(panel, 3.5e9), orientations=ori)
```

## Differentiable channel (3.0, module 2)

A PyTorch copy of the ray tracer's line-of-sight and reflected paths, with gradients with respect
to positions, material permittivity and conductivity, array geometry and sector orientation
(`pip install propagon[torch]`):

```python
from propagon import ai
dc = ai.DiffChannel(rt, tx, rx, fc=28e9)            # rt = RayTracer(scene); path sets from rt.trace
dc.check()                                          # same gains and delays as the ray tracer
H = dc.frequency_response(freqs, rx=r, eps_r=e)     # (N, F, Er, Et), differentiable in r and e
ai.locate(rt, tx, H_meas, freqs, 28e9, rx0, search_radius=8, search_step=2)   # position from a channel
ai.calibrate_materials(rt, tx, rx, H_meas, freqs, 28e9, materials=["concrete"])  # eps_r, sigma
```

## Generative channel models (3.0, module 3)

A conditional diffusion model in NumPy (trains on a CPU, samples in the browser), with two bundled
models trained on the TR 38.901 generator and checked on carriers they did not see:

```python
from propagon import ai
sm = ai.statistics_model()                          # serving-link CL, geometry, DS, ASD, ASA, ZSD, ZSA
s = sm.sample("UMa", fc_ghz=30.0, n=2000)           # any carrier 2-100 GHz, UMa / UMi / InH
ai.validate_statistics(sm, "UMa", 30.0)             # KS vs the generator, percentiles vs 3GPP curves
lm = ai.link_model()                                # path loss + spreads of one link
lm.sample("UMi", 28.0, d2d=[50, 200], h_ut=1.5, state="NLOS")
m = ai.ConditionalDiffusion(x_dim, c_dim); m.fit(X, C); m.sample(C_new); m.save("model.json")
```

## Neural radio maps (v2.18, AI part 2)

A convolutional network that predicts a 256 x 256 m path-gain map from the building map in about
0.1 s (NumPy, also in the browser), trained on Propagon's ray tracer. On cities it never saw it is
within 1.1 dB of the tracer in line of sight and 4.3 dB (median) out of it:

```python
from propagon import ai
from propagon.ai import radiomap
m = ai.neural_radio_map()                           # bundled model, 3.5 GHz, 4 m grid, rx 1.5 m
city = radiomap.random_city(seed=7)                 # or any Scene (OSM, Overture, OBJ ...)
p = m.predict(city, tx=[0.0, 0.0, 30.0])            # gain_db, excess_db, p_path, no_path, x, y
ai.evaluate_radio_map(m, n_maps=10)                 # RMSE vs the ray tracer on unseen cities
F, E, T = ai.radio_map_training_data(1000, workers=4); net, _ = ai.train_network(F, E)
```

## CSI compression and prediction (v2.24, AI part 2)

The two CSI use cases of 3GPP TR 38.843 with their 3GPP benchmarks and bundled models: the Rel-16
enhanced Type II codebook (from the TS 38.214 tables) against a two-sided AI compressor, and the
nearest historical CSI and a Wiener filter against an AI predictor, compared with the company
results of the TR 38.843 workbooks:

```python
from propagon import ai
from propagon.ai import csi
w = csi.layer1(ai.csi_dataset(500))                 # layer-1 eigenvectors, 14 subbands x 32 ports
w_hat, bits = csi.etype2(w, param_combination=1)    # 65-bit enhanced Type II report, SGCS ~0.76
m = csi.csi_models()                                # AI models X (80 bits), Y (129), Z (234), predictor
csi.evaluate_compression(w)                         # SGCS against payload, codebook and AI
past, fut = csi.prediction_windows(ai.csi_dataset(50, purpose="prediction", speed_kmh=30))
csi.evaluate_prediction(past, fut, speed_kmh=30)    # nearest 0.76, Wiener 0.88, AI 0.93
csi.compare_38843()                                 # spread of the company results
```

## Benchmarks for AI channel models (AI part 2)

Eight tasks with frozen data, fixed splits and one scoring function: radio maps of 100 real cities,
CSI compression and prediction, beam prediction in space and time, indoor positioning, material
calibration, and signal strength measured on a campus. Every task has a second test set under other
conditions. Leaderboards: https://propagon.github.io/benchmarks/

```python
from propagon import benchmarks as bench
train, test = bench.load("beam-spatial", "train"), bench.load("beam-spatial", "test")   # downloaded once, checked
pred = {"scores": my_model(test.inputs["rsrp_b"])}
bench.score("beam-spatial", pred)                    # all metrics, 95 % interval of the main one
bench.run_baseline("beam-spatial", "knn")            # reference methods to compare with
print(bench.format_table("beam-spatial"))
```

```bash
propagon benchmark list
propagon benchmark run positioning time-of-arrival --out a.npz
propagon benchmark score positioning a.npz
propagon benchmark leaderboard positioning --split shift
```

## Learned calibration (v2.23, AI part 2)

Fit wall materials, path loss or a whole scenario table to measurements, by gradient descent or
Hamiltonian Monte Carlo. The result is a range of values that agree with the data, not one number,
and predictions come with intervals (NumPy only):

```python
from propagon import ai
post = ai.infer_materials(rt, measurements, ["concrete", "itu-glass"], observable="paths")
print(post.summary())                               # median and 90 % interval of every parameter
post.apply(rt); post.predict(rt, tx, rx)            # calibrated scene; path gain with an interval
pl = ai.infer_pathloss(distance, loss_db, site=names, censored=below_floor)
table = ai.infer_table(base, {"DS": ds}, fc=6e9).parameters()        # 3GPP table updated by your data
```

On a real campus, three measurements per receiver predict the rest within 7.4 dB RMS (least squares:
10.9 dB). `examples/46_learned_calibration.py`.

## Model hub (v3.0, AI-native complete)

Every trained model in Propagon is in one hub, each with a model card: what it is for, what it
was trained on, where it is valid, how accurate it is on unseen data (next to the classical method
or the 3GPP companies), where it fails, its size and the SHA-256 of its weights. Each card also
has a short check with fixed seeds, so `verify` reproduces the card's value on your machine:

```python
from propagon.ai import hub
print(hub.table())                        # 10 models: channel statistics, radio map, CSI, receivers
card = hub.card("neural-radio-map")
print(card.markdown())                    # the full card
m = hub.load("neural-radio-map")          # refuses a file that doesn't match the card's hash
hub.verify("csi-compressor-80")           # {"hash_ok": True, "value": 0.803, "expected": 0.803, "ok": True}
hub.save_model("mine.json", card, model.to_dict())   # pack your own model with its card
hub.register("my_models/")                # and add a folder of them to the hub
hub.fetch("csi-predictor")                # download from https://propagon.github.io/models/
```


## Camera, LiDAR and traffic (v3.1)

Vehicles and people move through the streets while a camera, a LiDAR and the ray tracer look at the
same 3D scene. One file holds pictures, depth, labels, point clouds, positions and channels.

```python
import propagon as pg
from propagon import multimodal as mm

seq = mm.multimodal_preset("crossing", frames=10)     # or "drive", "platoon", "drone"
seq.data("camera", 0)["rgb"]                          # picture; also depth, labels and boxes
seq.link_table("rsu")                                 # line of sight, blocker, path gain, Doppler
seq.save("crossing")                                  # crossing.pgq

data = mm.make_dataset("38.901/UMi", n=1000)          # a dataset for each of the 97 scenarios
print(mm.catalog_table())                             # all of them (docs/scenario-coverage.md)
```

See `examples/50_multimodal.py`.

## Network stack (v4.1 to v4.6)

`propagon.stack` runs the user-plane protocols of 5G NR (SDAP, PDCP, RLC, MAC) over a simulated radio, byte for byte: real
IP packets in, transport blocks over the channel, IP packets out with the delay and the losses that the protocols cause.

```python
from propagon.stack import ProtocolBench, UserStack, bearer_for, user_plane_latency, write_pcap
from propagon.system import FTPModel3

traffic = FTPModel3(2.0, 5e5).arrivals(4, 1.0, seed=1).named("files")     # 4 users, 1 s of file downloads
r = ProtocolBench(traffic, dict(files=9), n_users=4, duration=1.0, stack=dict(record=True, sdap=False)).run()
r.flows()["files"]                                             # delivered, latency, goodput
write_pcap("run.pcap", r.driver)                               # open it in Wireshark
user_plane_latency("UL", "DDDSU", scs_khz=30)                  # analysis of TR 37.910, seconds
```

`StackSimulation` runs the same protocols over Propagon System's network simulation (TR 38.901 channels, interference, MIMO,
HARQ, TDD and subband full duplex). Wireshark decodes the simulated blocks without a difference, latency agrees with 3GPP's
own evaluation (TR 37.910), and the tests replay the conformance sequences of TS 38.523-1. Guide:
[docs/stack.md](docs/stack.md), example: [examples/63_network_stack.py](examples/63_network_stack.py).

With `control=ControlConfig()` phones start without a connection. They get paged, use the random access channel, set up
and secure a connection with the real messages of TS 38.331, sleep between packets, hand over to other cells and find
back when their link breaks:

```python
import numpy as np
from propagon.stack import ControlConfig, DriveTest, DrxConfig, NrCell, RadioTrace
from propagon.system import PeriodicTraffic

t = np.arange(1000) / 100                                      # signal levels every 10 ms: a trace or a ray tracer
levels = RadioTrace(np.stack([-80 - 3 * t, -110 + 3 * t], 1))  # dBm of two cells
call = PeriodicTraffic(20, 160).arrivals(1, 10.0, seed=1).named("call")
r = DriveTest([NrCell(pci=1), NrCell(pci=2)], call, {"call": 1}, duration=10.0, traces=[levels],
              control=ControlConfig(inactivity=5.0, drx=DrxConfig(0.040, 0.010, 0.010))).run()
r.messages(), r.moves(), r.states(), r.power().power           # RRC messages, handovers, states, battery
```

Guide: [docs/stack-control.md](docs/stack-control.md), example:
[examples/64_connection_control.py](examples/64_connection_control.py).

Applications give the phones something to do: web pages, videos, calls, games and downloads, packet by packet over TCP
(CUBIC, BBR, Reno, L4S) and UDP, through the radio, the core network and the Internet to a server and back:

```python
from propagon.stack import Call, Download, Internet, ProtocolBench, QueueConfig, TcpConfig, WebPage, bearer_for

r = ProtocolBench(apps=[WebPage(main=30_000, objects=[20_000] * 20)], duration=3.0, internet=Internet(2000)).run()
r.apps["web"].load_time, r.apps["web"].mos                     # seconds; mean opinion score (ITU-T G.1030)
short = bearer_for(9, queue=QueueConfig(aqm="codel"))          # a queue that does not grow
r = ProtocolBench(apps=[Call(qos=short), Download(qos=short, tcp=TcpConfig("cubic"))], duration=10.0).run()
r.apps["call"].quality("DL"), r.apps["download"].goodput()     # delay, lost speech and score of the call; bit/s
```

Transfers are as fast as between two Linux kernels (12 cases, at most 3 % apart), and Propagon's TCP talks to the
kernel's. Guide: [docs/stack-internet.md](docs/stack-internet.md), example:
[examples/65_internet_and_applications.py](examples/65_internet_and_applications.py).

`propagon.oran` opens the base stations to controllers. Your own control program (xApp) subscribes to measurements and
sends orders over the E2 interface of the O-RAN ALLIANCE, in its real messages:

```python
from propagon.oran import Label, Ric, XApp, write_e2_pcap
from propagon.stack import Download, ProtocolBench, RrmPolicyRatio, Slice

FAST, PUBLIC = Slice(1, 1), Slice(1, 2)

class Promise(XApp):                                           # at least 30 Mbit/s for one network slice
    def on_node(self, node):
        self.share = 50
        self.measure({"DRB.MacSduTransmittedVolumeDL": [Label(slice=FAST)]}, every=0.1, cell=node.cells[0].pci)

    def on_report(self, report):                               # kbit in 0.1 s
        mbps = report.get("DRB.MacSduTransmittedVolumeDL", slice=FAST) / 100
        self.share = min(max(self.share + (5 if mbps < 30 else -1), 0), 100)
        self.set_shares(report.cell, {FAST: RrmPolicyRatio(minimum=self.share)})

ric = Ric([Promise()])
r = ProtocolBench(apps=[Download(user=u, qos=(9, FAST if u == 0 else PUBLIC)) for u in range(4)], n_users=4,
                  duration=3.0, dl_bits=3000.0, ric=ric).run()
r.apps["download"].goodput(1.0), ric.actions[-1], write_e2_pcap("e2.pcap", ric)
```

There are 106 measurements as 3GPP defines them, ready-made xApps for slices, load, energy and traffic steering, and A1
policies of the operator. The messages are the same as those of two independent ASN.1 programs, and Wireshark reads them
without a difference. Guide: [docs/stack-oran.md](docs/stack-oran.md), example:
[examples/66_oran_xapps.py](examples/66_oran_xapps.py).

A phone can use two base stations at the same time. Its data takes the faster way or both, and the second base station
comes and goes with the messages of TS 38.331:

```python
from propagon.stack import BearerPath, Download, DualConnectivity, ProtocolBench, XnLink

wide = ProtocolBench(apps=[Download()], duration=3.0, dl_bits=1500.0)
small = ProtocolBench(duration=3.0, dl_bits=4000.0)            # the second radio: also a DriveTest, at any frequency
r = DualConnectivity(wide, small, path=BearerPath("split"), xn=XnLink(delay=0.005)).run()
r.apps["download"].goodput(1.0), r.ways(), r.xn()              # bit/s; bytes on each way; what crossed the link
```

Devices also talk to each other directly, without a base station: cars on a highway, groups, and two phones that share
files, calls or an Internet connection:

```python
from propagon.stack import DeviceChannel, HighwayChannel, Messages, Sidelink

r = Sidelink(HighwayChannel(), Messages(size=300, period=0.1)).run(2.0)       # 150 cars that warn each other
r.prr_at(310), r.losses(320)                                   # share that arrives 310 m away; why the rest does not
r = Sidelink(DeviceChannel([0, 40]), apps=[Download(size=5e6, user=0, peer=1)]).run(4.0)      # from phone to phone
r.apps["download"].goodput()
```

And servers stand next to the cells. They follow a phone that drives away, their computers have queues, and a phone can
share a neural network with them:

```python
from propagon.stack import EdgeNetwork, EdgeSite, Offload, Processor, network_splits

edge = EdgeNetwork([EdgeSite("west", computer=Processor(1e12, load=0.5)), EdgeSite("east", cells=(1,))],
                   between=0.010, follow="replace")            # sites 10 ms apart; with DriveTest the server moves
camera = Offload(splits=network_splits("AlexNet"), use="auto", period=0.1, device=Processor(1e10))
r = ProtocolBench(apps=[camera], duration=3.0, internet=edge).run()
r.apps["offload"].quality(1.0), r.apps["offload"].parts(1.0)   # how fast, who computed; where the time went
```

The highway lies on average within 0.06 of eight company simulations in the 3GPP study on V2X (share of messages that
arrive). Pictures take as long to a near and a far server as in a measured private 5G network, within 0.3 ms. Guides:
[docs/stack-dual.md](docs/stack-dual.md), [docs/stack-sidelink.md](docs/stack-sidelink.md) and
[docs/stack-edge.md](docs/stack-edge.md), examples: [67](examples/67_two_base_stations.py),
[68](examples/68_direct_links.py) and [69](examples/69_edge_servers.py).

Real programs use the simulated network live, at the speed of your clock. A browser goes through a proxy on any
system; on Linux every program can run on the simulated phone:

```bash
propagon emulate --proxy 1080 --down 20 --up 5               # then set the proxy of the browser to 127.0.0.1:1080
propagon emulate --server "iperf3 -s" --phone "iperf3 -c 10.45.0.1 -R" --pcap phone.pcap
```

`Emulation` does the same from Python with any `ProtocolBench` or `DriveTest`, so a call notices a handover, and
`RicServer` is an O-RAN controller in a program of its own. All packets come out at the times of the exact simulation.
Guide: [docs/stack-emulation.md](docs/stack-emulation.md), example: [70](examples/70_real_time_emulation.py).

## Co-simulation with ns-3 and OMNeT++ (v5.0)

ns-3, OMNeT++ with INET, or a simulator of your own runs at the same time as Propagon, step by step. It gets Propagon's
channels for its radios, ray-traced or from TR 38.901, and Propagon's 5G network for its packets:

```bash
propagon cosim ns3 ~/ns-3.49                                  # writes the module for ns-3
propagon cosim omnetpp ~/simulations                          # writes the project for OMNeT++ and INET
```

```python
from propagon.cosim import CoSimulation, LiveCells, RayTracedChannel

r = CoSimulation(channel=RayTracedChannel(scene, fc=3.5e9)).run(["./ns3", "run", "propagon-nr"], cwd="ns-3.49")
r = CoSimulation(network=LiveCells(net=net, n_users=2, duration=6.0)).run(
    ["./ns3", "run", "propagon-phones --phones=2 --seconds=6 --speed=15"], cwd="ns-3.49")
r.flows(), r.network.moves()                                  # rates and delays of the packets of ns-3; handovers
```

The other simulator leads, and nothing has to be known in advance: where a phone goes can depend on what the network does.
Signal levels, packets and arrival times are those of Propagon alone, to the last digit of the other clock. Simulators in
Python (also with SimPy) and C++ have a client as well. Guides: [docs/cosim.md](docs/cosim.md),
[docs/cosim-ns3.md](docs/cosim-ns3.md) and [docs/cosim-omnetpp.md](docs/cosim-omnetpp.md), example:
[71](examples/71_cosimulation.py).

## Live digital twin (v6.0)

`propagon.twin` keeps a model of a real network in step with it. Vehicles move as they do in the street, every measurement
report makes the forecast better, and a cell that was turned, tilted or silent is noticed and corrected.

```python
from propagon.twin import LiveTwin, PracticeNetwork, SiteModel

site = SiteModel.from_scene(pg.city_grid(4, 4, seed=1))
site.add("cell", "mast-1", position=[0, 0, 32], azimuth_deg=30, downtilt_deg=8)
twin = LiveTwin(site, feeds=PracticeNetwork(site, phones=20, vehicles=6))   # or Replay("monday.jsonl"), Inbox(...)
twin.run(until=60, interval=2)
twin.events, twin.accuracy(1000)                      # what it noticed, how well it foresaw the last 1000 reports
twin.map(spacing=10).summary()                        # level, SINR and rate in the street
twin.what_if(dict(op="set", what="cell", id="mast-1", value=dict(downtilt_deg=2))).table()
```

```bash
propagon edit site.json                               # 3D scene editor in the browser, where a network can be connected too
propagon twin site.json --replay monday.jsonl         # the live view; --udp 5005 for a live feed, --practice 20 to try it
```

On a real campus (POWDER dataset), learning from the measurements brings the error from 8.3 to 5.9 dB. Guide:
[propagon.github.io/docs/live-twin](https://propagon.github.io/docs/live-twin/), example:
[examples/73_live_twin.py](examples/73_live_twin.py).

## Hardware in the loop (v7.0)

`propagon.hil` takes the channels out of the simulation: samples stream through them from one radio to another, or between
the gNB and the UE of an open 5G stack.

```python
import numpy as np
from propagon.hil import ChannelEmulator, FadingSource, LoopbackRadio, RfsimBridge, measure, test_model

e = ChannelEmulator(FadingSource("A", max_doppler=70, delay_spread=100e-9, n_rx=2), 30.72e6)
y = e.process(0.1 * np.ones((1, 30720), np.complex64))        # 1 ms in, 1 ms out; the next call goes on from there
e.speed                                                       # above 1 it keeps up with a radio

w = test_model("NR-FR1-TM3.1", bandwidth_mhz=20)              # a test signal of TS 38.141-1
w.save("tm31.wv")                                             # for a signal generator
print(measure(w.samples, w, loop=True))                       # EVM, frequency and clock error

RfsimBridge(e).start()                                        # OpenAirInterface's gNB and UE over this channel
```

Propagon's receivers, classical and trained, can decode the signals of a running stack and help it; `Chamber` tests a
phone in a ring of probe antennas (TS 38.151), and `Sounder` measures a channel through any radio. It ran with software
radios, OpenAirInterface and srsRAN, **not yet with a real radio**. Guide: [docs/hil.md](docs/hil.md), example:
[examples/75_hardware_in_the_loop.py](examples/75_hardware_in_the_loop.py).

## Full-wave solver (v7.1)

`propagon.fullwave` solves Maxwell's equations (method of moments) for antennas and for objects about
as large as the wavelength, and joins them to the ray tracer:

```python
from propagon import fullwave as fw
body, port = fw.dipole(0.047, radius=0.0002)                   # half a wavelength at 3 GHz
s = fw.Model(body, port).solve(3e9)
s.impedance(), s.efficiency()                                  # ohm, radiated over input power
tx = pg.Transmitter(position=(0, 0, 10), array=s.pattern_array())

post = fw.FullWaveObject(fw.cylinder(0.05, 0.5, 0.014), 3e9, position=(5, 0, 1.5))
paths = fw.trace_with_objects(rt, tx_pos, rx_pos, post, 3e9)   # the exact scattering of the post, shadow included
```

Spheres match the exact series within 0.1 dB, wire antennas the gain of NEC-2 within 0.01 dB, and the
radar cross section of a metal almond is 0.6 to 1.7 dB from published measurements, about as close as the
measurements are to each other (`tools/check_fullwave.py`, `docs/fullwave-benchmark.json`).
Example: `examples/80_full_wave.py`.

Walls that are not solid, windows with patterned coatings and large antenna panels repeat every few centimetres. One
period is solved by finite elements (v7.2) and becomes a material of the ray tracer:

```python
fw.wall_material("hollow-blocks", fw.hollow_blocks())          # or stud_wall, reinforced_wall, coated_window, ...
scene.add_mesh(vertices, faces, material="hollow-blocks")
rt = pg.RayTracer(scene, wall_model="slab", refraction=True)   # the extra directions of such a wall are paths too
fw.Cell((0.043, 0.043), 0.0017, 2.55, backing="metal")         # your own period: .box() .bar() .sheet() .port()
```

Checks: `tools/check_walls.py`, results in `docs/fullwave-walls-benchmark.json`.
Example: `examples/81_walls_with_an_inside.py`.

Antennas change when they stand on a car, an aircraft or a tower (v7.3). Metal bodies up to about 100,000 unknowns are
solved exactly with a fast solver (it needs SciPy, which `pip install propagon[fast]` brings), larger ones by physical
optics with waves from their edges. Round masts and columns of a scene bend the paths of the ray tracer around them as
creeping waves:

```python
alone = fw.Model(*fw.monopole(0.012, width=0.001), ground=True).solve(5.9e9)
on_car = fw.Installed(alone, fw.car_body(9.0), position=(-0.45, 0, 1.45))
tx = pg.Transmitter(position=(0, 0, 1.45), array=on_car.pattern_array())
scene.add_pillar("lamp post", (12, 3), radius=0.1, height=8)
pg.radar.rcs(mesh, 5.9e9, incident, edges=True)               # radar targets with their edges
```

Checks: `tools/check_platforms.py`, results in `docs/fullwave-platforms-benchmark.json`.
Example: `examples/82_cars_aircraft_and_masts.py`.

A chirp radar in the same scene (v7.4) sees every moving part of a body with its own speed: swinging legs, spokes,
motors and propellers. It records raw samples, so that any processing for a real radar works on them:

```python
from propagon import movers, radarscene
radar = radarscene.Radar.automotive(position=(0, 0, 0.7))      # 77 GHz, 3 x 4 antennas
walker = movers.pedestrian(speed=1.4, position=(12, 1, 0), heading=180)      # also cyclist, car, multirotor, your own parts
data = radar.record(walker, duration=1.0, tracer=rt)           # echoes over the ground and the walls included
data.range_doppler(frame=5); data.spectrogram(); data.detections(frame=5)
radarscene.radar_cross_section(walker, fc=77e9, azimuth_deg=[0, 90])
```

In nine recorded walks at 60 GHz the fastest foot moves 2.32 times as fast as the body, simulated 2.31 times.
Checks: `tools/check_radarscene.py`, results in `docs/fullwave-radar-benchmark.json`.
Example: `examples/83_radar_sees_people_and_wheels.py`.

Leaves, branches, raindrops and fog fill a part of the scene (v7.5). Paths lose power on their way through them, and
the scattered part comes back as paths of its own, which is most of what arrives behind a tree at 28 GHz:

```python
scene.add_tree((20, 0), height=9, width=5, medium="oak", wind=5.0)          # or "conifer", "london plane, out of leaf", ...
scene.add_forest([[40, -30], [90, -30], [90, 30], [40, 30]], height=14, medium="conifer")
scene.set_weather(rain=25, fog=0.1, gases=True)                # mm/h, g/m3, oxygen and water vapour
paths = pg.RayTracer(scene).trace(tx_pos, rx_pos, 28e9)        # kind 10: scattered by leaves, branches and drops
pg.volumes.oak().optics(28e9).loss_db()                        # dB per metre
```

Over 34 rain events of a measured 38 GHz link the loss computed from the counted drops follows the recorded one with a
median correlation of 0.90. Checks: `tools/check_volumes.py`, results in `docs/fullwave-volumes-benchmark.json`.
Example: `examples/84_trees_rain_and_forests.py`.

Walls, edges and antennas change with the frequency (v7.6). One search gives every path over a whole band:

```python
paths = rt.trace_band(tx_pos, rx_pos, (57e9, 66e9))            # as many frequencies as the amplitudes need
paths.response(freqs, tx_array=array)                          # beams that turn with the frequency included
t, h = paths.impulse_response()                                # what a channel sounder of this band records
channels = paths.to_channel(tx_array=array)                    # several copies per path where one is not enough
horn = pg.BandAntenna.over((3.1e9, 10.6e9), lambda f: model.solve(f).pattern_array())
```

In a street at 57 to 66 GHz one amplitude per path misses 12 to 30 % of the channel, the copies 0.5 to 2 %.
Checks: `tools/check_band.py`, results in `docs/fullwave-band-benchmark.json`.
Example: `examples/85_one_trace_for_a_whole_band.py`.

People block links, and they carry antennas (v7.7). They stand or walk through a scene like any other object:

```python
anna = scene.add_person("anna", position=(4, 1.5), heading=90, speed=1.4)
rt.trace_series(tx_pos, rx_pos, 28e9, times)                   # paths blocked, bent around her and reflected, step by step
phone, watch = anna.hold("browse"), anna.wear("left wrist")    # or "call"; 26 places from the forehead to the feet
rt.trace(tx_pos, [phone, watch], 5.8e9)                        # antennas that move and turn with the arm
rt.trace_series(watch, anna.wear("belly"), 2.45e9, times)      # over the skin from the wrist to the belt
```

Behind a person the field is 1.2 to 2.4 dB (rms) from an exact solution of the same body. Between two antennas that stand
up on the skin and see each other it is 0.3 to 2.4 dB from exact solutions, behind a chest or trunk 2.2 to 2.7 dB, behind arms
and legs 2.4 to 7.4 dB.
Checks: `tools/check_people.py`, results in `docs/fullwave-people-benchmark.json`.
Example: `examples/86_people_and_worn_antennas.py`.

Radio on the Moon and Mars, and over any hills (v8.0). Height maps come straight from NASA's and the USGS's public
archives, and one path carries the whole wave over them: around crests, off slopes and over the horizon:

```python
from propagon import planets as pp
terrain = pp.fetch_heights("moon", -89.45, -137.3, 8000, spacing=5)      # 8 x 8 km at the south pole, or "mars", ...
hills = pp.fetch_heights("mars", 4.5, 135.62, 4000, source="mars-20m")   # the mean of eight public 20 m maps, found for this place
scene = pg.Scene(); terrain.add_to(scene, mesh=False)                    # with the soil of the place
rt = pg.RayTracer(scene, terrain_waves=True)                             # kind 11: over the hills; buildings and people as before
rt.trace(tx_pos, rx_pos, 2.4e9); rt.coverage(tx_pos, x, y, 1.5, 2.4e9)   # links and maps
pg.orbit.lunar_relays()                                                  # satellites that rise and set, body="moon"
pp.skyline("moon", -89.67, 129.78, height=5)                             # hills around a place, by direction in degrees
fit = pp.locate_on_map("mars", 19.1, 326.75, "my_map.tif")               # where a place lies on a fine map that is shifted sideways
pp.skyline("mars", 19.1, 326.75, source=[("my_map.tif", fit.lat, fit.lon), None])      # this map close by, the public ones beyond it
pp.antenna_temperature(2.4e9); pp.mars_air(); pp.mars_dust(8.5, 4.1)     # noise, air and dust storms
pp.lunar_soil(26, rock=18.0).wire_field(4e6, 51.0, 0.05, points)         # antennas that lie on layered ground
pg.fullwave.TerrainWave(x, z, 450e6, height=10, ground=soil).loss_db(d, 1.5)   # one profile, without a scene
```

Over hills with slopes up to 36 degrees the field is within 0.02 dB (rms) of the exact one, and behind the horizon of balls within
0.2 dB, down to 60 dB below free space. On steep slices of the Moon it is right to 0.4 dB at 60 to 80 dB and to 1 dB at 80 to 90 dB
below free space, behind smooth balls to 2 dB at 70 to 80 dB and to 5 dB at 80 to 90 dB. Where hidden places lose less than 60 dB
beyond free space, the usual formula of ITU-R P.526 gives 5 dB less loss at the lunar south pole, 4 dB less in the Apollo 17 valley
and 1 dB less in Gale crater (medians at 2.4 GHz around nine masts each; single masts lie between 10 dB less and 3 dB more).
Points every 5 to 10 m are enough for the height map. The solver compiles with
`pip install propagon[fast]`: 4 km then take 0.2 to 0.4 s and a map of 10,000 places 26 s on 4 cores (15 s with
`terrain_waves=dict(detail=0.2)`, which is good to 60 dB below free space), without it 4 km take 3 to 9 s.
Checks: `tools/check_planets.py`, results in `docs/fullwave-planets-benchmark.json`.
Example: `examples/87_moon_and_mars.py`.

On Mars the height map decides how good the result is. At twelve places with a 1 m map, `tools/check_mars_maps.py` compares the loss of links up to 2 km
(up to 60 dB below free space) with the one that the 1 m map gives. Error (rms, median of the places; results in `docs/mars-maps.json`):

| height map | 450 MHz | 2.4 GHz |
|---|---|---|
| 1 m map (HiRISE), read every 20 m | 0.6 dB | 1.8 dB |
| mean of eight 20 m maps (Context Camera), `source="mars-20m"` | 4 dB | 7 dB |
| the best single one of them | 6 dB | 13 dB |
| global maps, as the functions choose them | 8 dB | 17 dB |

At 2.4 GHz `source="mars-20m"` is better than the global maps at each of these places, on plains (6 instead of 7.5 dB) and among hills (10 instead of 18 dB).
A single 20 m map has a noise of 2 to 4 m, which looks like small hills, and lies some 100 m beside its true place. `propagon.picture_maps` finds the maps of a
place among 126,618 public ones, moves them on top of each other, takes the mean and removes what noise is left. That takes 10 to 30 s, then the result
stays on the disk. Two or three maps do as well as eight, a single one is 1 to 2 dB worse. These maps cover 21 % of Mars, mostly places that missions have
looked at closely; elsewhere the function says so, and the global maps remain.
The global 200 m map of Mars shows hills that do not exist on 13 % of the planet, as in Gusev crater; the functions leave these areas out and
read the 463 m map of the laser altimeter there.

Where no fine map exists a radio seems to reach too far, because the global maps show no hills narrower than about 1.5 km. `propagon.small_hills` adds
typical ones, drawn by chance:

```python
from propagon.small_hills import add_small_hills
from propagon.surface import ground_lines
maps = [add_small_hills("mars", 4.5, 135.62, 5000, seed) for seed in range(12)]                     # 5 km wide; source="mars-20m" fills up the 20 m maps
loss = [ground_lines("mars", 4.5, 135.62, 433e6, length=2400, source=m).loss_db for m in maps]      # the middle is the estimate, the range its uncertainty
```

Mean of 225 places with a 1 m map, on lines of 2 km from a mast of 10 m to antennas of 1.5 m (loss below free space, counted up to 60 dB):

| | sees the mast | loss at 450 MHz | loss at 2.4 GHz | loses less than 20 dB at 2.4 GHz |
|---|---|---|---|---|
| 1 m map (HiRISE) | 54 % | 18.3 dB | 18.3 dB | 63 % |
| global map | 77 % | 13.2 dB | 8.8 dB | 80 % |
| global map with typical small hills | 54 % | 18.5 dB | 18.5 dB | 63 % |

How high the waves from 2 km down to 22 m are was measured at these places. It follows from the larger hills around, which the global maps do show. Beyond 30 degrees
of latitude the small hills are lower, near the poles less than half as high: a young mantle with much ice has smoothed the ground there (Kreslavsky and Head,
J. Geophys. Res. 105, 26695, 2000). 1,659 other places with a 20 m map, up to 60 degrees north and south, agree with both. For this comparison the hills of a place
came from the other half of the places, and only what is in view was used to set their strength, not the losses. Drawn hills are right on average, not at one place:
there the mean loss at 2.4 GHz is still off by 11 dB (rms; 15 dB without them), and the truth lies in the range of twelve drawings at 73 % of the places. In groups
from flat to rough land and from the equator to the poles the share of the ground in view is right within 7 points. The mean of the 20 m maps has the full height of
hills wider than 500 m, 80 % of it at 300 m and 26 % at 100 m. On it links lose 16.6 dB where the 1 m maps say 18.9 dB, with small hills on top 19.4 dB (2.4 GHz,
166 places).
Checks: `tools/make_small_hills.py`, results in `docs/small-hills.json`. Example: `examples/101_mars_without_a_fine_map.py`.

For whole networks there are channel models with names, `"Mars-plains"`, `"Mars-hills"` and `"Moon-pole"`. They work like `"UMa"`: in `Simulation`, in coverage
maps (`method="3gpp"`), in networks and in studies.

```python
from propagon.scenarios.worlds import name_for
from propagon.system import Network, link_budget

name = name_for("mars", 18.44, 77.45)                       # Jezero crater: "Mars-hills", from the map of the whole planet
net = Network.hexagonal(isd=2000, scenario=name, h_bs=10, fc=2.4e9)
links = link_budget(net, net.drop_ues(per_cell=50))
```

Nobody has measured such links yet, hence these are statistics of computed ones: waves over hills and echoes along 1,800 lines of 5 km on the 1 m maps of
Mars (225 places) and 1,616 lines on the 5 m maps around the south pole of the Moon (176 places). They hold for 0.15 to 5.8 GHz, masts of 2 to 30 m, users at
0.5 to 5 m and distances up to 5 km. A mast of 10 m is in view of half of the ground at 0.9 km among the hills of Mars, at 1 km near the lunar south pole and
at 1.7 km on the plains of Mars. The share of places that lose less than 10, 20, 30, 40 or 50 dB beyond free space is right within 4 points (rms) on Mars and
6 points on the Moon, also at places that were not used for the formulas.

Who stands in a hollow is hidden from several masts at once, which networks take into account. With three masts of 10 m, 1.5 km apart, on the 1 m maps, 78 % of
the ground among hills loses less than 110 dB to the best mast at 2.4 GHz (formulas 78 %) and 83 % less than 120 dB (85 %). On plains the formulas promise too
much: 85 % (92 %) and 90 % (97 %). The models say what is typical. For one place use its height map, and the small hills above where that map is coarse.
Numbers: `docs/world-ground.json`, programs: `tools/world_ground/`. Example: `examples/102_network_on_mars_and_the_moon.py`.

The maps of the Moon are better (`tools/check_moon_maps.py`, `docs/moon-maps.json`). Against the 1 m map of Haworth crater near the south pole the error is
3 dB at 450 MHz and 4 dB at 2.4 GHz with the 5 m laser map, and 4 and 5.5 dB with the 118 m map, which the functions read between 60 and 87 degrees south. In the
valley of Apollo 17 it is 7 and 11 dB with the 59 m map.

Links from Mars and the Moon to the Earth, and what the Sun does to them. `propagon.deepspace` knows where the planets, the
ground stations and the hills around 24 places are; `propagon.spaceweather` holds the Sun and the ionospheres:

```python
from propagon import deepspace as ds, spaceweather as sw
ds.conjunctions("2027-01-01", "2032-01-01")                              # when the Sun stands between the Earth and Mars
link = ds.Link("mars", fc=8.42e9, power_w=100, tx_gain_dbi=46.7, station="34 m")
link.budget("2028-01-15")["data_rate"]; ds.remedies(link, "2028-03-19")  # bit/s, and what helps on a bad day
ds.sky("moon", -89.45, -137.3, times, skyline=hills)                     # Earth and Sun over a place
ds.mars_orbiters("stationary")                                           # relays, as an orbit.Constellation
ds.Link("moon", power_w=5, tx_gain_dbi=30, site="any", weather=0.95, place=(-89.45, -137.3))    # stations that turn with the Earth, weather as measured
ds.Uplink("mars", station="70 m", rx_gain_dbi=20).budget("2027-02-19")   # commands from the Earth
ds.RelayLink(radio=ds.ELECTRA).per_day(ds.mars_orbiters(), -4.59, 137.44)     # bits per day through the relays that pass
sw.mars_ionosphere(zenith_angle=30, storm=1.0).loss_db(5e6)              # day, night, solar storm; delay, hops of short waves
sw.sun_noise(2.4e9, 3, flux=1e6); sw.scintillation(8.42e9, 2.0)          # bursts, flicker near the Sun
sw.conjunction_fading(8.42e9, 2.0, seconds=60)                           # the flickering signal itself
sw.mars_rotation(20e6, -54, 175); sw.mars_ionosphere(30).flicker(401e6, 10)      # magnetic rock turns the wave, clouds of electrons make it flicker
ds.clock_rate("mars", "2027-02-19")                                      # microseconds a day that a clock there gains
ds.navigation(18.56, 61.81, times, gain_dbi=15)["share"]                 # GPS and Galileo on the Moon: part of the time with 1, 2, 3, 4 satellites
ds.landing("Perseverance").silence(401.6e6)                              # seconds in which the hot gas around a lander stops its radio
laser.LaserLink("mars", telescope="hale").budget("2027-02-19T08:00")     # light instead of radio: photons, bit/s, clouds in .day(), from propagon import laser
lunanet.position(-89.45, 221.56, range(0, 108000, 60))["vertical"]       # the Moon's own satellite navigation: error of the height in m, from propagon import lunanet
pp.shielding_db(30e6, 3)                                                 # dB that the Moon takes from the noise of the Earth, 3 degrees behind its edge
```

Seen from the Earth, Mars and the Moon are within 0.05 and 0.02 degrees of JPL's DE440. The received levels of MarCO, Mars Global Surveyor and
Mars Odyssey agree within 0.3 dB with JPL's link tables. The noise of the Moon in a 34 m dish is within 1 % at 8.4 and 32 GHz and 7 % at 2.3 GHz of
JPL's measurements, with which the side lobes of the dish were set (`tools/check_missions.py`, results in `docs/mars-moon-missions.json`). NASA's receiver on
the Moon followed 1.7 GPS and Galileo satellites on average on three days in March 2025, and 1.8 are expected. On the way down through the air of Mars the signals of
four landers went and came back within 7 seconds of the computed times. The absorption by solar storms
is known only within a factor of about 4, and at 400 MHz it depends on how deep the particles reach. Laser links come out 1.4 to 2.1 dB weaker than those that NASA
had with the Hale telescope from up to 400 million km away. For the navigation satellites of the Moon three studies by others give the same shares of time with four
in view, most of them within one percentage point; nobody has measured with them yet. Near the Sun the reserve against fading comes from a decoder for the turbo code
of Mars orbiters. It repeats JPL's own simulation of lost blocks within 2 percentage points on average and 6 at most (`tools/make_fade_table.py --check`). The data
rates there are upper limits for a receiver that never loses the phase; `proven` in the result of `budget` marks the days on which the receivers of real missions
kept it. The rate of a strong link fits into its band: a mission near the Moon gets 10 MHz at 8.5 GHz (`bandwidth`). The flicker in the ionosphere of Mars is theory that nobody has measured there, and the map of its magnetic rock shows
nothing smaller than 160 km. Not modelled: radio noise of charged dust, damage to electronics. Checks: `tools/check_deepspace.py`. Example: `examples/93_mars_and_moon_links.py`.

On the ground: `ds.contact` counts the minutes per day in which a relay stands above the hills, `ds.RelayLink` gives the rate between ground
and orbit, `propagon.surface.ground_lines` the loss over many lines of real terrain, `propagon.surface.echoes` what all the other hills in sight throw back, with its delays,
and `propagon.itu.p2170` the ITU model for the Moon.

Under the ground. `propagon.underground` covers tunnels, mines and lava tubes of any shape, and radio through soil and rock:

```python
from propagon import underground as ug
bored = ug.circle(5.6, floor=0.9)                                        # a metro tunnel with a track bed
line = ug.Line([ug.Piece(300, bored), ug.Piece(200, bored, radius=250),  # a bend, then a train
                ug.Piece(120, bored, boxes=[ug.Box(0, 2.8, 3.6)]), ug.Piece(400, bored)])
f = line.solve(900e6, tx=(1.9, 3.0))
f.loss(700, 0.5, 1.5); f.delay_spread(700, 0.5, 1.5)                     # dB between antennas without gain; seconds
f.reach(100, 0.5, 1.5)                                                   # metres until a radio that can lose 100 dB fails
ug.place("mars-lava-tube").line()                                        # one of 19 ready-made places
field = ug.Earth([(ug.soil(0.2, "loam"), None)])                         # a sensor 40 cm deep in moist soil
field.loss(868e6, (0, 0, -0.4), [(30, 0, 3)])
rock = ug.Earth([(ug.ohmic(10, 0.001), None)])                           # permittivity, conductivity in S/m
ug.call(rock, ug.Loop((0, 0, 0), 20, 5), (0, 0, -700), power=100).best   # Hz, for a call through 700 m of it
```

Along 2.5 km of a road tunnel in France at 900 MHz, the loss per kilometre is 9.4 dB computed and 9.5 dB measured, and the four deepest
fades are 1 to 12 m from the measured ones; at 2.1 GHz it is 3.4 dB against 0.5. What uneven walls scatter is followed as well, if you
give the size of the bumps (`ug.Rough(height, length)`): it lights up side tunnels and arrives late (`f.mean_loss`, `f.delay_spread`;
`f.loss` is the guided wave alone). In a mine in Slovenia whose walls were scanned by laser, the delay spread up to 30 m from the antenna
is 1.3 to 2.1 ns computed and 1.1 to 2.2 measured. Around a corner in a dam and in a coal mine the loss is off by 5 to 9 dB (rms) with
nothing fitted to it, in a small mine full of cables and rails by 15 dB. In an iron mine in Sweden (2 to 4 ns computed, 2 to 12 measured) and
in a tunnel full of metal pipes and doors our delay spread is too short. Radios 15 and 30 cm deep in four fields in Tasmania (433 MHz,
3 to 200 m): the fall with distance fits within 2 dB, but 15 cm more soil cost 12 to 18 dB where we compute 2 to 8, and from field to
field the level is off by 9 dB (rms). Not covered: waves that come back from bends and trains, metal walls, pipes and cables, crossings
of tunnels with round roofs. Not compared with measurements yet: calls through rock.
Checks: `tools/check_underground.py`, table in `docs/model.md`. Example: `examples/97_underground.py`.

Under water and over the sea. `propagon.ocean` links submarines, ships, underwater vehicles, divers, sensors and the coast by sound,
light, magnetic fields and radio, with measured depths and measured water of 28 places:

```python
from propagon import ocean
place = ocean.place("gibraltar"); sea = place.sound(wind=6)               # or ocean.Sea(water, depth, bottom, wind) of your own
paths = sea.paths(source=60, receiver=20, distance=3000)                 # every path of the sound: delay, strength, echoes
paths.loss_db(10e3); paths.play(signal, rate, source_velocity=(2, 0))    # your own signal through moving waves, from a moving ship
ocean.SoundLink(paths, power=1.0, wind=6).capacity((1e3, 200e3))         # bit/s against the noise of waves and ships
ocean.HoppingModem().send(b"All well.")                                  # a modem that gets text through, and .receive
ocean.LowFrequency(sea, fc=100, source=30).loss_db(distances, depths)    # whole waves where the water is shallow for rays
ocean.LightLink("harbour", (3, 6, 10)).loss_db(6)                        # light, photon by photon
place.radio(depth=10).transfer_db(1e4, coil, coil, a, b)                 # coils and electrodes in sea, seabed and air
ocean.listen_below(ocean.long_wave(20e3, 4e6, 3e5), 20e3, depths)        # a station on land heard by a submarine
ocean.listen_below(ocean.deep_wave(76, 4e6), 76, depths, bandwidth=1, length=300)   # 76 Hz: deeper than 100 m, some bits per minute
ocean.SeaRadio(10e9, height=15, wind=8, air=12.0).loss_db(60e3, 10)      # radio past the horizon, .on_ship(...) that rolls
place.ways(source=60, receiver=20, distance=[10, 1000])                  # bit/s of every way side by side
```

Checked against theory (exact modes, image sources, closed forms), other programs (KRAKEN, RAM, LWPC, two published simulations) and
measurements: coils on the seabed off Gran Canaria within 2.1 dB (rms, 2 to 5 m), radio to a ship in the Yellow Sea within 7.7 and 8.5 dB on two
days with nothing tuned. Of the sound, only the spread of the echoes could be compared with a measurement (off Cartagena: 2.3 against 2.4 ms on
average). Very low frequencies agree with the US Navy's program within 1 dB by day, but only within 6 dB at night, probably because the magnetic field of the
Earth is not in it. At 76 Hz, the computed field of the US Navy's former station in Wisconsin is 1.4 dB (rms) from the measured one, 1,600 to
11,500 km away at night, with nothing tuned. Data rates of sound and coils are Shannon's limits; real modems stay well below. Not modelled: ice, shear waves in the
low-frequency solver, sound that bends sideways, turbulence in light, ships and cranes in the way, breaking waves.
Checks: `tools/check_ocean.py`, results in `docs/ocean-benchmark.json`. Example: `examples/98_under_and_over_the_sea.py`.

Farm land (v9.2). Height maps show no trees, hedges and houses. `LandWave` takes them along, from your own list or from an
open map of tree heights:

```python
trees = pg.terrain.fetch_tree_heights(lat, lon)                          # metres, at places along the link, anywhere on Earth
cover = fw.cover_from_heights(s, trees) + [fw.Cover(3500, 3515, 7.0, "house")]
fw.LandWave(x, z, 868e6, height=10, radius=8.5e6, cover=cover).loss_db(d, 1.5)    # dB beyond free space (fw = pg.fullwave)
```

Two measured drives over farm land, with nothing adjusted to them: on 10 km of road in Denmark the loss was 9.4 dB too low over
bare ground, 1.5 dB too low with trees and 2.5 dB too high with trees and houses. On the roads of a farm in North Carolina it was
8.2, 2.4 and 1.4 dB too low, if the receivers stood 10 m high (their height is not published). Only the average gets better: single places still
differ by 6 to 8 dB. Checks: `tools/check_landcover.py`. Example: `examples/88_farm_land.py`.

## Setup files, command line and ns-3 export (2.0, module 8)

```bash
propagon example > setup.toml        # model, scene, transmitters, receivers, outputs
propagon run setup.toml --format json --format ns3-qd
```

```python
res = pg.run_config("setup.toml")                     # or a dict; same file + seed = same results
pg.export_ns3_qd(paths, "ns3", scenario="street")      # traces for the ns-3 QdChannelModel
pg.export_ns3_qd(channels, "ns3", scenario="umi")      # 3GPP drops (omni arrays) too
```

## Ready-made studies

```bash
propagon study list                          # eight common questions
propagon study run sites                     # where should I put base stations? about 5 s
propagon study new band                      # writes band.toml with every setting explained
propagon study run band.toml --quick         # a first look; leave out --quick for the real answer
```

Each run writes a folder with `report.html` (the answer, charts, what it assumes and what it does not tell you), the
numbers as CSV and JSON, and the setup that repeats it. In Python: `propagon.studies.run("band")`. How each study works
and how to add your own: [docs/studies.md](docs/studies.md).

## A channel model of your own

```bash
propagon model new "My town"                 # writes my_town.py, a complete model to change
propagon model check my_town.py              # tries it and says what is wrong
propagon study run spacing --models my_town.py --set "channel_model=My town"
```

Formulas or measured statistics become a scenario with a name that works like `"UMa"` everywhere, and a program that
computes paths can take the place of the ray tracer: [docs/own-models.md](docs/own-models.md).

## IMT-2030 evaluation toolkit (v9.0)

IMT-2030 is the ITU's name for 6G. In December 2026 the ITU-R published what a 6G radio technology must reach (Report
M.2576), how it is tested (M.2577) and the forms of a submission (M.2578). `propagon.imt2030` runs that evaluation for a
technology you describe, compares every result with its requirement and writes a report that others can repeat.

```python
from propagon.imt2030 import Candidate, Evaluation, nr_reference, plan, report

nr_reference().save("mine.json")                       # 5G NR as the start, edit the file
ev = Evaluation(Candidate.load("mine.json"), evaluator="My group")
ev.run(plan("quick"))                                  # or "calculated" (seconds), "full" (hours)
print(ev.table())                                      # required, result, met or not
ev.save("evaluation.json")                             # inputs, seeds, versions, checksum
report(ev, "evaluation.html")
```

```bash
propagon imt2030 run --candidate mine.json --plan full --out evaluation.json
propagon imt2030 verify evaluation.json                # somebody else runs it again
propagon imt2030 fill evaluation.json R-REP-M.2578-2026-MSW-E.docx --out submission.docx
```

No 6G radio interface is specified yet, so the technology that comes with the package is 5G NR, as a reference. Guide with
its full results: [docs/imt2030.md](docs/imt2030.md), example:
[examples/90_imt2030_evaluation.py](examples/90_imt2030_evaluation.py).

## Propagon Link: link-level simulator (Link 3.0)
`propagon.link` turns Propagon channels into bit and block error rates. It has its own version
line (`propagon.link.__version__`, changelog in [docs/link-changelog.md](docs/link-changelog.md)).
Module 1 covers NR modulation and OFDM: numerologies and CP lengths of TS 38.211, N_RB of
TS 38.104, pi/2-BPSK to 1024QAM with exact or max-log LLRs, OFDM with WOLA windowing, any
Propagon channel per resource element or sample by sample (Doppler, ISI), ZF/MMSE equalisers
and exact AWGN/Rayleigh BER curves. Module 2 adds NR channel coding (TS 38.212): CRCs, LDPC
with layered BP / min-sum decoding and rate matching, polar codes with CA-SCL decoding, the DCI
and UCI chains and small block codes, MCS and TBS (TS 38.214) and the DL-SCH chain with HARQ.
Module 3 adds the reference signals of TS 38.211 (Gold and low-PAPR sequences, scrambling,
DM-RS of both types, PT-RS, all CSI-RS rows, SRS with hopping) and slot grids with their
overhead and TBS. Module 4 adds receivers: channel and noise estimation from the DM-RS (least
squares, LMMSE with the measured delay profile) and soft MIMO detection (ZF, MMSE, K-best, ML)
for coded links with up to four layers. Module 5 validates the whole chain against the PUSCH
performance requirements of TS 38.104: every FR1 PUSCH reference channel of Annex A is
recomputed and the HARQ throughput over the Annex G fading channels is compared with the
required SNRs: all 94 requirements of seven tables are met, with 1.7 to 4.2 dB margin.
Link 1.1, the first Link 2.0 module, adds MIMO precoding (TS 38.214 clause 5.2.2.2): the
Type I single-panel, Type II and enhanced Type II codebooks with wideband or subband PMI and
rank selection, SVD/ZF/RZF reference precoders, PRB bundling, CSI ageing and closed-loop coded
links with up to eight layers on two codewords. Link 1.2 adds beam management: the SS/PBCH
block with its BCH (TS 38.211, 38.212, 38.331), the candidate positions of TS 38.213, cell
search with detection rates, SSB and CSI-RS beam sweeps (P1, P2, P3) with L1-RSRP reports
(TS 38.214, 38.133), hybrid beamforming (OMP, swept beams, sub-connected arrays, quantised
phase shifters) and near-field beam focusing with the polar-domain codebook. Link 1.3 adds
link adaptation and HARQ: the CQI tables and CSI reference resource of TS 38.214, AWGN
reference curves of every MCS and CQI entry, MIESM, CSI reports with rank, PMI and wideband
and sub-band CQI, MCS selection with an outer loop, HARQ with chase or incremental-redundancy
combining and a slot-by-slot closed loop with delayed CSI over any Propagon channel. Link 1.4
adds hardware impairments: the phase noise models of TR 38.803 and TR 38.808, the four PA
models of TR 38.803 with digital predistortion, IQ imbalance, LO leakage, ADC/DAC resolution,
frequency, clock and timing errors; EVM and ACLR measured as TS 38.104 defines them, and coded
links through the whole front end with PT-RS phase tracking. Link 2.0.0 completes Link 2.0 with
the link-to-system abstraction: MIESM, EESM, capacity and linear effective-SINR mappings, a
block error model per code block that follows the TS 38.212 rate matching to every resource
element, fitted to Propagon Link's own decoder on AWGN and calibrated on 70,500 TDL drops, any
allocation from 1 to 273 PRBs, HARQ with chase combining and incremental redundancy (a
protograph EXIT analysis of the LDPC base graph), each checked against the decoder, and
Propagon System's link abstraction interface. Link 2.1, the first module of Link 3.0 (the 6G
physical layer), adds 6G waveforms: CP-OFDM, DFT-s-OFDM and zero-tail DFT-s-OFDM, OTFS, AFDM
and OCDM on any Propagon channel with the exact effective channel of each frame, LMMSE,
one-tap and MMSE-FDE detection, embedded delay-Doppler pilots with a path estimator, PAPR, and
coded comparisons on high-mobility and sub-THz channels with phase noise. Link 2.2 adds sensing
waveforms: every frame doubles as a monostatic radar signal, with point targets or TR 38.901
ISAC channels as echoes, matched, periodic and reciprocal (OFDM radar) range-Doppler
processing, static clutter removal, ordered-statistic CFAR, maximum-likelihood range, velocity
and angle estimates that reach the Cramer-Rao bound of the same frame, and the exact ranging
sidelobes of random data for any waveform and constellation. Link 2.3 adds neural receivers:
fully convolutional residual networks over the slot that replace channel estimation,
equalisation and demapping, trained in NumPy on random TDL slots (and running in the browser),
with a second stage on their own soft decisions; on a channel model they never saw they match
LMMSE on slow channels and keep decoding at 120 to 500 km/h where LMMSE with the same DM-RS
stalls. Link 3.0.0 completes Link 3.0 with RIS and satellite links: the PUSCH requirements of a
satellite access node in TS 38.108 (PUSCH with HARQ, repetition type A over two slots and DM-RS
bundling over four or eight, on the NTN fading channels; all 32 met), joint estimation over a
bundle with the residual frequency offset estimated from the DM-RS, the service link along a
pass with the UE's Doppler and timing pre-compensation, HARQ over long round trips; and the
wideband channel through a reconfigurable intelligent surface with its configuration in
continuous or b-bit phases, cascaded-channel training and estimation, beam sweeps, and the
surface reconfigured in the loop while the user moves. Link 3.5 adds the other waveforms (FBMC,
UFMC, filtered OFDM, GFDM, WOLA), NOMA, SCMA and rate-splitting multiple access, and carriers beyond
NR's sizes and subcarrier spacings.

```python
from propagon import cdl
from propagon import link as L
c = L.Carrier(bandwidth_mhz=100, scs_khz=30)                    # 273 RB
r = L.run_uncoded(c, "256qam", [20, 25, 30], domain="time")     # BER, EVM vs Es/N0
r = L.run_coded(L.Carrier(bandwidth_mhz=20, scs_khz=30), 15, "qam64", [6, 8, 10])  # BLER, Mbit/s
tdl = cdl.TDL.from_3gpp("C", delay_spread=300e-9)
pdsch = L.SharedChannel(ports=(0, 1), start_symbol=2)          # 2 layers with their DM-RS
r = L.run_coded(c, 11, "qam64", [6, 8], pdsch=pdsch, estimator="lmmse", detector="kbest",
                channel_factory=lambda rng: tdl.channel(fc=3.5e9, times=L.channel_times(c),
                                                        n_rx=2, n_tx=2, rng=rng))
v = L.validate(L.pusch_requirements("8.2.1.2-1")[0], n_tb=150)   # TS 38.104 PUSCH requirement
print(v.simulated_snr_db, v.margin_db, v.passed)
from propagon import AntennaArray
gnb = AntennaArray(rows=2, cols=4, polarization="X")             # 16 CSI-RS ports, N1 = 4, N2 = 2
ue = AntennaArray(rows=1, cols=2, polarization="X")
csi = L.CSIConfig(codebook="etype2", subband_size=16, delay=2,    # PMI measured 2 slots earlier
                  port_order=tuple(L.port_order(gnb).tolist()))
cdlc = cdl.CDL.from_3gpp("C", delay_spread=300e-9)
r = L.run_coded(c, 20, "qam64", [10], pdsch=pdsch, csi=csi, estimator="lmmse",
                channel_factory=lambda rng: cdlc.channel(3.5e9, tx_array=gnb, rx_array=ue, rng=rng,
                                                         times=L.channel_times(c, 3)))
st = L.run_cell_search((-6, -3, 0), trials=100, channel=cdl.TDL.from_3gpp("C", 300e-9), n_rx=2)
panel, handset = AntennaArray(rows=8, cols=8, element="3gpp"), AntennaArray(rows=1, cols=4)
ssb = L.grid_beams(panel, 28e9, 8, 2, (-60, 60), (90, 120), active=(4, 4))   # 16 wide SSB beams
csi = L.grid_beams(panel, 28e9, 32, 8, (-60, 60), (80, 130))                 # 256 narrow beams
r = L.beam_management(cdl.CDL.from_3gpp("C").channel(28e9, tx_array=panel, rx_array=handset, rng=1),
                      ssb, csi, L.grid_beams(handset, 28e9, 8), snr_db=-10)
print(r.gain_db, r.report.rsrp_dbm)                              # P1, P2, P3 vs exhaustive search
```
See [docs/link.md](docs/link.md), [docs/link-validation.json](docs/link-validation.json) and
`examples/link/`.

## Versioning and API stability

From 1.0.0 Propagon follows semantic versioning. 2.0.0 marks the completed 2.0 roadmap and removes nothing: 1.x code runs unchanged. The public API is every name exported
from the top-level `propagon` package and the documented functions of its submodules
(`ntn`, `isac`, `ris`, `xlmimo`, `absorption`, `backend`, `calibration`). Within a major version
these keep their signatures and meaning; new options are added as keyword arguments with
backwards-compatible defaults. Fixes that change numbers (for example a corrected spec
table) are listed in the changelog. Names starting with an underscore are internal.

## Contributing and questions

Questions and ideas go in [Discussions](https://github.com/propagon/propagon/discussions); bugs go in [issues](https://github.com/propagon/propagon/issues/new?template=bug.yml). How to set up a development copy, run the tests and open a pull request is in [CONTRIBUTING.md](CONTRIBUTING.md). The scenario and antenna library is at <https://propagon.github.io/docs/library/>.

## Citing

If you use Propagon or the Atlas scenario library in your work, please cite it: BibTeX and plain-text references are at <https://propagon.github.io/docs/cite/>.

## License

Apache-2.0. © 2026 JuliaSpace LLC.
