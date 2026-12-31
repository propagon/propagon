# Propagon System changelog

Propagon System has its own version line; it ships inside the `propagon` package
(`propagon.system.__version__`).

## Unreleased
- Parts of the draft 6G radio study TR 38.760-1 V1.0.0: `study6g` (base station antennas), `PowerModel(ref_set=4)`,
  `category=2.1` and `partial_sleep`, `XRTraffic("gaming")` and `XRTraffic("UL-video")`, drone sensing with `scenario="SMa"`.
- `SystemSimulation` (uplink) and `DuplexSimulation`: the repeated and new blocks of a user in one slot share its maximum power,
  and it gets no new block when the repeated one already uses that power. The 5 % user loses about 20 %; the cell throughput stays about the same.
- `SystemSimulation`, `DuplexSimulation` and `NetworkChannel` refuse cells with different carriers or bandwidths.
- AI beam management: new results with the corrected transmit beams of `beam_dataset`, 15 of 16 values in the companies' range.
- Full duplex and dynamic TDD: the evaluation of `examples/system/08_duplex.py` computed again with the uplink power corrected. 65 of
  the 72 values lie in the companies' range (66 before): the mean uplink gain of SBFD Alt 2 at the high load, +138 %, is just above it.

## System 3.2.1 - half the memory for large arrays
- `SystemSimulation` no longer holds two copies of the channels while it sorts them, and frees the channels of a
  finished drop at once. A reference cycle kept them until Python's garbage collector ran. A dense urban network with
  128 chains needs 5 GB instead of more than 10. The results are the same bit by bit.
- `resolve_scenario("InF-SH-300x150")`: the factory hall of TR 38.901 Table 7.8-7 (300 m x 150 m x 10 m).
- The IMT-2030 evaluation by the published ITU-R reports is the new package `propagon.imt2030`. The scorecard of TR 38.914 in
  `propagon.system.imt2030` stays as it is.

## System 3.2.0 - network planning and more RAN (roadmap Phase 3)
- `propagon.system.stochastic`: Poisson (and Matern hard-core) networks as ordinary `Network`s
  (`poisson_network`, `poisson_users` with Thomas clusters), closed-form PPP coverage with noise,
  shadowing and several tiers (Andrews, Baccelli and Ganti 2011; Dhillon et al. 2012), mean rate,
  MISR, Monte Carlo checks and the hexagonal lattice SIR gain (`coverage_check`, `sir_gain`).
- `propagon.system.planning`: neighbour relations, PCI planning (TS 38.211 PCI structure, no
  collisions or confusions, fewer mod-3 clashes), frequency planning (simulated annealing on the
  sum log2 SINR) and capacity planning with a load-coupling interference model.
- `propagon.system.carriers`: carrier aggregation with joint or independent proportional-fair
  schedulers and CA-capable shares, dual connectivity against the best single layer, and the
  split bearer.
- `propagon.system.sidelink`: NR V2X Mode 2 broadcast on the TR 37.885 highway with the V2V channel
  and vehicle blockage, sensing-based (TS 38.214 8.1.4) or random resource selection, PRR against
  distance compared with the TR 38.885 company results, and the random-selection closed form.
- `propagon.system.mec`: task offloading to edge servers, best-response planning and a task-by-task
  queue simulation checked against M/M/1.
- `BatchedSimulation`: `carriers=True` (one PF metric across batch items) and `active` (per user and
  item) masks.
- Example `examples/system/18_planning_ran.py` (writes `docs/system-ran.json`); tests
  `tests/test_system_ran.py`.

## System 3.1.0 - GPU and ray-traced networks (roadmap Phase 1, matching Sionna SYS)
- `propagon.system.rtnet`: system-level simulation on Propagon's ray tracer. `rt_users` (users on
  the streets of a scene), `rt_link_budget` (every site traced once to every user, every sector's
  port pattern and orientation applied per path; the usual `LinkBudget` with the paths kept),
  `RTNetworkChannel` (a drop-in for `NetworkChannel`: one ray per traced path with its absolute
  delay, 2 x 2 polarization matrix and Doppler shift, so `SystemSimulation(lb, channel=...)` runs
  HARQ, link adaptation, MMSE-IRC and uplink power control on ray-traced channels),
  `rt_trajectory` (moving users re-traced along their tracks, the channel of every slot),
  `network_map` (serving cell, SINR, spectral efficiency and rate maps on a radio-map surface) and
  `sample_frequencies`.
- `propagon.system.batched`: `BatchedSimulation`, the downlink full-buffer slot loop for many
  networks at once on NumPy or PyTorch (CPU or CUDA), with channel synthesis, eigen-beamforming,
  MMSE-IRC with the other cells' actual precoders, PF / round-robin / max-rate scheduling, HARQ
  with chase combining, outer-loop link adaptation and the MIESM abstraction as array operations.
  On two drops of the 57-cell urban macro network it gives the same statistics as
  `SystemSimulation` (per-user throughput correlation 0.9999), and NumPy and PyTorch give the same
  result. `BatchedSimulation.from_trajectory` runs on `rt_trajectory` channels. Alpha-fair
  downlink power control (`fair_power_allocation`, KKT conditions by bisection, batched).
- Differentiable pieces (PyTorch): `expected_goodput` (best-MCS expected bits, gradient through
  MIESM and the BLER curve, optional soft maximum), `network_utility` (coherent MIMO channels),
  `coverage_utility` (local-average gains) and `optimize_sites` (base stations moved by gradient
  ascent through `propagon.difftrace.DiffTracer`, with a backtracking line search).
- `tools/compare_sionna_sys.py`: against Sionna 2.2.1 SYS. The SINR at 10 % TBLER of MCS 3 to 28
  (PDSCH table 1, 10 PRBs): Propagon Link's link-to-system model is 0.10 dB from Sionna's LDPC
  tables at the median (0.82 dB at most), the System default MIESM 0.50 dB above (1.33 dB at most).
  Ray-traced path gain along four streets of the 8 x 8 grid: 0.0015 dB median, 0.18 dB at most
  (87 points). Each tool's own link adaptation on identical SINR traces of three users driving at
  30 km/h: spectral efficiency within 2 to 4 % at 31 and 12 dB; at -5 dB Sionna has no BLER
  tables below MCS 3 and fails 99 % of its transport blocks, Propagon runs MCS 0 to 1 at 10 %.
- `SystemSimulation`: a network with a single cell no longer fails in the setup.

## System 3.0.0 - 6G evaluation and ns-3 (System 3.0, module 4): System 3.0 complete
- `propagon.system.imt2030`: the IMT-2030 requirements and deployment scenarios of 3GPP TR 38.914
  V20.1.0 (`requirements`, `scenario_38914`; `data/imt2030_38914.json` with the TS 38.306 peak-rate
  constants, built by `tools/extract_38914.py`), 6G system-level cases on the TR 38.914 layouts
  with 7 GHz and 4 GHz carriers and 64- and 128-port arrays (`IMT2030_CASES`, `evaluate_imt2030`,
  the IMT-2020 method of System 1.2), the TS 38.306 peak rate (`peak_rate`), `derived_kpis`
  (5th percentile user data rate, area traffic capacity), `sensing_check`, `relative_energy` and
  `scorecard`. With 128 ports and 16 layers the dense urban case reaches 19.3 to 19.8 bit/s/Hz/TRxP (23.4 required) and rural 19.1 (9.9); NR's largest peak configuration gives 58.4 bit/s/Hz (60).
- `propagon.system.ns3`: `export_network` (a link budget's cells, users and radio configuration
  as a plain-text scenario for ns-3 5G-LENA), `NS3_PROGRAM` / `write_program` (the ns-3.49 +
  5G-LENA v5.3 program: TR 38.901 channel, initial access, full-buffer downlink, per-user data and
  control SINR and throughput; works around an ns-3 shadow-fading bug that attached users by a
  shadowing value the rest of the run does not see), `read_results`, `compare`. On a 21-sector
  urban macro network the downlink SINR of ns-3 and Propagon agree within 1 dB up to the 75th
  percentile, with and without shadow fading.
- `evaluate_se` accepts a case dict with carrier, ISD, heights and noise figures overridden.

## System 2.3.0 - radio digital twin (System 3.0, module 3)
- `propagon.system.twin`: `SurfaceModel` (projected GeoTIFF surface model, block maximum, bare
  ground by morphological opening), `RadioTwin` (distance, ITU-R P.526 Bullington diffraction over
  the surface (`bullington_batch`) and clutter; `fit` with censored floor links, `update` with
  per-receiver residual kriging and new receivers, `predict`, `radio_map`, `localize`),
  `latlon_to_utm`, and the POWDER outdoor RSS dataset reader (`fetch_powder`, `load_powder`,
  `powder_noise_floors`, `RSSData`). On the dataset's random split the live twin predicts RSS to
  5.15 dB RMSE (log-distance per receiver 7.01) and localizes with a 95 m median error (148 m).

## System 2.2.0 - scale (System 3.0, module 2)
- `propagon.system.scale`: `BatchedAbstraction` (MIESM effective SINR, BLER and link adaptation
  for whole arrays on the NumPy / PyTorch / CuPy backends; identical to `MIESMAbstraction` on
  NumPy), `snapshot_throughput` (full-buffer rates of very many users), `drop_geometry` (one
  drop of a preset network), `Campaign` (parameter grids x replicas, serial or local processes,
  SLURM job arrays through `write_slurm` and `python -m propagon.system.run_job`, resumable result
  cache) with order- and worker-independent seeds (`job_seed`). A million users in 5.9 s on one core; 8 network runs bit-identical on 1, 2 and 4 processes (2.5x faster on 4).

## System 2.1.0 - energy and AI-RAN (System 3.0, module 1)
System 3.0 (6G network digital twin) ships module by module as System 2.1, 2.2, 2.3 and 3.0.
- `propagon.system.energy`: the BS power model of TR 38.864 V18.1.0 clause 5.1 (`PowerModel`:
  Tables 5.1-1 to 5.1-5, Categories 1 and 2, Sets 1 to 3, baseline and optional scaling, deepest
  allowed sleep state), common signals with SSB positions from TS 38.213 (`CommonSignals`),
  symbol-level energy of a `DuplexSimulation` run with the cheapest feasible sleep state in every
  idle stretch (`energy`, `EnergyReport` with a per-symbol `trace`), and the TR's Set 1
  system-level evaluation (`nes_scenario`, `nes_run`, `evaluate_38864`, `case_values`):
  `compare_38864` puts Propagon next to 235 company results of Tables 6.1.1.2-2, 6.1.1.2-3,
  6.3.1.2-1 and 6.4.1.2-1 (`reference_38864`, `data/nes_38864.json`, built by
  `tools/extract_38864.py`); 160 are in the companies' range or within 2 points / 25 % of the
  company's value. Cell DTX patterns (`cell_dtx`) and TxRU subsets (`txru_subset`).
- `propagon.system.ai_ran`: TR 38.843 V19.0.0 AI beam management, spatial (`bm_case1`) and
  temporal (`bm_case2`) Tx beam prediction with a NumPy MLP (`BeamPredictor`) on
  `propagon.ai.beam_dataset`, the TR's KPIs and the non-AI baseline (`BeamResult`);
  `compare_38843` against the companies' workbooks (`reference_38843`, `data/ai_bm_38843.json`,
  built by `tools/extract_38843_bm.py`). 14 of 16 values inside the companies' range (Top-1 75.5 % from 8 of 32 beams against 41.8 % without AI).
- `DuplexSimulation`: `cell_active`, `tx_ports`, `port_power`, `dl_power_offset_db`, and
  `DuplexResult.activity` (PRBs per slot, cell and direction); uplink and first downlink CSI use
  the kept ports.

## System 2.0.0 - ISAC and satellite networks (System 2.0, module 4)
System 2.0 is complete with this module: mobility (1.1), multi-user MIMO, massive MIMO and
cell-free (1.2), duplex evolution and cross-link interference (1.3), ISAC and satellite
networks (2.0).
- `propagon.system.sensing`: `SensingSimulation`, drone (UAV) detection by gNB monostatic sensing
  as in the Rel-20 NR sensing study TR 38.765 V20.0.0 (`SensingConfig`, `BASELINE_1` at 52 dBm,
  `BASELINE_2` at 37 dBm): UMa-AV with 7 sites and 21 TRPs, antenna configuration A, five small
  UAVs per sector of the centre site; one sensing symbol per slot on every second subcarrier
  over a 40 ms CPI with one wide Tx beam; range-Doppler maps per TXRU port (Hann windows, closed
  form per path), moving-target indication, detection on 2x oversampled DFT beams, Bartlett
  angles with the elevation alias chosen by the RCS it implies, a point-target test, clustering
  per TRP and a multipath gate; fusion over one, 9 or 21 TRPs (two votes within 10 m, velocity
  by least squares over the radial velocities); the metrics of Clause 4.1 (`SensingResult`).
  `compare_38765` puts them next to every company's result (`reference_38765`; R1-2601668, 21
  sources, 127 results in `data/isac_38765.json`, built by `tools/extract_38765_results.py`; the
  number of results per case matches Tables 6.3-1/-2). 18 of the 24 values of the four baseline
  cases lie inside the companies' range; four of the six outside are better than every company,
  two worse (one TRP at 37 dBm: 25 % missed detection against 13 to 23 %, horizontal error 4.6 m
  against at most 2.7 m).
- `propagon.system.satellite`: `SatelliteSimulation`, the single-satellite multi-beam downlink of
  TR 38.821 V16.2.0 Sec. 6.1.1 (`SatelliteConfig`, study cases 1, 2, 6, 7, 9, 10, 14, 15): 19
  beams and two or four wrap tiers with the geometry of `propagon.ntn_calibration`, TR 38.811
  rural LOS probability, shadow fading, clutter loss and fast fading, the per-beam bandwidths
  proposed by Nomor Research (R1-1913244), FTP model 3 at a target resource utilization
  (`calibrate`), proportional fair, CSI and HARQ feedback one round trip (Table 4.2-2) late,
  chase combining with RTT / T_slot or a fixed number of HARQ processes, an outer loop whose step
  is scaled to the round trip, interference that follows the beams' load (`"load"`) or is always
  on (`"full"`), and `sinr_map`. `compare_38821_sls` puts the UE throughput (bits delivered per
  user over the run; per-file throughput is reported too) next to Huawei's Table 6.1.1.3-1 and
  Nomor's Table 6.1.1.3-2 (`reference_38821_sls`, `data/ntn_38821_sls.json`, built by
  `tools/extract_38821_sls.py`). 34 of Huawei's 48 values are within a factor of 1.5 with load
  interference (all eight medians at about 50 % RU within 30 %), 33 with full interference.
- Channel model: UAV targets of `propagon.isac.ISACSimulation` get the TR 36.777 aerial links
  (before: `NotImplementedError`), from the new `propagon.scenarios.tr36777` (UMa-AV, UMi-AV,
  RMa-AV: LOS probability, path loss and shadow fading for aerial UEs, `aerial_scenario`).
- Examples `examples/system/09_sensing.py` (writes `docs/system-sensing.json`) and
  `examples/system/10_satellite.py` (writes `docs/system-satellite.json`); tests
  `tests/test_system_sensing.py`, `tests/test_system_satellite.py` and `tests/test_tr36777.py`.

## System 1.3.0 - Duplex evolution and cross-link interference (System 2.0, module 3)
- `propagon.system.duplex`: the deployments and node-to-node links of the 3GPP study on NR
  duplex evolution, TR 38.858 V18.2.0: `network_38858` and `drop_38858` (urban macro and indoor
  office of Table A.1.1-1 and Table C.2-1; `cluster_drop` with the UE clustering of Table
  A.1.2-1 NOTE 1, `uniform_drop`), `gnb_gnb_links` (Table A.3-2) and `ue_ue_links` (Table A.3-3
  with the TR 38.802 penetration losses and the NOTE 1-3 changes), and `calibrate_38858`, the
  coupling-loss calibration of Annex C next to every company's CDF (`reference_38858`, from
  R1-2304212 in `data/duplex_38858.json`, built by `tools/extract_38858_calibration.py`). All
  gNB-UE and UE-UE percentiles from 5 to 95 % and 18 of 19 (urban macro) and 19 of 19 (indoor)
  gNB-gNB percentiles lie inside the company range.
- `propagon.system.duplex_sim`: `DuplexSimulation`, downlink and uplink in one slot loop with
  cross-link interference. `FrameConfig` for legacy TDD, the SBFD alternatives of Table A.7-1
  (`FrameConfig.sbfd(alt)` with subband configuration #1, resource ratios exactly as in the
  table) and dynamic TDD (`FrameConfig.dynamic`, flexible slots decided from the queues by every
  cell, every site or the whole network: `flex_group`); `CLIConfig` with gNB self-interference,
  co-site and inter-site gNB-gNB CLI, UE-UE CLI with the TS 38.101-1 in-band emission (`ibe_db`)
  and in-channel selectivity, and optionally the piecewise noise figure (A-14) with receiver
  blocking; SU-MIMO with rank adaptation in both directions (up to 4 DL and 2 UL layers, UEs
  with 4 receive and 2 transmit ports); HARQ-ACK, scheduling-request and grant timing that
  follows the frame; one uplink interference estimate per kind of uplink slot (U, X, F), since
  cross-link interference differs between them; the Annex A.4 metrics (`DuplexResult`,
  `upt_metrics`: Average-, Median- and Tail-UPT, packet latency, Type-1 and Type-2 resource
  utilization, unfinished packets) and `ftp3_traffic`.
- The companies' SBFD results of the Annex B.2 workbook (390 urban macro and 295 indoor office
  results of 20 companies each) in `data/duplex_38858_sbfd.json`
  (`tools/extract_38858_results.py`), read by `reference_sbfd` and `sbfd_range`; `sbfd_scenario`,
  `SBFD_LOADS` and `compare_sbfd` rebuild the evaluation. Urban macro, three loads: 66 of the 72
  values (throughput gains, latency changes and legacy TDD throughput) lie inside the companies'
  range, all 36 of Alt 2 among them (mean uplink user throughput +109 to +134 %, downlink -11 to
  -43 %); the six outside are the downlink gains of Alt 4 at the low and medium load (+2 to +10 %
  against at most +0.5 to +4.9 % for the companies).
- Dynamic TDD at the medium load (`examples/system/08_duplex.py --part dynamic`): decided by every
  cell alone, the uplink slot share rises from 20 to 43 %, but inter-site cross-link interference
  (-68 dBm per PRB) leaves the uplink user throughput where legacy TDD has it (37.5 against
  39.1 Mbit/s) while the downlink loses 26 %; decided for the whole network, without cross-link
  interference, the uplink reaches 113.8 Mbit/s and its packet latency falls from 124 to 42 ms.
- `Network.hexagonal(rotation=...)` turns the site lattice (30 degrees gives the clover-leaf
  layout of TR 38.858 Figure A.1.1-2, where every sector points at a neighbouring site);
  `Network.cell_polygon` and `Network.lattice_rotation`. The default layout is unchanged.
- Example `examples/system/08_duplex.py` (writes `docs/system-duplex.json`); tests
  `tests/test_system_duplex.py` and `tests/test_system_duplex_sim.py`.

## System 1.2.0 - Multi-user MIMO, massive MIMO and cell-free (System 2.0, module 2)
- `propagon.system.mimo`: `MUMIMOSimulation`, downlink single- and multi-user MIMO with
  reciprocity channel knowledge on top of `SystemSimulation`: TDD frames (`frame="DDDSU"`,
  `frame_timing`) with HARQ feedback in the U slot; SRS channel estimates with the error of a
  DFT-based estimator (open-loop SRS power control, noise, and the SRS of other cells:
  `srs_interference` `"all"`, `"other-sites"` or `"none"`), aged until the next sounding;
  CSI-IM interference reports; regularized zero forcing per resource block group over the
  users' dominant eigenmodes; greedy proportional-fair user pairing with SU/MU switching (up to
  `max_layers` 12 per cell, `mu_max_rank` 2, `su_max_rank` 4); MMSE-IRC receivers that see the
  co-scheduled layers and the precoded layers of the strongest other cells.
- `propagon.system.imt2020_se`: the IMT-2020 spectral efficiency evaluation of TR 37.910 V19.0.0
  (every company's result, assumptions and overhead from the Annex B.4.1 workbooks in
  `data/se_imt2020.json`, built by `tools/extract_imt2020_se.py`): `evaluate_se(case)`,
  `reference_se(case)`, `nr_overhead()` and `SE_CASES` for Indoor Hotspot, Dense Urban (32 and
  64 TXRUs) and Rural A, B and C with channel model B. With noise-limited sounding 9 of the 12
  values lie within the company range, with the SRS of every other cell 6 (tables in
  `docs/system.md`).
- `propagon.system.cellfree`: user-centric cell-free massive MIMO after Demir, Bjornson and
  Sanguinetti (2021): `cellfree_network` (local scattering or TR 38.901 Urban Micro correlation),
  `assign_pilots_and_clusters` (Algorithm 4.1), `CellFreeEvaluation` (MMSE estimation;
  centralized MMSE, P-MMSE, P-RZF and MR; distributed L-MMSE, LP-MMSE and MR with optimal, n-opt
  or no large-scale fading decoding; small cells; downlink with the fractional power allocations
  (7.43) and (7.47); MR closed forms) and `local_scattering_R`. The book's running example gives
  a 24 % higher 90 % likely uplink SE than small cells with 100 APs of 4 antennas (the book:
  around 24 %) and 96 % with 400 single-antenna APs (around 86 %).
- `NetworkChannel(cache=True)` keeps every user's ray coefficients, so several simulations on one
  channel (single- against multi-user MIMO) compute the antenna responses once.
- `NetworkChannel` binds a BS array without a carrier frequency to the carrier once per channel
  instead of once per link. The antenna-pattern cache is keyed by the array, so before, almost
  every link built a new pattern (about 35 MB for a 16-element panel; results unchanged).
- `SystemSimulation`: the packet buffers moved into a class shared with `MUMIMOSimulation`, and
  the per-slot channel sums of equal-size delay groups run as one batched product (results
  unchanged up to rounding). `bs_array_imt2020`, `ue_array_imt2020` and `network_imt2020` also
  accept a case dict.
- Example `examples/system/07_mimo.py` (writes `docs/system-mimo.json`); tests
  `tests/test_system_mimo.py` and `tests/test_system_cellfree.py`.

## System 1.1.1 - Mobility results identical on every platform
- `MobilitySimulation` ranks the cells it tracks for every user by RSRP rounded to 1e-4 dB with a
  stable sort. Co-sited sectors often tie exactly (both back lobes at the maximum attenuation), and
  NumPy's default sort orders ties differently on different CPUs, while different BLAS builds
  change the last bits of the coupling. Either changed the tracked cells and so every fading draw
  after them, so macOS (Accelerate) and Linux (OpenBLAS) gave different results for the same seed
  (the CI test of common random numbers saw no handover on macOS). New test
  `test_results_identical_across_platforms` perturbs the coupling in its last bits.
- The TR 36.839 report (`docs/system-mobility.json`, tables in `docs/system.md`) is rerun: the
  draws differ, the conclusions do not. Still 117 of 120 hotspot values in the company range
  (the same three 120 km/h ping-pong rates below the lowest company), all 26 defined large-area
  values and all 9 macro-only values; large-area handover failures 2.2 % (was 2.6 %; companies
  4.6 % on average); NR without beams 49.4 % (was 49.1 %), with beams unchanged.
- `LinkAbstraction.bler`: `n_re` counts the data REs of all layers (the docstring said per layer).

## System 1.1.0 - Mobility (System 2.0, module 1)
- `propagon.system.mobility`: users moving through a network with handover, radio link failure
  and NR beam management. `MobilitySimulation(net, handover, mobility, propagation, ...)` runs one
  or more `Handover` configurations (event A3 or A5, time-to-trigger, L1 and layer-3 filtering of
  TS 38.331 clause 5.5.3.2 with the weight scaled to the input period, RSRP errors, preparation
  and execution) on the same channels, with `RadioLinkMonitoring` (Qout / Qin, N310 / N311 /
  T310), the handover states and failure definitions of TR 36.839 clause 5.2.1, ping-pong and
  time-of-stay statistics (`MobilityResult`). Trajectories `Hotspot`, `WrapAround`, `Path`;
  large scale `HetNet36814` (TR 36.814 model 1 with spatially consistent shadowing maps) or
  `NetworkPropagation` (any network through `link_budget` with spatial consistency); fast fading
  `TapFading` (tapped delay lines with Jakes processes per tap and antenna, band-averaged gains).
- `Beams`: NR SSB beams per cell (array factor over an azimuth spread), cell quality from the
  L1-filtered beams (TS 38.331 clause 5.5.3.3, `consolidate_beams`), L1-RSRP reports and
  serving-beam switching, beam failure detection and recovery (TS 38.213 clause 6, TS 38.321
  clause 5.17, TS 38.133 Tables 8.5.2.2-1 and 9.5.4.1-1) and radio link failure after a random
  access problem; `MobilityResult.beam_switch_per_ue_s`, `beam_failure_per_ue_s`,
  `bfr_success_rate`, `rlf_reasons`.
- `calibrate_36839(case)` and `Calibration36839`: the TR 36.839 HetNet mobility calibration
  (hotspot: 5 parameter sets x 4 speeds; large area with 57 picos and macro only) against every
  company result of the RAN2 workbooks R2-116122 and R2-121706 (`propagon/data/mobility_36839.json`
  from `tools/extract_36839_calibration.py`; `reference_36839`, `network_36839`,
  `Handover.set_36839`). 117 of 120 hotspot values and all 35 defined large-area values lie within
  the company range.
- Tests `tests/test_system_mobility.py`, example `examples/system/06_mobility.py` (report
  `docs/system-mobility.json`).

## System 1.0.0 - Calibration (System 1.0, module 5; System 1.0 complete)
- `propagon.system.imt2020`: the IMT-2020 self-evaluation calibration of 3GPP (RP-180524, TR 37.910
  Annex A). `calibrate_imt2020(case)` rebuilds the ten sub-6 GHz configurations of channel model B
  (`IMT2020_CASES`: Indoor Hotspot with 12 or 36 TRxPs, Dense Urban with the analog beam set,
  Rural A/B/C, mMTC at 500 / 1732 m, URLLC at 4 GHz / 700 MHz) with sub-array BS antennas
  (`bs_array_imt2020`, 2D DFT weights of RP-180524 Appendix 1), the UE arrays
  (`ue_array_imt2020`), attachment by port-0 RSRP (TR 36.873 eq. 8.1-1) and the coupling gain and
  DL geometry; `IMT2020Calibration` with `table()`, `summary()`, `errors()`, `within_spread()`.
  Geometry within 1.1 dB of the company average at the median in all ten cases.
- `propagon/data/calibration_imt2020.json`: statistics (mean, median, min, max, std, number of
  companies) of the company curves for all 25 configurations of the 3GPP workbooks, from
  `tools/extract_imt2020_calibration.py`; `reference_imt2020`, `reference_sheets`.
- `RMaLMLC` (`"RMa-LMLC"`): the LMLC NLOS path loss of Report ITU-R M.2412-0 Table A1-5;
  `resolve_scenario` finds System-only scenarios.
- M.2412 presets fixed: Indoor Hotspot uses the open-office LOS probability (InH_x of M.2412-0),
  Rural-C the LMLC path loss; URLLC users are 80 % outdoor at 30 km/h with low-loss buildings and
  both URLLC configurations use ISD 500 m; mMTC users are at 1.5 m; rural indoor distance at most
  10 m; 10 m minimum distance and the electrical tilts of RP-180524 Tables 3 to 5.
- `site_rays`: the clusters and rays of one UE-site link (used by `NetworkChannel`; same channels
  as before). `PortPattern` is about 2.5 times faster for arrays whose elements share one pattern.
- Tests `tests/test_system_imt2020.py`, example `examples/system/05_calibration.py`.

## System 0.4.0 - KPIs (System 1.0, module 4)
- `kpis` and `KPIReport` (`propagon.system.kpi`): average and 5th percentile user spectral
  efficiency, user experienced data rate and area traffic capacity (Report ITU-R M.2410-0
  eq. 3-6, M.2412-0 Sec. 7.1.1, 7.1.2, 7.2.3, 7.2.4); full-buffer user throughput, user
  perceived throughput per file, served, normalized and harmonic-mean normalized cell
  throughput, resource utilization, file dropping and MAC error rate (TR 36.814 Annex A.2.1.3.2,
  A.2.1.3.3, A.2.1.4); packet delay, packets within the PDB, satisfied XR UEs and `xr_capacity`
  (TR 38.838 V17.0.0 Clauses 5.1.1.3, 5.1.1.4, 7.2); post-receiver SINR; `summary()`, `table()`,
  `cdf()`, `compare_imt2020()`.
- `IMT2020`: the IMT-2020 minimum requirements of M.2410-0 Tables 1 and 2, Sec. 4.3 and 4.6.
- `run_drops`: several independent user drops of one network. `run_loads`: a network at several
  loads with nested drops (a user keeps its position, LOS state and shadowing at every load) for
  capacity curves; `UEs.subset`.
- `link_budget(..., spatial_consistency=True)` draws all its random fields before any draw whose
  size depends on the number of users, so nested drops share LOS and shadowing (same statistics,
  other realisations than in System 0.3).
- `SimulationResult`: `prb_use` per cell, per-packet `drop_t` and `acked_bits`, `bandwidth_hz`
  and `n_cells` in `config`.
- Tests `tests/test_system_kpi.py`, example `examples/system/04_kpis.py`.

## System 0.3.0 - Scheduling (System 1.0, module 3)
- `SystemSimulation`: slot-level downlink or uplink simulation of a whole network with traffic
  buffers, per-cell schedulers on TS 38.214 RBGs, delayed CSI, MCS selection, outer-loop link
  adaptation, HARQ with chase combining (4 transmissions, 8-slot round trip) and packet expiry.
  Downlink: rank-1 eigen-beamforming from the delayed CSI, MMSE-IRC with the actual precoders of
  the interfering cells. Uplink: TS 38.213 Clause 7.1.1 open-loop power control with a
  power-headroom cap, MMSE-IRC, interference-averaged SRS CSI. Users attach by the port-0 RSRP
  of their fading channels (`attach="channel"`, as in the TR 38.901 Table 7.8-2 calibration);
  users out of reach even after all HARQ transmissions are not scheduled. `SimulationResult`
  with per-user, per-transport-block and per-packet records, the resource grid of chosen cells
  (`record_cells`) and `summary()`.
- `propagon.system.abstraction`: the link-to-system interface (`LinkAbstraction`) for Propagon
  Link, with TS 38.214 V19.5.0 MCS tables 1-3, CQI tables, RBG sizes and the transport block
  size procedure, TS 38.212 code-block segmentation; `MIESMAbstraction` (BICM mutual
  information of the NR constellations, finite-blocklength BLER per code block; placeholder)
  and `TableAbstraction` (BLER curves per MCS). Tables in `data/nr_38214_tables.json`,
  extracted by `tools/extract_38214_system_tables.py`.
- Schedulers: `ProportionalFair`, `RoundRobin`, `MaxRate`, base class `Scheduler`; `OuterLoop`.
- `Network.hexagonal(n_rings=1, wrap_around=True)`: wrap-around for 7-site layouts too (was
  19 sites only).
- `NetworkChannel`: the serving site always has explicit fast fading, even when it is not among
  the `n_sites` strongest sites.
- `summary()` reports `cells_without_users`; `link_budget` keeps `bias_db` in `info`.
- `FTPModel3.arrivals` works on 32-bit builds (Pyodide in the browser).
- Tests `tests/test_system_scheduling.py`, example `examples/system/03_scheduling.py`.

## System 0.2.0 - Users and traffic (System 1.0, module 2)
- `NetworkChannel`: fast-fading MIMO channels per resource block for every user and its
  `n_sites` strongest sites (all their sectors), TR 38.901 Sec. 7.5 steps 5-11 from the
  correlated large-scale parameters of the link budget (one cluster set per user and site,
  shared by the sectors), polarized BS port and UE element fields, LOS ray with the K factor,
  Doppler from the user velocity; `response(t)` (also for an array of times, and at any
  frequencies with `freqs=`; rays of one cluster are summed before the delays are applied),
  `wideband_power_db`, `residual_dbm` (cells outside the explicit set as large-scale
  interference).
- `PortPattern`: BS port patterns precomputed on a 1 degree grid relative to each port's phase
  centre (one exponential per port and ray instead of per element; within 0.2 % of the
  element-by-element result); running-product phasors over resource blocks.
- `calibrate_full` and `config1_bs_array`: TR 38.901 Table 7.8-2 calibration with fast fading
  (BS config 1, UT (1, 1, 2), RSRP attachment from port 0; `keep=True` also returns the
  per-user values and the channel). With about 5 000 users per case:
  coupling loss within 1.7 dB of the 3GPP average at the median (UMa, UMi, InH at 6, 30 and
  70 GHz) and within 1.9 dB at every percentile; wideband SIR within 0.7 dB at the median and
  2.2 dB at every percentile.
- Traffic models (`propagon.system.traffic`): `FullBuffer`; FTP models 1 and 2 (TR 36.814
  Tables A.2.1.3.1-1/-2) and 3 (TR 36.872 / 36.889); `XRTraffic` (TR 38.838 V17.0.0 Clause
  5.1.1 single-stream DL video with the VR / AR / CG parameters of Tables 5.3.1-1 and 5.4.1-1:
  truncated-Gaussian packet sizes and jitter, per-user offsets, dual-eye buffer, PDB);
  `PeriodicTraffic` (XR UL pose/control, Table 5.2-1, and audio/data, Table 5.1.2.2-1);
  `mixed_arrivals` (each flow keeps its name and DL / UL direction; `Packets.only`).
- Tests `tests/test_system_traffic_fading.py`, example `examples/system/02_users_traffic.py`.

## System 0.1.0 - Layouts (System 1.0, module 1)
- New `propagon.system`: `Network` and `Cell` for multi-cell, multi-layer layouts:
  hexagonal grids with geographical wrap-around (19 sites x 3 sectors), indoor floors,
  networks from `propagon.coverage.Site` lists (real maps) and `add_small_cells`.
- Presets from TR 38.901 V19.5.0 Table 7.8-1 (`38.901-UMa|UMi|InH`) and the IMT-2020 test
  environments of Report ITU-R M.2412-0 (`M.2412-InH|DenseUrban|Rural-A|B|C`,
  `M.2412-UMa-mMTC|URLLC-A|B`), including the two-layer Dense Urban network.
- User drops (`DropRule`, `UEs`): indoor / in-car shares, floors, indoor distances,
  high-loss share, minimum distance, clustered hotspots, speeds.
- `link_budget`: coupling loss of every UE to every cell (path loss, LOS, correlated shadowing,
  O2I and car loss, BS array gain), RSRP or coupling-loss association with per-layer bias,
  wideband SINR with per-cell load, geometry; `sinr_map` with spatially consistent LOS and
  shadowing.
- `calibrate_layout`: coupling loss and geometry vs the TR 38.901 calibration campaign.
- `los_mode="expected"` (LOS-probability weighted path gain) for smooth average maps.
- Example `examples/system/01_layouts.py`, tests `tests/test_system_layout.py`.
