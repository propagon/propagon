# Propagon System

Propagon System is the system-level simulator built on Propagon channels. It is a separate
product line with its own versions (System 1.0 multi-cell networks, 2.0 mobility and advanced
RAN, 3.0 6G network digital twin). It ships in the `propagon` package as `propagon.system`;
`propagon.system.__version__` is the System version (2.2.0: System 1.0 and System 2.0 complete,
System 3.0 modules 1 and 2; System 2.0 shipped module by module as System 1.1 to 2.0, System 3.0 ships
as System 2.1, 2.2, 2.3 and 3.0). Release notes: [system-changelog.md](system-changelog.md).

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
| `M.2412-InH-A/B/C` | Report ITU-R M.2412-0 Table 5a, Sec. 8.3.1 | 12 ceiling TRxPs 20 m apart; 4 / 30 / 70 GHz; 24 / 23 / 21 dBm; 5 dBi elements; UE NF 7 / 10 / 10 dB; LOS probability of the open office (M.2412-0 InH_x) |
| `M.2412-DenseUrban-A/B/C` | Table 5b, Sec. 8.3.2 | macro ISD 200 m, 25 m; 4 / 30 GHz; C adds 3 micro sites per macro TRxP (10 m, 33 dBm) with UEs clustered around them |
| `M.2412-Rural-A/B/C` | Table 5c, Sec. 8.3.3 | ISD 1732 m (C: 6000 m), 35 m, 0.7 / 4 GHz, 49 dBm, RMa (C: LMLC NLOS path loss of Table A1-5, `"RMa-LMLC"`); indoor distance up to 10 m; tilt 100 degrees (C: 96) |
| `M.2412-UMa-mMTC-A/B` | Table 5d, Sec. 8.3.4 | ISD 500 / 1732 m, 25 m, 700 MHz; 80 % indoor (20 % high loss), UEs at 1.5 m; tilt 99 / 93 degrees |
| `M.2412-UMa-URLLC-A/B` | Table 5e, Sec. 8.3.4 | ISD 500 m, 25 m, 4 GHz / 700 MHz; 80 % outdoor at 30 km/h, 20 % indoor (low loss); tilt 99 degrees |

Choices the sources leave open are Propagon's and are listed in `net.info["source"]`: the
micro-site placement (uniform in the macro sector's third of the hexagon, 40 m from the macro
site and 20 m apart), one TRxP per micro site with a 5 dBi omni antenna (as in TR 36.872) on the
macro carrier and the 40 m UE cluster radius. The electrical tilts of the rural, mMTC and URLLC
presets and the 10 m minimum distance between UE and BS follow the 3GPP IMT-2020 calibration
(RP-180524 Tables 3 to 5, see module 5).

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

## Module 2: users and traffic (System 0.2)

```python
from propagon.system import NetworkChannel, XRTraffic, FTPModel3, calibrate_full

ch = NetworkChannel(lb, n_sites=7, ue_antenna=pg.AntennaArray(1, 1, "X", "omni"), scs=30e3)
H = ch.response(t=0.0)            # per user: (cells, resource blocks, UE antennas, BS ports)
H5 = ch.response(t=5e-3)          # 5 ms later: Doppler from each user's speed and heading
ch.residual_dbm()                 # large-scale power of the cells without explicit fading

pk = XRTraffic("VR", rate_mbps=30).arrivals(n_ues=570, duration=1.0, seed=1)
pk.ue, pk.t, pk.bits, pk.pdb      # per packet: user, arrival (s), size (bit), delay budget (s)
```

**Fast fading for the whole network.** For every user and each of its `n_sites` strongest sites
one cluster set is drawn with the TR 38.901 Sec. 7.5 steps 5 to 11 (delays, powers, angles, ray
coupling, cross-polarization and phases, Ricean LOS ray) from the correlated large-scale
parameters already drawn in the link budget, so a link's shadowing, K factor and spreads belong
together. A site's sectors share its clusters. Coefficients follow eq. 7.5-22 and 7.5-28 with the
polarized fields of the BS ports (any `AntennaArray` or `PatternArray`, with element-to-port
weights) and of the UE elements, the element phases and the Doppler shift of every ray; they
are evaluated at the centre of every resource block. Port patterns are precomputed on a 1 degree
grid relative to the port's phase centre (`fast_antennas=True`), which is within 0.2 % of the
element-by-element result and much faster. Cells outside the explicit set count with their
large-scale power.

**Check against 3GPP (fast fading).** `calibrate_full(scenario, fc)` reproduces TR 38.901
Table 7.8-2 with BS antenna configuration 1 (two 4 x 4 cross-polarized panels, one port per
panel and polarization), the (1, 1, 2) isotropic UT and attachment by the port-0 RSRP. Against
the company averages, with about 5 000 users per case: coupling loss within 1.7 dB at the median
and 1.9 dB at every percentile, wideband SIR within 0.7 dB at the median and 2.2 dB at every
percentile, for UMa, UMi and indoor office at 6, 30 and 70 GHz. Coupling loss is taken per UT
element (like RSRP, which is defined per receiver branch).

**Traffic.**

| Model | Source | What it generates |
|---|---|---|
| `FullBuffer()` | | every user always has data |
| `FTPModel1(rate, file_bytes=2e6)` | TR 36.814 Table A.2.1.3.1-1 | Poisson user arrivals per cell, one file each |
| `FTPModel2(file_bytes=0.5e6, reading_s=5)` | TR 36.814 Table A.2.1.3.1-2 | fixed users, exponential reading time, next file after each download (`next_arrival`) |
| `FTPModel3(rate, file_bytes=0.5e6)` | TR 36.872 / TR 36.889 | Poisson file arrivals per user |
| `XRTraffic("VR" | "AR" | "CG", rate_mbps, fps, pdb_ms)` | TR 38.838 V17.0.0 Clause 5.1.1, Tables 5.3.1-1, 5.4.1-1 | one packet per video frame: truncated-Gaussian size (mean R/F/8 bytes, 10.5 %, 50-150 %) and jitter (2 ms in [-4, 4] ms), per-user offset, dual-eye option, PDB 10 / 15 ms |
| `XRTraffic("gaming", rate_mbps, fps, pdb_ms)` | draft TR 38.760-1 V1.0.0 Tables A.1-14, A.1-15 (not settled) | immersive games: 100, 300 or 500 Mbit/s, 90 or 120 frames/s, frames of 25 to 300 % of the mean (25 % standard deviation), PDB 15 ms, or 10 or 30 ms |
| `XRTraffic("UL-video", rate_mbps, fps, pdb_ms)` | draft TR 38.760-1 V1.0.0 Table A.1-16 (not settled) | video sent by the users: 20, 60 or 100 Mbit/s, 15 or 30 frames/s, PDB 10 or 15 ms, two candidates for the frame size (`size_model`) |
| `PeriodicTraffic.pose_ul()`, `.audio(rate)` | Tables 5.2-1, 5.1.2.2-1 | XR UL pose/control (100 bytes every 4 ms) and audio/data streams |
| `VoIPTraffic()` | R1-070674, used by TR 38.840 | speech with the AMR codec at 12.2 kbit/s: 40 bytes every 20 ms in a talk spurt, 15 bytes every 160 ms in a pause, 2 s of each on average, delay budget 100 ms |

`mixed_arrivals(models, n_ues, duration, groups=...)` merges several models (optionally on different user groups) into one time-ordered `Packets` list; every flow keeps its name and link direction, and `packets.only("DL")` / `only("UL")` split them again.

Example: `examples/system/02_users_traffic.py`. Tests: `tests/test_system_traffic_fading.py`.

## Module 3: scheduling (System 0.3)

```python
from propagon.system import SystemSimulation, TableAbstraction, ProportionalFair, XRTraffic

r = SystemSimulation(lb, scheduler="pf", direction="DL", n_slots=400).run()   # full buffer
r.summary()               # cell and user throughput, initial BLER, RBG use, mean MCS
r.tb                      # every transport block: user, cell, slot, MCS, TBS, PRBs, SINR, transmissions, ok
r = SystemSimulation(lb, traffic=XRTraffic("CG", 8), n_slots=2000).run()
r.packets["done"] - r.packets["t"]           # per-packet delay (NaN: not delivered)
```

**Slot loop.** Every slot: packets arrive in per-user buffers (packets past their delay budget
are dropped, `drop_expired=True`); HARQ retransmissions that are due get their RBGs first (as
many as the first transmission, the best free ones by CSI); then each cell's scheduler shares
its free RBGs among its users from the CSI measured `csi_delay` slots earlier (4 by default)
plus the outer-loop offset; link adaptation picks the MCS and the transport block size; the
physical layer gives the SINR of every scheduled sample with the channels and precoders of
that slot; the link abstraction draws whether each transport block is decoded. Users attach to
the cell with the strongest port-0 RSRP of their fading channels (`attach="channel"`, as in the
TR 38.901 Table 7.8-2 calibration; the uplink path loss for power control comes from the same
RSRP); `attach="budget"` keeps the link budget's large-scale association. `record_cells` keeps
the resource grid (user per RBG and slot) of chosen cells.

**Resource grid.** Subcarrier spacing 30 kHz below 10 GHz and 120 kHz above (slots of 0.5 and
0.125 ms); `n_prb` defaults to the PRBs that fit in 90 % of the channel bandwidth (a
simplification of the TS 38.101 tables, 50 PRB for 20 MHz); RBG size from TS 38.214 Table
5.1.2.2.1-1 (`rbg_config` 1 or 2); `samples_per_rbg` channel samples per RBG (2). Each slot has
12 data symbols and 12 DMRS resource elements per PRB for the transport block size.

**Link abstraction: the interface to Propagon Link.** The simulator asks the link level for the
MCS a link can use, the bits it carries, the effective SINR over the resource elements of a
transmission and the probability that the block fails. `LinkAbstraction` is that interface.
The NR rules in it are exact: MCS tables 5.1.3.1-1/-2/-3, the transport block size procedure of
TS 38.214 V19.5.0 Clause 5.1.3.2 (with Table 5.1.3.2-1), and the code-block segmentation and
LDPC base-graph choice of TS 38.212 V19.4.0 (tables extracted from the specifications by
`tools/extract_38214_system_tables.py`; once Propagon Link is merged, System will use Link's copies of
the MCS, TBS and TS 38.104 bandwidth tables and keep only the CQI and RBG tables). The SINR-to-BLER part is a placeholder until Propagon Link's
decoder curves exist:

* `MIESMAbstraction` (default) maps the per-sample SINRs to one effective SINR through the BICM
  mutual information of the NR Gray-mapped QAM constellations (computed exactly by
  Gauss-Hermite quadrature), and gives the error probability of each LDPC code block from the
  finite-blocklength normal approximation (Polyanskiy, Poor and Verdu, IEEE Trans. IT 2010)
  with a 1 dB implementation loss; a transport block fails if any code block fails. With 10
  PRBs, MCS table 1 reaches 10 % BLER between -5.9 dB (MCS 0) and 19.6 dB (MCS 28).
* `TableAbstraction(curves={mcs: (sinr_db, bler)})` uses BLER curves per MCS, for example from
  link-level simulations, with the same effective-SINR mapping. Propagon Link plugs in here (or
  by subclassing `LinkAbstraction` and implementing `effective_sinr(sinr, qm)` and
  `bler(sinr_eff, mcs, tbs, n_re)`); `TableAbstraction.from_abstraction(MIESMAbstraction())`
  shows the format.

**Schedulers.** `ProportionalFair(alpha, beta, window)` (frequency-selective: each free RBG goes
to the user with the largest rate^alpha / average^beta; `MaxRate` is beta = 0), `RoundRobin`
(longest-waiting user first; it takes the RBGs its buffer needs) and your own subclass of
`Scheduler` (`allocate(users, rate, avg, last, need, free, cap)` returns the user of every RBG).
All of them respect each user's buffer and an optional cap on RBGs per user; `max_users` limits
the users per cell and slot (PDCCH). The rate estimate below the MCS 0 threshold falls in
proportion to the SINR (the block needs several combined transmissions), so cell-edge users are
served less often but not starved; users that stay out of reach even after `harq_max_tx` combined
transmissions (1 dB margin) are not scheduled.

**Link adaptation and HARQ.** The highest MCS whose 10 % BLER threshold lies below the CSI's
effective SINR plus the outer-loop offset; with a finite buffer the lowest such MCS whose block
carries the whole buffer. The outer loop moves the offset down 0.5 dB after a failed first
transmission and up 0.5 x 0.1 / 0.9 dB after a successful one, so first transmissions settle at
10 % BLER (no back-off below MCS 0, where there is no lower MCS). HARQ uses chase combining
(SINRs add per sample), up to 4 transmissions and an 8-slot round trip; a block that fails 4
times returns its bits to the buffer.

**Downlink.** One layer per user, eigen-beamforming on the dominant right singular vector of the
delayed CSI (no codebook quantization), equal power per PRB, MMSE-IRC receiver. Interference
from the user's `n_links` strongest cells (4) uses their channels and the precoders they actually
use in that slot; the other cells add their large-scale power when they transmit on that RBG.
The CSI SINR uses the interference of the slot it was measured in (`csi_interference=
"measured"`) or every cell transmitting (`"full"`).

**Uplink.** Open-loop power control of TS 38.213 V19.5.0 Clause 7.1.1,
P = min(P_CMAX, P0 + 10 log10(2^mu M_RB) + alpha PL), with P0 = -90 dBm, alpha = 0.8 and
P_CMAX = 23 dBm by default (Propagon's choices; no closed loop, Delta_TF = 0); each allocation is
limited to the PRBs the UE can fill at its open-loop power per PRB (power headroom); one UE
antenna, MMSE-IRC over the BS ports. The CSI is the SRS channel with the interference averaged
over `ul_interference_window` slots (20), because the uplink interference changes every slot with
the users that neighbouring cells schedule.

**Check.** TR 38.901 UMa layout (19 sites x 3 sectors, ISD 500 m, wrap-around) at 3.5 GHz,
20 MHz, BS antenna configuration 1 (4 ports), 10 users per cell (570), full buffer, 400 slots:

| Run | Cell throughput | Spectral efficiency | 5 % user | Median user | Initial BLER |
|---|---|---|---|---|---|
| DL, proportional fair | 49.3 Mbps | 2.47 b/s/Hz | 1.26 Mbps | 4.64 Mbps | 10.2 % |
| DL, round robin | 44.3 Mbps | 2.22 b/s/Hz | 1.03 Mbps | 4.16 Mbps | 10.8 % |
| UL, proportional fair | 28.2 Mbps | 1.41 b/s/Hz | 0.20 Mbps | 2.52 Mbps | 11.3 % |
| UL, round robin | 25.4 Mbps | 1.27 b/s/Hz | 0.04 Mbps | 2.29 Mbps | 11.1 % |

The two uplink rows were computed again after 9.0.0. Until then a user that repeated a block next to a new one
could exceed P_CMAX. The cell throughput stays about the same (28.3 and 26.8 Mbps before), but the 5 % user falls from
0.25 to 0.20 Mbps.

Proportional fair gains over round robin in the average and at the cell edge, and the outer
loop holds first transmissions near the 10 % target. Each run takes 30 to 50 s on one CPU core.
With bursty traffic (FTP, XR) the interference changes from slot to slot with the neighbours'
load, so short runs see first-transmission BLERs above the target until the outer loop settles.
Module 5 checks the network model itself against the 3GPP IMT-2020 calibration (coupling gain and
geometry).

**Limits of this module.** One layer per user (no rank adaptation or multi-user MIMO, which
come with System 2.0), no PMI codebook, the placeholder BLER model above, no control-channel or
reference-signal overhead beyond the fixed slot format, no buffer-status or scheduling-request
delay in the uplink.

Example: `examples/system/03_scheduling.py`. Tests: `tests/test_system_scheduling.py`.

## Module 4: KPIs (System 0.4)

```python
from propagon.system import kpis, run_drops, xr_capacity, FTPModel3, XRTraffic

fb = kpis(run_drops(net, n_drops=3, per_cell=10, n_slots=400))        # full buffer, three user drops
fb.se_avg, fb.se_user_p5, fb.user_experienced_rate_bps, print(fb.table())
fb.compare_imt2020("DenseUrban-eMBB")                                    # Report ITU-R M.2410-0 requirements
ftp = kpis(run_drops(net, traffic=FTPModel3(rate=1.0), n_slots=2000), full_buffer=fb)
ftp.upt_bps, ftp.resource_utilization, ftp.nct, ftp.hm_nct
res = run_loads(net, [8, 16, 24], n_drops=2, traffic=XRTraffic("CG", 8), n_slots=1000)
sat = [kpis(res[n]).satisfied_ues for n in (8, 16, 24)]
xr_capacity([8, 16, 24], sat)                                            # UEs per cell with 90 % satisfied
```

`kpis(results)` takes one `SimulationResult` or the results of several drops (`run_drops`) and
returns a `KPIReport` (`summary()`, `table()`, `cdf(...)`); per-user values pool all drops.

`run_loads(net, loads, n_drops)` runs a network at several loads (UEs per cell) with nested
drops, for capacity curves: in each drop the users of every load are the first users, in a
random order, of one drop for the heaviest load (`UEs.subset`), and the link budget uses
spatially consistent LOS states and shadow fading, so a user keeps its position, LOS state and
shadowing at every load. The points of the curve then differ in the number of users rather than
in where the users happen to be (common random numbers), which removes most of the noise between
them; the other large-scale parameters, the fading and the traffic are drawn per run. For this,
`link_budget(..., spatial_consistency=True)` now draws all its random fields before any draw
whose size depends on the number of users (same statistics; other realisations than System 0.3).

| KPI | Definition | Source |
|---|---|---|
| `se_avg` | correctly received bits of all users / (T W M), summed over the drops (M TRxPs, W channel bandwidth) | M.2410-0 eq. 5, M.2412-0 Sec. 7.1.1 |
| `se_user_p5` | 5 % point of r_i = R_i(T_i) / (T_i W), T_i the active session time (T for full buffer) | M.2410-0 eq. 4, M.2412-0 Sec. 7.1.2 |
| `user_experienced_rate_bps` | W x `se_user_p5` | M.2410-0 eq. 3 |
| `area_traffic_capacity(rho)` | rho W `se_avg` | M.2410-0 eq. 6 |
| `user_throughput_bps` | delivered bits / T per user (full buffer: mean, 5, 50, 95 %) | TR 36.814 A.2.1.4 |
| `upt_bps`, `upt_user_bps` | per file: size / time from its arrival in the transmit buffer until its last bit is delivered; a dropped file counts as 0; per-user mean | TR 36.814 A.2.1.3.2, A.2.1.3.3, A.2.1.4 |
| `served_cell_throughput_bps` | data delivered / T / cells, without the data of dropped files | TR 36.814 A.2.1.3.2 |
| `nct`, `hm_nct` | served throughput over the full-buffer served throughput, and over the harmonic mean of the full-buffer cell throughput (users per cell / mean(1 / user throughput), 2 % worst and best users removed) | TR 36.814 A.2.1.3.2 |
| `resource_utilization` | used PRBs / available PRBs | TR 36.814 A.2.1.3.2 |
| `mac_error_rate`, `users_mac_error_above_3pct` | transport blocks lost after the last HARQ transmission; users above 3 % | TR 36.814 A.2.1.3.3 |
| `delay_s`, `files["within_pdb"]` | packet delay from arrival at the gNB to successful delivery; a packet later than its PDB fails | TR 38.838 V17.0.0 Clause 5.1.1.3 |
| `satisfied_ues` | share of UEs with more than X % of their packets within the PDB (X = 99 %, `xr_x`) | TR 38.838 Clauses 5.1.1.4, 7.2.1 |
| `xr_capacity(loads, satisfied)` | largest UEs per cell with at least Y % (90 %) satisfied, interpolated between loads (`run_loads` gives the loads) | TR 38.838 Clause 7.2.2 |
| `sinr_db` | post-receiver effective SINR of every first transmission | Propagon |

`IMT2020` holds the minimum requirements of Report ITU-R M.2410-0 (Tables 1 and 2, Sec. 4.3
and 4.6): average spectral efficiency 9 / 7.8 / 3.3 bit/s/Hz/TRxP in the downlink and
6.75 / 5.4 / 1.6 in the uplink, 5th percentile user spectral efficiency 0.3 / 0.225 / 0.12 and
0.21 / 0.15 / 0.045 bit/s/Hz (Indoor Hotspot / Dense Urban / Rural eMBB), user experienced data
rate 100 / 50 Mbit/s (Dense Urban), area traffic capacity 10 Mbit/s/m^2 (Indoor Hotspot, DL).
The requirements hold for the test environments of M.2412-0 (for example their antenna
configurations), so `compare_imt2020` only means something for runs set up that way.

Choices the sources leave open (Propagon's): packets whose delay budget would end after the
simulated time are not judged; files still in transfer at the end count in the served throughput
with the bits already delivered but have no per-file throughput or delay, so a run should be long
compared with the transfer times; the active session time of a user with bursty traffic is the
union of its packets' intervals from arrival to delivery (or to the drop, or to the end).

**Example results** (`examples/system/04_kpis.py`, about 2 min): the 7-site network of module 3
(3.5 GHz, 20 MHz, BS configuration 1 with 4 ports, one layer per user, 4 users per cell, two
drops, full buffer) reaches 2.42 bit/s/Hz/TRxP and a 5th percentile user spectral efficiency of
0.144 bit/s/Hz, below the IMT-2020 Dense Urban requirement (7.8 and 0.225), which assumes massive
MIMO and multi-user MIMO (System 2.0). FTP model 3 at 0.5, 1 and 2 files/s per user loads the
cells to 17, 29 and 54 % resource utilization with a median user perceived throughput of 63, 67
and 33 Mbps. XR cloud gaming on 100 MHz (PDB 15 ms, one drop, 300 slots):

| Stream | Satisfied UEs at the three loads | Capacity (90 % satisfied) | TR 38.838, UMa, 64 TxRU, SU-MIMO |
|---|---|---|---|
| CG 8 Mbps | 97.6 / 94.0 / 74.4 % at 8 / 16 / 24 UEs per cell | 17.6 UEs per cell | 17.5 to 32.9 |
| CG 30 Mbps | 90.5 / 86.9 / 65.9 % at 2 / 4 / 6 UEs per cell | 2.3 UEs per cell | mean 8.36 (5.4 to 10.33) |

The last column is what TR 38.838 V17.0.0 Clause 7.3.1.1.3.2 reports for FR1 urban macro downlink
with 100 MHz and base stations with 64 transceiver units; this network has 4 antenna ports, so it
is not a like-for-like comparison (massive MIMO arrays with multi-user MIMO are System 2.0). With 30 Mbps about a tenth of the UEs are
unsatisfied even at light load: at the cell edge 4 ports cannot carry a 62.5 kB frame within
15 ms. The proportional-fair scheduler is not delay-aware, which costs XR capacity at high load.

Example: `examples/system/04_kpis.py`. Tests: `tests/test_system_kpi.py`.

## Module 5: calibration (System 1.0)

```python
from propagon.system import calibrate_imt2020, reference_imt2020, IMT2020_CASES

res = calibrate_imt2020("UMa-URLLC-A", drops=3, seed=1)    # about 1 minute
print(res.table())                       # 5 / 50 / 95 %: Propagon, 3GPP mean, company range
res.summary()                            # median error, largest error over 5..95 %, share in range
res.errors("geometry"), res.within_spread("coupling_gain"), res.percentiles("geometry")
reference_imt2020("Rural-C", "geometry")  # 3GPP mean, median, min, max, std at 0..100 %
```

Before 3GPP submitted 5G NR to ITU-R as an IMT-2020 technology, the companies that evaluated it
calibrated their system-level simulators against each other on the test environments of Report
ITU-R M.2412-0: same layouts, antennas and user attachment, and two metrics, the coupling gain
and the downlink geometry (wideband SINR with white noise). 12 to 20 companies reported curves
for each configuration; the parameters are in 3GPP RP-180524 and the company averages in TR 37.910 Annex A. Propagon bundles
the statistics of every company curve for all 25 configurations of the 3GPP workbooks (channel
models A and B, 0.7 to 70 GHz) in `propagon/data/calibration_imt2020.json`
(`tools/extract_imt2020_calibration.py`, which also checks that its means equal the workbooks'
mean columns); `reference_imt2020(case or sheet, metric)` and `reference_sheets()` read them.

`calibrate_imt2020(case)` rebuilds one of the ten sub-6 GHz configurations of channel model B
(the TR 38.901 based variant of M.2412-0) from RP-180524 Tables 1 to 5:

| Case | Configuration |
|---|---|
| `InH-A-12`, `InH-A-36` | Indoor Hotspot eMBB, 4 GHz, 21 dBm, 12 ceiling TRxPs (facing down) or 12 sites x 3 TRxPs (20 degree downtilt); (4, 4, 2) array, one TXRU per element; open-office LOS |
| `DenseUrban-A` | 4 GHz macro layer, ISD 200 m, 41 dBm; (8, 8, 2) array with 4 TXRUs of 4 x 8 elements that steer the 12 analog beams of RP-180524 Table 2 |
| `Rural-A`, `Rural-B`, `Rural-C` | 700 MHz / 4 GHz, ISD 1732 m; C: 700 MHz, ISD 6000 m, LMLC path loss; 46 dBm, 35 m, tilt 100 (C: 96) degrees |
| `UMa-mMTC-A`, `UMa-mMTC-B` | 700 MHz, ISD 500 / 1732 m, (8, 1, 2) array, single-element UEs at 1.5 m, 80 % indoor |
| `UMa-URLLC-A`, `UMa-URLLC-B` | ISD 500 m; 4 GHz with an (8, 4, 2) array / 700 MHz with (8, 1, 2); 80 % outdoor |

The BS arrays use the M.2412-0 element patterns (65 degree, 8 dBi sector element; 90 degree,
5 dBi ceiling element) and polarized antenna model 2, split into TXRU sub-arrays with the 2D DFT
weights of RP-180524 Appendix 1 (`bs_array_imt2020(case)`; `ue_array_imt2020(case)`). Every
user gets the TR 38.901 fast-fading channel of every site (`release=18`, the tables channel
model B was taken from). Users attach to the TRxP (and Dense Urban beam) with the largest RSRP
of port 0 (TR 36.873 eq. 8.1-1: ray powers through the port-0 pattern, averaged over the UE
antennas). Coupling gain is that RSRP over the TRxP power; geometry is the serving RSRP over the
sum of all other TRxPs' RSRP plus noise in 10 MHz, with the full power on port 0 (TR 36.873:
"wideband SINR before receiver, determined from RSRP from CRS port 0"). An interfering Dense
Urban TRxP uses a random beam per user. All 57 TRxPs of the wrapped layout are explicit; `n_sites`
limits the explicit sites per user (the others then add their line-of-sight RSRP), which is
faster and is what the web demo uses.

**Results** (`examples/system/05_calibration.py`: 3 drops of 10 users per TRxP, seed 1, about
8 minutes). Error = Propagon minus the mean of the companies, at the median and the largest over
the 5th to 95th percentiles; "in range" = share of those percentiles that lie between the lowest
and the highest company; spread = how far the farthest company is from the mean at the median.

| Case | Coupling gain error at median (dB) | in range | Geometry error at median (dB) | largest | in range | Company spread (geometry) |
|---|---|---|---|---|---|---|
| InH-A-12 | -0.03 | 100 % | +0.38 | 1.20 | 95 % | 0.93 |
| InH-A-36 | +0.09 | 100 % | -0.07 | 0.57 | 100 % | 0.41 |
| DenseUrban-A | -1.00 | 74 % | -1.06 | 2.18 | 53 % | 1.25 |
| Rural-A | +1.02 | 100 % | -0.16 | 0.59 | 100 % | 1.17 |
| Rural-B | +0.33 | 100 % | -0.53 | 0.87 | 95 % | 0.90 |
| Rural-C | +0.40 | 100 % | -0.78 | 0.89 | 95 % | 1.07 |
| UMa-mMTC-A | -1.97 | 32 % | -0.12 | 0.74 | 100 % | 0.60 |
| UMa-mMTC-B | -0.74 | 100 % | -0.07 | 0.91 | 100 % | 0.59 |
| UMa-URLLC-A | +0.42 | 100 % | -0.24 | 0.51 | 100 % | 0.95 |
| UMa-URLLC-B | +0.12 | 100 % | +0.49 | 0.60 | 100 % | 1.34 |

TR 37.910 Annex A notes that the companies' geometry curves are typically within 1 to 2 dB of
their average. Propagon's geometry is within 1.1 dB of it at the median in all ten cases and within
0.9 dB at every percentile from 5 to 95 % in eight. Known deviations:

* Dense Urban: both metrics about 1 dB low (geometry up to 2.2 dB in the upper half). The
  analog beam selection is the part of the setup the companies' descriptions leave most open
  (beam choice for the attachment and for interfering TRxPs).
* mMTC at 500 m: coupling gain 2 dB low at the median while the geometry matches. The companies
  are unusually close together there (-96.1 to -99.5 dB at the median), and Propagon's 20 %
  high-loss buildings pull the median down more than theirs; without high-loss users the median
  matches (-98.7 against -98.6 dB). Rural-A coupling gain is 1 dB high, within the company range.
* With one drop the median moves by about 0.5 dB from run to run, more in the tails.
* Not covered: channel model A (the IMT-Advanced based variant, not implemented in Propagon; its
  3GPP curves are bundled) and the 30 / 70 GHz configurations (analog beams at both ends).

The calibration found and fixed five differences in the module 1 presets: Indoor Hotspot uses
the open-office LOS probability of M.2412-0 (InH_x), Rural-C the LMLC NLOS path loss
(`"RMa-LMLC"`, `RMaLMLC` in `propagon.system.budget`, `resolve_scenario` resolves it), URLLC users
are 80 % outdoor and indoor users have low-loss walls, mMTC users are at 1.5 m, and the rural
indoor distance is at most 10 m. Other changes: `site_rays` (the clusters of one UE-site link,
used by `NetworkChannel` and the calibration) and a faster `PortPattern` for arrays whose
elements share one pattern.

Example: `examples/system/05_calibration.py`. Tests: `tests/test_system_imt2020.py`.

## System 2.0, module 1: mobility (System 1.1)

```python
from propagon.cdl import TDL
from propagon.system import (Beams, Handover, MobilitySimulation, Network, NetworkPropagation, TapFading,
                             calibrate_36839, reference_36839)

# TR 36.839 hotspot: one pico on a macro boresight, UEs bouncing around it, the 5 parameter sets
cal = calibrate_36839("hotspot", speeds=(30,), n_ues=20, duration=60.0, seed=1)    # about 7 s
print(cal.table())          # HOF, ping-pong and RLF rates: Propagon, 3GPP average, company range
cal.within_range("HOF rate overall %")      # share of the values inside the company range

# NR: users at 60 km/h through a TR 38.901 UMa network at 3.5 GHz, 8 SSB beams per cell
net = Network.preset("38.901-UMa", fc=3.5e9)
fading = TapFading(TDL.from_3gpp("C", delay_spread=300e-9), subcarrier_spacing=30e3, bands=(240, 612))
ho = Handover(a3_offset_db=3.0, ttt=0.16, filter_k=4, rsrp_period=0.02)
sim = MobilitySimulation(net, ho, propagation=NetworkPropagation(net, seed=1), speed_kmh=60,
                         duration=30, n_ues=8, fading=fading, subcarrier_spacing=30e3,
                         beams=Beams(), seed=1)
res = sim.run()
res.summary()     # handovers, failures by state, ping-pongs, RLFs, beam switches, failures, recoveries
res.hof_rate(("macro-macro",)), res.rlf_reasons(), res.tos_cdf()
```

`MobilitySimulation` moves users along trajectories through a `Network` and follows, every
10 ms, what the UE measures and how the network reacts: handover, radio link failure and, in NR,
beam management. Trajectories: `Hotspot` (TR 36.839 clause 5.3.1: straight lines inside a
circle, turning back within 45 degrees of the inward radius), `WrapAround` (clause 5.4.4:
straight lines through the wrap-around layout) or `Path` (a polyline). One or more `Handover`
configurations run on the same channels (common random numbers), so parameter sets are compared
on identical user paths and fading.

* **Signals.** Large scale from `HetNet36814` (the TR 36.839 Table 5.2.3.1 assumptions: TR 36.814
  macro and pico path loss, 3D macro pattern with 15 degree tilt, 20 dB penetration, shadowing of
  8 / 10 dB as spatially consistent maps with 0.5 correlation at 25 m and between sites) or
  `NetworkPropagation` (Propagon's link budget for any network, TR 38.901 for the 38.901 and
  M.2412 presets, with spatially consistent LOS state and shadowing). Fast fading (`TapFading`)
  for the strongest cells of each path: a tapped delay line (ETU, EVA, TDL-A to E ...) with one
  Jakes process per tap and receive antenna, averaged over the RSRP band and the full band.
* **Measurements.** RSRP samples every 40 ms (`rsrp_period`; 20 ms SSBs in the NR example),
  averaged over the 200 ms L1 period, with the 1.216 dB RSRP error of TR 36.839 Table 5.2.4.1,
  then the layer-3 filter of TS 38.331 clause 5.5.3.2 every 40 ms with its weight scaled to keep
  the time constant it has at a 200 ms input period (TR 36.839 clause 5.2.4). Event A3 (or A5)
  with time-to-trigger, 50 ms preparation and 40 ms execution.
* **Radio link monitoring.** Wideband SINR with 2-branch MRC, averaged over 200 ms (Qout,
  -8 dB) and 100 ms (Qin, -6 dB); N310 / N311 / T310 of TS 38.331 clause 5.3.10.
* **Failures.** The three handover states and the failure definitions of TR 36.839 clause 5.2.1:
  a handover fails when T310 runs at the handover command or expires in state 2 (state 2), or
  when the target SINR is below Qout at the end of the execution (state 3). Ping-pong: A to B to
  A with less than 1 s in B. Short time of stay: less than 1 s in a cell. `mode="hotspot"` drops a
  user after a failure (a new call starts), `"large-area"` keeps it on the source cell after a
  state-2 failure until it recovers (Qin) or its link fails.
* **NR beams** (`Beams`). Each cell sweeps 8 SSB beams over 120 degrees (array factor of an
  8-column array, averaged over a 5 degree azimuth spread; interferers count at their
  beam-averaged power). The cell quality is the best L1-filtered beam, or the average of the
  best `n_average` above `abs_thresh_dbm` (TS 38.331 clause 5.5.3.3); the UE reports the serving
  cell's beams every 40 ms (L1-RSRP over 60 ms, TS 38.133 Table 9.5.4.1-1) and the gNB switches
  when a beam is 3 dB better. Beam failure detection every 20 ms on the serving beam's SINR over
  100 ms (TS 38.133 Table 8.5.2.2-1, Qout,LR -8 dB), beamFailureInstanceMaxCount 3,
  beamFailureDetectionTimer 3 periods (TS 38.321 clause 5.17), then random access on the
  strongest SSB (40 ms per attempt, up to 10 attempts; after that a random access problem is a
  radio link failure, TS 38.331 clause 5.3.10.3).

**Calibration** (`examples/system/06_mobility.py`, seed 1; hotspot 40 user slots of 300 s at
3 km/h and 120 s at 30 to 120 km/h, large area 60 slots of 120 s).
`calibrate_36839(case)` rebuilds the HetNet mobility calibration of TR 36.839 (19 sites of 3
macro cells, ISD 500 m, 10 MHz at 2 GHz, ETU fading) and compares it with every company result
of the RAN2 calibration workbooks (R2-116122 for the hotspot, R2-121706 for the large area),
bundled in `propagon/data/mobility_36839.json` (`tools/extract_36839_calibration.py`, which also
checks the workbook averages against TR 36.839) and read by `reference_36839()`. The parameter
sets of Table 5.3.2.1 (`Handover.set_36839(n)`): time-to-trigger 480 / 160 / 160 / 80 / 40 ms,
A3 offset 3 / 3 / 2 / 1 / -1 dB, filter coefficient 4 / 4 / 1 / 1 / 0.

Hotspot handover failure rate (%), Propagon (3GPP average of 11 companies):

| Speed | Set 1 | Set 2 | Set 3 | Set 4 | Set 5 |
|---|---|---|---|---|---|
| 3 km/h | 1.1 (7.5) | 0.8 (3.8) | 0.0 (2.5) | 0.0 (1.2) | 0.4 (0.6) |
| 30 km/h | 38.6 (37.2) | 17.7 (19.3) | 4.5 (8.9) | 0.9 (3.5) | 0.6 (1.7) |
| 60 km/h | 63.3 (54.8) | 42.2 (34.9) | 16.1 (15.7) | 3.9 (7.3) | 1.3 (3.7) |
| 120 km/h | 74.2 (64.3) | 66.4 (49.2) | 37.7 (30.7) | 14.9 (16.5) | 4.0 (8.2) |

Hotspot ping-pong rate (%), Propagon (3GPP average):

| Speed | Set 1 | Set 2 | Set 3 | Set 4 | Set 5 |
|---|---|---|---|---|---|
| 3 km/h | 0.0 (0.1) | 0.0 (1.8) | 19.0 (14.4) | 48.7 (31.7) | 77.5 (80.0) |
| 30 km/h | 0.0 (1.0) | 0.0 (3.4) | 7.2 (10.3) | 27.9 (20.5) | 65.7 (64.5) |
| 60 km/h | 0.0 (1.4) | 1.3 (4.7) | 7.6 (11.2) | 16.9 (19.7) | 55.5 (53.3) |
| 120 km/h | 0.0 (3.4) | 2.2 (9.9) | 6.9 (16.8) | 13.5 (24.7) | 39.9 (45.7) |

117 of the 120 hotspot values (handover failure overall, state 2 and state 3, ping-pong, radio
link failures in states 1 and 2 for 5 sets at 4 speeds) lie within the range of the companies,
all 80 failure values among them. The three outside are ping-pong rates at 120 km/h (sets 2 to 4:
2.2, 6.9 and 13.5 % against the lowest company's 2.9, 9.5 and 15.0 %). Propagon's handover
failure rates are above the average at 120 km/h, and in the hotspot a user that fails is
dropped before it can return to its first cell, which likely explains part of it.

Large area (set 3, 30 km/h), Propagon (3GPP average of 16 companies, range):

| Metric | HetNet (57 picos) | Macro only |
|---|---|---|
| Handover failure rate, all handovers | 2.2 % (4.6, 1.1 to 12.4) | 1.6 % (2.4, 0.05 to 8.5) |
| macro-pico / pico-macro / macro-macro | 0.7 / 5.5 / 1.7 % (4.7 / 10.5 / 3.5) | - |
| Handovers per UE per second | 0.110 (0.099) | 0.093 (0.088) |
| Short time-of-stay rate | 22.5 % (16.9) | 20.6 % (14.2) |
| Radio link failures per UE per second | 0.0015 (0.0035) | 0.0007 (0.0012) |

All 26 large-area values (the 3 pico-pico failure rates are undefined: no pico-pico handover
happened) and all 9 macro-only values lie within the company range.

**NR beams** (38.901 UMa at 3.5 GHz, ISD 500 m, outdoor users at 60 km/h, TDL-C 300 ns,
30 kHz subcarriers, A3 3 dB / 160 ms, 30 slots of 60 s):

| Configuration | Handovers /UE/s | HOF | Ping-pong | RLF /UE/s | Beam switches /UE/s | Beam failures /UE/s | Recovered |
|---|---|---|---|---|---|---|---|
| Cell-level signals (no beams) | 0.097 | 49.4 % | 4.0 % | 0.036 | - | - | - |
| 8 beams, switch hysteresis 1 dB | 0.144 | 23.8 % | 8.1 % | 0.026 | 2.50 | 0.080 | 62 % |
| 8 beams, 3 dB (default) | 0.144 | 23.8 % | 7.7 % | 0.026 | 0.98 | 0.078 | 61 % |
| 8 beams, 6 dB | 0.144 | 24.0 % | 7.7 % | 0.026 | 0.30 | 0.080 | 62 % |

The beams raise the serving SINR (up to 9 dB of array gain against interference at its
beam-averaged power), which halves the handover failures. The best-beam cell quality varies more
along the path than the cell-level RSRP, so there are about 50 % more handovers and twice the
ping-pongs. 61 % of the beam failures are recovered by random access on another beam; nearly all
remaining radio link failures (43 of 47 at 3 dB) are random access problems, the other 4 are
T310 expiries. The switch hysteresis sets how often the serving beam changes (with 1.2 dB
measurement errors a 1 dB hysteresis switches between neighbouring beams 2.5 times a second)
and hardly changes the failures.

Known limits:

* The NR results are not calibrated against 3GPP company results. Their failure rates are high
  because the TR 38.901 LOS state switches hard: crossing a LOS / NLOS boundary changes a link by
  10 to 30 dB within a metre. The state is a threshold on an exponentially correlated random field
  (clause 7.6.3.1), which flips back and forth near the threshold: along a straight line more than
  half of a link's LOS and NLOS stretches are shorter than 5 m (median 2 to 4 m), so a user at
  60 km/h sees bursts of 20 dB jumps. The optional soft LOS of clause 7.6.3.3 is not implemented
  (at 3.5 GHz its transition is only about 1 to 2 m wide).
* Beams are analog azimuth beams of one array per cell, with the fast fading common to the beams
  of a cell; no elevation beams, no CSI-RS beam refinement. The random access uplink is not
  modelled: an attempt succeeds when the downlink SINR of the chosen beam is above Qout,LR.
* Handover failures in state 3 are rare in Propagon (0 in the large area, companies average
  0.8 %) and there are no radio link failures in the hotspot runs (companies average at most
  0.006 per UE per second, lowest 0).
* Not yet modelled: conditional handover, dual active protocol stack, L1/L2-triggered mobility,
  and handover interruption time.

Example: `examples/system/06_mobility.py` (`--quick`, `--part nr`; writes
`docs/system-mobility.json`). Tests: `tests/test_system_mobility.py`.

## System 2.0, module 2: multi-user MIMO, massive MIMO and cell-free (System 1.2)

```python
from propagon.antenna import AntennaArray
from propagon.system import (CellFreeEvaluation, MUMIMOSimulation, Network, NetworkChannel, cellfree_network,
                             evaluate_se, link_budget)

# Multi-user MIMO with 16 ports: SRS reciprocity, RZF, up to 12 layers per cell
bs = AntennaArray(2, 8, "X", "3gpp", v_spacing=0.8, h_spacing=0.5, electrical_tilt=102.0)
net = Network.hexagonal(isd=200, n_rings=1, wrap_around=True, fc=3.5e9, power_dbm=44, antenna=bs,
                        bandwidth=20e6)
ues = net.drop_ues(per_cell=4, seed=1)
lb = link_budget(net, ues, seed=1)
ue = AntennaArray(1, 2, "VH", "omni", h_spacing=0.5)
ch = NetworkChannel(lb, n_sites=3, ue_antenna=ue, seed=1, cache=True)     # shared by both runs
mu = MUMIMOSimulation(lb, channel=ch, ue_antenna=ue, n_slots=20, seed=1).run()
su = MUMIMOSimulation(lb, channel=ch, ue_antenna=ue, n_slots=20, seed=1, max_users=1).run()
mu.summary()["cell_throughput_mbps"], su.summary()["cell_throughput_mbps"]    # 124.8 and 70.6
mu.mimo["layers_hist"]      # how many layers each scheduled resource block group carried

# The IMT-2020 spectral efficiency evaluation of TR 37.910 (Indoor Hotspot, 32 TXRUs)
res = evaluate_se("InH-A-12-32T", n_slots=300, warmup=100, seed=1)          # about 30 s
print(res.table())          # Propagon, 3GPP mean and the range of the companies

# User-centric cell-free massive MIMO: the running example of the reference book
net = cellfree_network(n_ap=100, n_ant=4, n_ue=40, tau_p=10, ap_layout="grid", seed=1)
ev = CellFreeEvaluation(net, n_real=100, seed=2)
ev.uplink("P-MMSE"), ev.uplink("LP-MMSE", distributed=True, lsfd="n-opt"), ev.cellular_uplink()
ev.downlink("P-MMSE"), ev.closed_form_mr("ul")      # SE per user (bit/s/Hz)
```

`MUMIMOSimulation` extends `SystemSimulation` to downlink multi-user MIMO with reciprocity
channel knowledge, the transmission scheme of the 3GPP IMT-2020 self-evaluation of massive MIMO
(TR 37.910 clause 5.4). It runs slot by slot on the same `NetworkChannel` fading channels, so a
single-user run (`max_users=1`) and a multi-user run see identical channels.

* **Frame.** A TDD pattern (`frame="DDDSU"`, `frame_timing`): D and S slots carry the PDSCH,
  HARQ feedback goes in the first U slot at least `harq_k1` slots later and the retransmission
  in the next D or S slot.
* **Channel knowledge.** Every `srs_period` slots each user sounds its antennas. The base
  station estimates the channel of every UE antenna and TXRU with the error of a DFT-based SRS
  estimator: error variance (N + I) / (P G) per coefficient, with P the SRS power per port and
  resource element after open-loop power control (TS 38.213 clause 7.3.1), N the noise, I the
  SRS of other users on the same resources (`srs_interference`: `"all"` other cells, only the
  cells of `"other-sites"`, or `"none"`) and G the processing gain of a delay window as long as
  the cyclic prefix. The estimate is used `srs_delay` slots later and ages with the channel until
  the next sounding. Interference plus noise per resource block group comes from CSI-IM
  measurements. `csi="ideal"` uses the current channel without error.
* **Precoding.** Per resource block group (PRB bundling of 4 PRBs) each user's dominant
  eigenmodes of the estimated channel, stacked over the co-scheduled users, with regularized
  zero forcing (`precoder="rzf"`, or `"zf"`) and equal power per layer.
* **Scheduling.** Greedy proportional-fair pairing per resource block group: starting from the
  HARQ retransmissions, add the user (at its MU rank, `mu_max_rank` 2) that raises the sum of
  the PF metrics most, with the layer SINRs the base station predicts from its estimates, until
  no user helps or `max_layers` (12) is reached; then compare with the best single user at its
  SU rank (rank adaptation up to `su_max_rank` 4) and keep the better.
* **Link adaptation and reception.** One transport block per user over its resource block
  groups and layers (one codeword up to 4 layers), MCS from the predicted SINRs plus the
  outer-loop offset, BLER from the link abstraction over all layers. The UE receives with
  MMSE-IRC and its actual channels: its own layers, the co-scheduled users' layers and the
  precoded layers of the strongest other cells, the remaining cells as white interference.

**IMT-2020 spectral efficiency** (`examples/system/07_mimo.py`, one drop of 10 users per TRxP,
300 slots after 100 warm-up slots, seed 1). Before 3GPP submitted 5G NR to ITU-R, the companies
of the self-evaluation simulated the downlink average spectral efficiency (bit/s/Hz per TRxP)
and the 5th percentile user spectral efficiency of the eMBB test environments of Report ITU-R
M.2412-0. TR 37.910 clause 5.4 prints their means; the workbooks of its Annex B.4.1 hold every
company's result, their simulation assumptions and their overhead, bundled in
`propagon/data/se_imt2020.json` (`tools/extract_imt2020_se.py`) and read by `reference_se()`.
`evaluate_se(case)` rebuilds each configuration (channel model B, TDD 20 MHz at 30 kHz with
51 PRBs, DDDSU with S = 10 DL, 2 guard and 2 UL symbols): the layouts, users and propagation of
the IMT-2020 calibration of module 5, BS arrays whose TXRUs are vertical sub-arrays with the
electronic tilt of the DL_Para sheets, 4-antenna UEs (2 in Rural A), up to 12 MU layers (8 with
8 TXRUs), SRS with 2 symbols every 5 slots, CSI-IM every 5 slots. The spectral efficiency counts
the overhead the way the companies' DL_OH sheets do (`nr_overhead`: DM-RS, CSI-RS, CSI-IM, TRS,
SSB, 2 PDCCH symbols per DL slot and half the guard period: 37.8 to 38.0 % with 32 and 64 TXRUs,
companies 32.6 to 38.8 %; 28.5 to 29.1 % with 8 TXRUs, companies 28.1 to 35.3 %), the guard band
and 14 OFDM symbols per 15 symbol times.

TR 37.910 does not say how the companies modelled the sounding of the other cells, and it
matters. Propagon runs three cases: noise-limited sounding (`"none"`), the SRS of the cells of
other sites on the same resources (co-sited cells on different combs or cyclic shifts,
`"other-sites"`) and the SRS of every other cell (`"all"`, full pilot contamination), each
against the mean and the range of the companies (their number in brackets).

Average spectral efficiency (bit/s/Hz/TRxP):

| Case (companies) | Companies: mean (range) | Noise-limited SRS | SRS of other sites | SRS of all other cells |
|---|---|---|---|---|
| Indoor Hotspot, 32 TXRUs (4) | 11.66 (10.72 to 13.02) | 12.36 | 11.12 | 11.12 |
| Dense Urban, 32 TXRUs (4) | 13.07 (12.65 to 13.45) | 12.86 | 10.63 * | 10.23 * |
| Dense Urban, 64 TXRUs (2) | 16.23 (15.84 to 16.62) | 16.69 * | 14.71 * | 14.45 * |
| Rural A, 700 MHz, 8 TXRUs (4) | 6.47 (5.07 to 7.75) | 7.32 | 7.06 | 6.67 |
| Rural B, 4 GHz, 32 TXRUs (4) | 14.30 (13.19 to 15.23) | 14.43 | 13.74 | 13.64 |
| Rural C (LMLC), 8 TXRUs (4) | 7.66 (6.21 to 8.49) | 6.99 | 6.38 | 6.25 |

5th percentile user spectral efficiency (bit/s/Hz):

| Case (companies) | Companies: mean (range) | Noise-limited SRS | SRS of other sites | SRS of all other cells |
|---|---|---|---|---|
| Indoor Hotspot, 32 TXRUs (4) | 0.408 (0.356 to 0.481) | 0.444 | 0.370 | 0.370 |
| Dense Urban, 32 TXRUs (4) | 0.452 (0.392 to 0.486) | 0.400 | 0.304 * | 0.296 * |
| Dense Urban, 64 TXRUs (2) | 0.522 (0.484 to 0.559) | 0.599 * | 0.496 | 0.481 * |
| Rural A, 700 MHz, 8 TXRUs (4) | 0.180 (0.147 to 0.196) | 0.167 | 0.148 | 0.139 * |
| Rural B, 4 GHz, 32 TXRUs (4) | 0.443 (0.377 to 0.481) | 0.414 | 0.391 | 0.383 |
| Rural C (LMLC), 8 TXRUs (4) | 0.260 (0.181 to 0.353) | 0.170 * | 0.120 * | 0.116 * |

Values outside the company range are marked with an asterisk. With noise-limited sounding 9 of
the 12 values lie inside the range of the companies, with the SRS of other sites 8, with the SRS
of every other cell 6. In the Indoor Hotspot every TRxP is its own site, so the last two cases are
the same. The Dense Urban macro layer (57 TRxPs at ISD 200 m) is the most sensitive: the SRS of
other cells raises the median estimation error from -18 to -5 dB and puts the average spectral
efficiency 16 to 19 % below the lowest company with 32 TXRUs (7 to 9 % with 64); with
noise-limited sounding both values are inside the range with 32 TXRUs and at most 7 % above the
higher of the two companies with 64 TXRUs. The companies' Dense Urban results fit sounding that
is nearly free of other cells' SRS best (for example other cells on other combs, cyclic shifts
or symbols). The Rural C 5 % value is below the lowest company in all three cases (0.170 against
0.181 with noise-limited sounding): at ISD 6 km the SRS of the cell-edge users is power-limited
(90th percentile estimation error -6.3 dB even without interference), and Propagon has every
user sound all 51 PRBs, while narrower SRS bandwidths for edge users (not modelled) would raise
their power per resource element; this likely explains part of the gap. Every value meets the
ITU-R M.2410 requirements (average 9, 7.8 and 3.3 bit/s/Hz/TRxP for Indoor Hotspot, Dense Urban
and Rural; 5 % 0.3, 0.225 and 0.12 bit/s/Hz) except the Rural C 5 % value with interfering SRS
(0.1196 and 0.116). The runs use one drop: 120 users in the Indoor Hotspot and 570 elsewhere,
so a 5 % value rests on 6 to 28 users. The multi-user scheduler fills 10.1 to 11.4 of the 12
layers per resource block group on average with 32 and 64 TXRUs (5.5 to 5.8 of 8 with 8 TXRUs),
and the first-transmission block error rate is 9 to 11 % (outer-loop target 10 %).

**User-centric cell-free massive MIMO** (`propagon.system.cellfree`). Many distributed access
points (APs) with a few antennas each serve every user jointly with the APs closest to it,
following O. T. Demir, E. Bjornson and L. Sanguinetti, *Foundations of User-Centric Cell-Free
Massive MIMO* (Foundations and Trends in Signal Processing, 2021; equation numbers below are the
book's):

* **Network** (`cellfree_network`). L APs with N-antenna half-wavelength arrays and K
  single-antenna users in a square with wrap-around; correlated Rayleigh fading with spatial
  correlation from the book's running example (`model="local-scattering"`: channel gain
  -30.5 - 36.7 log10(d) dB, 4 dB shadowing correlated over users, Gaussian local scattering with
  15 degree angular spreads) or from Propagon's TR 38.901 Urban Micro link budget and its rays
  (`model="38.901"`). `local_scattering_R` integrates the local scattering model with
  Gauss-Hermite nodes that grow with the array (a quasi-random lattice beyond); every entry is
  within 0.004 of a Monte Carlo reference up to 64 antennas (the diagonal is 1).
* **Pilots and clusters** (`assign_pilots_and_clusters`, Algorithm 4.1). tau_p orthogonal pilots,
  each further user taking the pilot with the least interference at its strongest (master) AP;
  every AP serves on every pilot the user with the largest channel gain.
* **Estimation and spectral efficiency** (`CellFreeEvaluation`). MMSE channel estimates; uplink
  centralized (MMSE, P-MMSE, P-RZF, MR combining over the serving APs, Theorem 5.1) or
  distributed (L-MMSE, LP-MMSE or MR at each AP with optimal, n-opt or no large-scale fading
  decoding, Theorem 5.4); small cells (each user served by the strongest AP of its cluster with
  L-MMSE, Corollary 5.8); downlink by uplink-downlink duality with the fractional power
  allocations (7.43) and (7.47). For MR the expectations have closed forms (Corollaries 5.6 and
  6.4, `closed_form_mr`), which the Monte Carlo estimates approach.

The book's running example (`examples/system/07_mimo.py`, 1 km by 1 km with wrap-around, 40
users, 10 pilots, APs on a square grid, 30 setups with 200 channel realizations each), spectral
efficiency per user (bit/s/Hz):

| Scheme | L = 100, N = 4: mean | 90 % likely | L = 400, N = 1: mean | 90 % likely |
|---|---|---|---|---|
| Uplink, centralized, P-MMSE | 8.21 | 6.39 | 8.72 | 7.27 |
| Uplink, centralized, MR | 4.14 | 1.30 | 4.72 | 2.02 |
| Uplink, distributed, LP-MMSE, n-opt LSFD | 5.94 | 3.99 | 4.95 | 3.36 |
| Uplink, distributed, LP-MMSE, opt LSFD | 5.94 | 4.00 | 4.95 | 3.36 |
| Uplink, distributed, MR, opt LSFD | 2.57 | 2.06 | 3.06 | 2.51 |
| Uplink, small cells (L-MMSE, one AP) | 5.89 | 3.21 | 4.89 | 1.71 |
| Downlink, centralized, P-MMSE | 7.16 | 6.41 | 7.88 | 7.16 |
| Downlink, distributed, LP-MMSE | 5.34 | 3.57 | 3.96 | 2.69 |
| Downlink, distributed, MR | 1.96 | 1.41 | 2.02 | 1.45 |

The serving clusters have 25 APs per user with L = 100 and 100 with L = 400. The 90 % likely
uplink SE of the distributed operation (LP-MMSE with n-opt decoding) is 24 % above the small
cells with L = 100, N = 4 (the book: around 24 %, Figure 5.9) and 96 % above with L = 400, N = 1
(the book: around 86 %); its median is nearly that of the small cells (5.54 against 5.58 and
4.81 against 4.86 bit/s/Hz), as the book finds. Going from 400 single-antenna APs to 100 with 4
antennas lowers the centralized SE and raises the distributed and small-cell SE, as in the book.
n-opt decoding is within 0.01 bit/s/Hz of the optimal. The Monte Carlo estimates of distributed
MR differ from the closed form by 0.06 to 0.07 bit/s/Hz on average (largest 0.44) with 200
realizations and converge as one over the square root of the realizations.

Known limits:

* Multi-user MIMO: the UE knows its channels and interference covariance (no DM-RS channel
  estimation at the UE), no CSI-RS beam management and no codebook (Type I / II) feedback, so
  no FDD multi-user MIMO yet; downlink only; one codeword (at most 4 layers per user); no SRS
  antenna switching, every user sounds every period on the full band (no SRS capacity limit).
* IMT-2020: one drop per case, and the sounding of other cells is an assumption the companies did
  not document (see above).
* Cell-free: an evaluation of the ergodic spectral efficiency of a snapshot, not yet a
  slot-by-slot scheduler; single-antenna users, full uplink power, no fronthaul limits.

Example: `examples/system/07_mimo.py` (`--quick`, `--part imt2020`, `--part cellfree`; writes
`docs/system-mimo.json`, about 45 minutes in full). Tests: `tests/test_system_mimo.py`,
`tests/test_system_cellfree.py`.

## System 2.0, module 3: duplex evolution and cross-link interference (System 1.3)

```python
from propagon.system import (DuplexSimulation, FrameConfig, calibrate_38858, compare_sbfd, ftp3_traffic,
                             sbfd_scenario)

# The coupling-loss calibration of TR 38.858 Annex C: gNB-UE, gNB-gNB and UE-UE
cal = calibrate_38858("UMa-FR1", drops=10, seed=1)            # about 3 s
print(cal.table())                    # Propagon, 3GPP mean and the range of the companies

# Legacy TDD and SBFD Alt 2 with the same users, channels and FTP packets
sc = sbfd_scenario("UMa-FR1", per_cell=10, seed=1)           # urban macro, 21 cells, 4 GHz, 100 MHz
pk = ftp3_traffic(len(sc["lb"].ues), 1.0, 3.2, 0.4, seed=2)  # packets per user and second, DL and UL
tdd = DuplexSimulation(frame=FrameConfig.tdd(), traffic=pk, n_slots=2000, seed=3, **sc).run()
sbfd = DuplexSimulation(frame=FrameConfig.sbfd(2), traffic=pk, n_slots=2000, seed=3, **sc).run()
sbfd.gains(tdd)                       # UPT and latency changes (%) against legacy TDD
for row in compare_sbfd(tdd, sbfd, alt=2, load="medium"):
    print(row)                        # every gain next to the companies' range (TR 38.858 Annex B.2)

# Dynamic TDD: the cells of a site choose the direction of the flexible slots together
dyn = DuplexSimulation(frame=FrameConfig.dynamic("DFFFU"), flex_group="site", traffic=pk,
                       n_slots=2000, seed=3, **sc).run()
dyn.summary()["cli_dbm_per_prb"]      # mean interference per PRB of every CLI type
```

In legacy TDD all cells of a network transmit in the same slots and receive in the same
slots. Subband non-overlapping full duplex (SBFD, 3GPP Rel-18 study, Rel-19 work item) lets a
base station receive in an uplink subband in the middle of the carrier while it transmits in
the two downlink subbands around it, and dynamic TDD lets neighbouring cells use a slot in
different directions. Both create cross-link interference (CLI): from base station to base
station and from user to user. `propagon.system.duplex` and `propagon.system.duplex_sim`
follow the 3GPP study, TR 38.858 V18.2.0 (Study on evolution of NR duplex operation): its
evaluation methodology (Annex A), its calibration (Annex C, with the companies' results in
R1-2304212) and its system-level results (the Annex B.2 workbook with every company's
result).

* **Deployments** (`network_38858`, `drop_38858`, Table A.1.1-1 and Table C.2-1). Urban macro
  (`"UMa-FR1"`): 7 sites with 3 sectors and wrap-around, ISD 500 m, 4 GHz, 100 MHz at 30 kHz
  (273 PRBs), 53 dBm, 32-port arrays (8 x 8 x 2 elements, 2 x 8 TXRUs per polarization,
  electrical tilt 102 degrees); 20 users per cell with the clustering of Table A.1.2-1 NOTE 1 (`cluster_drop`:
  two discs of 25 m radius per cell holding 80 % of the users indoors, one building per disc,
  the rest in cars). Indoor office (`"InH-FR1"`): 12 ceiling TRPs on a 120 m x 50 m floor, 24
  dBm, 10 users per TRP. Users have 4 receive and 2 transmit ports at 0 / 90 degree
  polarization (Table C.2-1).
* **Node-to-node links.** `gnb_gnb_links`: every pair of cells of different sites with the
  models of Table A.3-2 (UMa between gNBs with the receiver at 25 m and LOS probability 0.75
  up to one ISD; InH TRP to TRP), both ends' antenna patterns in the LOS direction.
  `ue_ue_links`: every pair of users within a distance with the UMi street-canyon model of
  Table A.3-3 (both ends at 1.5 m), LOS by its NOTE 4 and the penetration losses of TR 38.802
  with the changes of NOTES 1 to 3 (users of one cluster share a building).
* **Frames** (`FrameConfig`). Legacy TDD `DDDSU` with S = [12D:2G:0U]; the SBFD alternatives
  of Table A.7-1 (`FrameConfig.sbfd(alt)`: Alt 1 DXXXU, Alt 2 XXXXU, Alt 3 XXXXU against legacy
  DDSUU, Alt 4 XXXXX) with the subband configuration <ND, NU, NG> = <104, 55, 5> PRBs (<98, 67,
  5> for Alt 3), so the uplink and downlink resource ratios are those of the table (Alt 2:
  36.12 % UL and 60.95 % DL against 20 % and 77.14 % for legacy TDD); dynamic TDD
  (`FrameConfig.dynamic`) with flexible slots F that turn into D or U from the queues. Every
  cell can have its own frame. Who decides the direction of a flexible slot is `flex_group`:
  every cell alone (`"cell"`), the cells of a site together (`"site"`) or the whole network
  (`"network"`), the simplest form of the coordination between gNBs of TR 38.858 clause 8.3.2.
* **Cross-link interference** (`CLIConfig`, Annex A.2 with the RF parameters of Annex E and
  Table 10.2-1). gNB self-interference (A-2) with the ratio alpha_SI that desenses the receiver
  by 1 dB when the downlink subbands are fully used; co-site CLI between the sectors of a site
  (A-3, A-4: 100 dB spatial and 10 dB digital isolation and the BS ACLR / ACS of 45 / 50 dBc);
  inter-site gNB-gNB CLI (A-5) on the gNB-gNB coupling, through the adjacent-subband leakage
  1/ACLR + 1/ACS in SBFD slots or co-channel where a neighbour transmits downlink on the PRBs
  a cell receives; UE-UE CLI (A-8) on the UE-UE coupling, through the in-band emission of TS
  38.101-1 Table 6.4.2.3-1 (`ibe_db`, with the EVM of the aggressor's modulation) and the 33
  dB in-channel selectivity of the victim, or co-channel. Optionally the BS noise figure follows
  the total received power, formula (A-14), with receiver blocking. gNB-gNB and UE-UE CLI use
  the large-scale coupling, the Annex A.2 option without small-scale fading.
* **Transmission.** Both directions run on the machinery of `SystemSimulation`: fast-fading
  channels to the strongest cells, delayed CSI, proportional-fair scheduling on resource block
  groups aligned with the subbands, MCS selection with outer loop, HARQ with chase combining,
  open-loop uplink power control (P0 -80 dBm and alpha 0.8 in urban macro). SU-MIMO with rank
  adaptation: up to 4 downlink layers with eigen-beamforming from the CSI report, up to 2
  uplink layers precoded from the last SRS, MMSE-IRC receivers, one codeword per user. The gNB
  averages the uplink interference separately for every kind of uplink slot (legacy U, SBFD X,
  flexible F), since the cross-link interference differs between them.
* **Timing.** Downlink HARQ-ACK in the first uplink-capable slot at least k1 slots after the
  data; uplink data waits for a scheduling request in an uplink-capable slot, a grant in the
  next downlink-capable slot and the PUSCH k2 slots later. With uplink in every slot (SBFD)
  these waits shrink: with k1 = k2 = k3 = 1 a retransmission comes 5 slots (2.5 ms) after the
  first transmission in legacy DDDSU and 2 slots (1 ms) after it in SBFD Alt 2, in both
  directions, and an uplink packet that arrives in the first slot of a period can first be sent
  4.5 ms later in legacy TDD and 1.5 ms later in SBFD.
* **Metrics** (Annex A.4, `DuplexResult`): Average-, Median- and Tail-UPT per user (packets
  still unfinished at the end count their served bits over the served time), packet latency,
  Type-1 and Type-2 resource utilization, unfinished packet rate, and the mean CLI level of
  every type. `DuplexResult.gains(ref)` gives the changes against a reference run in the units
  of the Annex B.2 workbook, and `compare_sbfd` puts them next to the companies' results
  (`reference_sbfd`, `sbfd_range`, bundled in `propagon/data/duplex_38858_sbfd.json` by
  `tools/extract_38858_results.py`: 390 urban macro and 295 indoor office results of 20
  companies each).

**Calibration** (`calibrate_38858`, Annex C: coupling loss with large-scale fading only,
attachment by the port-0 RSRP, users within 50 m for UE-UE; 10 drops, seed 1). Coupling loss
in dB (as a gain, as in the 3GPP sheets) at the 5th, 50th and 95th percentile, against the
mean and the range of the companies of R1-2304212:

| Case and metric (companies) | 5 %: Propagon / mean (range) | 50 % | 95 % |
|---|---|---|---|
| Urban macro, gNB-UE (21) | -139.5 / -140.6 (-145.9 to -137.3) | -116.9 / -117.1 (-121.4 to -114.5) | -90.6 / -89.3 (-91.6 to -84.9) |
| Urban macro, gNB-gNB (20) | -160.7 / -161.0 (-173.2 to -153.0) | -130.4 / -129.5 (-135.2 to -123.0) | -98.1 / -97.3 (-100.6 to -94.3) |
| Urban macro, UE-UE (21) | -127.2 / -121.7 (-130.8 to -106.3) | -82.0 / -79.3 (-82.8 to -74.4) | -63.3 / -60.3 (-64.6 to -56.0) |
| Indoor office, gNB-UE (18) | -77.5 / -77.0 (-79.1 to -75.3) | -69.6 / -69.4 (-70.5 to -68.2) | -57.2 / -56.9 (-59.5 to -55.4) |
| Indoor office, gNB-gNB (18) | -126.0 / -128.4 (-138.5 to -123.6) | -94.3 / -95.2 (-102.0 to -91.1) | -82.4 / -82.1 (-87.3 to -77.6) |
| Indoor office, UE-UE (18) | -102.1 / -101.6 (-104.9 to -98.9) | -73.9 / -73.5 (-74.4 to -70.9) | -62.1 / -61.7 (-62.7 to -59.1) |

Of the percentiles 5 to 95 in steps of 5, all lie inside the companies' range except one of
the urban macro gNB-gNB CDF (18 of 19). The serving coupling is within 0.3 dB of the company
mean at the median in both cases. The urban macro UE-UE coupling is the exception: 2.7 dB
weaker than the company mean at the median (up to 5.5 dB at the 5th percentile), at the weak
end of the range, so Propagon's UE-UE CLI in urban macro is on the low side.

**SBFD against legacy TDD** (`examples/system/08_duplex.py --part sbfd`: urban macro, 20 users
per cell, FTP model 3 in both directions with 0.5 / 0.125 Mbyte packets (packet option 2), the
three loads of Table A.6-1, 16000 slots (8 s) per run, one drop, seeds 1 to 3). Legacy TDD
reaches a Type-2 resource utilization (DL / UL) of 7.2 / 11.3 % at the low load, 26.7 / 29.2 % at
the medium and 58.7 / 60.5 % at the high load, inside the companies' ranges for the same load
(4.7 to 9.7 / 6.4 to 14.2 %, 19.8 to 39.4 / 20.6 to 39.8 % and 46.6 to 73.4 / 43.8 to 73.3 %).
Every value is shown next to the companies' results for the same alternative, load and packet
option (36 results per load for Alt 2 and 34 for Alt 4, from up to 20 companies) as Propagon
(lowest to highest company, median); values outside the range carry an asterisk.

SBFD Alt 2 {XXXXU} against legacy TDD {DDDSU}:

| Metric | Low load | Medium load | High load |
|---|---|---|---|
| Downlink Average-UPT gain, mean | -12 % (-44 to -1.7, median -28) | -22 % (-60 to -5.2, median -37) | -44 % (-82 to -5.5, median -49) |
| Downlink, 5 % user | -23 % (-84 to 0.0, median -33) | -48 % (-100 to -4.5, median -64) | -87 % (-100 to -4.1, median -86) |
| Downlink, median user | -13 % (-48 to -1.7, median -28) | -23 % (-70 to -5.0, median -42) | -52 % (-94 to -5.5, median -58) |
| Downlink, 95 % user | -10 % (-41 to +4.2, median -21) | -16 % (-47 to -4.8, median -27) | -28 % (-64 to -6.0, median -35) |
| Uplink Average-UPT gain, mean | +113 % (-27 to +148, median +62) | +113 % (-47 to +139, median +48) | +138 % * (-48 to +134, median +33) |
| Uplink, 5 % user | +316 % (-100 to +534, median +74) | +189 % (-100 to +527, median +52) | +107 % (-100 to +178, median +30) |
| Uplink, median user | +150 % (-36 to +383, median +63) | +144 % (-76 to +364, median +63) | +149 % (-79 to +399, median +49) |
| Uplink, 95 % user | +85 % (-17 to +131, median +55) | +91 % (-40 to +126, median +47) | +105 % (-33 to +107, median +38) |
| Downlink packet latency change, mean | +33 % (+1.8 to +478, median +59) | +112 % (+3.8 to +516, median +123) | +320 % (+3.0 to +1765, median +180) |
| Uplink packet latency change, mean | -62 % (-82 to +34, median -41) | -44 % (-83 to +23, median -35) | -44 % (-77 to +74, median -24) |
| Legacy TDD downlink UPT, mean (Mbit/s) | 601 (240 to 1035, median 458) | 479 (141 to 902, median 359) | 352 (60.2 to 603, median 278) |
| Legacy TDD uplink UPT, mean (Mbit/s) | 42.9 (13.7 to 115, median 31.7) | 38.9 (13.2 to 112, median 28.4) | 31.7 (9.9 to 87.4, median 22.4) |

SBFD Alt 4 {XXXXX} against legacy TDD {DDDSU}:

| Metric | Low load | Medium load | High load |
|---|---|---|---|
| Downlink Average-UPT gain, mean | +10 % * (-39 to +3.9, median -17) | +2.5 % * (-66 to +1.8, median -30) | -19 % (-72 to +0.8, median -33) |
| Downlink, 5 % user | +0.5 % (-94 to +5.2, median -32) | -21 % (-100 to -4.5, median -80) | -71 % (-100 to -4.1, median -94) |
| Downlink, median user | +9.4 % * (-47 to +2.8, median -13) | +1.0 % * (-79 to +0.5, median -31) | -27 % (-91 to -0.9, median -44) |
| Downlink, 95 % user | +10 % * (-22 to +4.8, median -1.9) | +7.3 % * (-34 to +4.9, median -6.1) | +0.2 % (-65 to +7.8, median -6.3) |
| Uplink Average-UPT gain, mean | +58 % (-68 to +102, median +20) | +46 % (-97 to +93, median -10) | +42 % (-100 to +89, median -37) |
| Uplink, 5 % user | +299 % (-100 to +437, median +55) | +145 % (-100 to +493, median -67) | -17 % (-100 to +223, median -90) |
| Uplink, median user | +118 % (-81 to +412, median +21) | +79 % (-100 to +524, median -12) | +51 % (-100 to +375, median -48) |
| Uplink, 95 % user | +15 % (-54 to +82, median +1.8) | +19 % (-94 to +102, median -18) | +28 % (-100 to +72, median -28) |
| Downlink packet latency change, mean | +1.2 % (-1.4 to +551, median +55) | +38 % (+1.0 to +1179, median +115) | +202 % (-4.3 to +2286, median +129) |
| Uplink packet latency change, mean | -60 % (-78 to +160, median -29) | -33 % (-68 to +483, median -6.2) | -10 % (-71 to +749, median +25) |
| Legacy TDD downlink UPT, mean (Mbit/s) | 601 (240 to 747, median 458) | 479 (141 to 570, median 359) | 352 (60.2 to 383, median 252) |
| Legacy TDD uplink UPT, mean (Mbit/s) | 42.9 (13.7 to 115, median 25.3) | 38.9 (13.2 to 112, median 23.4) | 31.7 (9.5 to 87.4, median 20.2) |

65 of the 72 values lie inside the companies' range, 35 of the 36 of Alt 2 among them. Propagon
finds the trade-off the companies found: SBFD Alt 2 more than doubles the uplink user throughput
(+113 to +138 %, companies' median +33 to +62 %) and cuts the mean uplink packet latency by 44
to 62 %, while the downlink loses 12 to 44 % (companies' median -28 to -49 %), more as the load
grows. Propagon's uplink gains lie in the upper part of the companies' range and its downlink
losses in the milder part. Seven values lie outside the range. One is the mean uplink gain of
Alt 2 at the high load, +138 % against at most +134 %. The other six are downlink gains of Alt 4
at the low and medium load: +1 to +10 % in Propagon against at most +0.5 to +4.9 % for the
companies (median -13 to -31 %). Alt 4 keeps the downlink share of legacy TDD (76.19 % against
77.14 %) and has no special slot. In Propagon the special slot of DDDSU costs legacy TDD about
10 % of its downlink UPT at the low load (a run with a full downlink slot in its place), and
cross-link interference costs Alt 4 only about 1 % of its downlink UPT (a run without any). Most
companies found larger downlink losses for Alt 4, which points to SBFD costs that Propagon does
not model or models more mildly, for example stronger UE-UE interference (Propagon's urban macro
UE-UE coupling is at the weak end of the calibration) or control and guard overheads in SBFD
slots.

**Dynamic TDD** (`examples/system/08_duplex.py --part dynamic`: the same urban macro network
with 10 users per cell at the medium load, 2 s per run, seed 1). The frame DFFFU keeps one
downlink and one uplink slot and lets the other three follow the queues: a flexible slot becomes
an uplink slot when the uplink queue would take longer to drain at the recent rate than the
downlink queue, summed over the cells that decide together (`flex_group`):

| Medium load | Legacy TDD DDDSU | Every cell decides | Per site | Whole network |
|---|---|---|---|---|
| Uplink slots | 20 % | 42 % | 56 % | 63 % |
| Downlink Average-UPT, mean (Mbit/s) | 514 | 388 | 288 | 239 |
| Uplink Average-UPT, mean (Mbit/s) | 38.0 | 38.7 | 41.6 | 116.0 |
| Packet latency, mean, DL / UL (ms) | 14.5 / 124 | 39.9 / 113 | 56.7 / 104 | 54.8 / 48.5 |
| gNB-gNB CLI, inter-site / co-site (dBm per PRB) | none | -68.6 / -85.2 | -70.7 / none | none |
| UE-UE CLI (dBm per PRB) | none | -86.7 | -88.7 | none |

The CLI levels are the mean power per uplink PRB (linear average) in the slots where it occurs;
the noise is -113.4 dBm per PRB at the gNB and -109.4 dBm at the UE. When every cell decides alone, the uplink of one cell often
meets the downlink of its neighbours, about 45 dB above the noise: the uplink gains nothing from
twice as many uplink slots, and the downlink loses a quarter of its throughput. Deciding per site
removes the co-site CLI but not the inter-site CLI. Deciding for the whole network removes the
gNB-gNB and UE-UE CLI: the uplink UPT nearly triples and its latency falls by about 60 %, while
the queue rule gives the uplink 63 % of the slots and the downlink UPT halves, a balance that the
rule sets, not the interference. The gNB keeps one uplink interference estimate per kind of
uplink slot; with a single estimate for all slots, the uplink of uncoordinated dynamic TDD
collapsed (the clean slots paid for the slots hit by CLI).

Known limits:

* SU-MIMO only (some companies used MU-MIMO); eigen precoding instead of Type I / II codebooks;
  gNB-gNB and UE-UE CLI with large-scale fading only (white over the PRBs); no PUCCH, PRACH or
  SRS resources; the same antenna panel for downlink and uplink; uplink in whole resource block
  groups.
* One user drop per load; the companies used several drops and longer runs.
* Carrier aggregation and frequency-domain interference coordination, which the roadmap listed
  next to dynamic TDD, are not part of this module.

Example: `examples/system/08_duplex.py` (`--quick`, `--jobs`; writes `docs/system-duplex.json`,
about 40 minutes on 4 cores in full). Tests: `tests/test_system_duplex.py`,
`tests/test_system_duplex_sim.py`.

## System 2.0, module 4: ISAC and satellite networks (System 2.0)

```python
from propagon.system import (BASELINE_1, SatelliteConfig, SatelliteSimulation, SensingSimulation,
                             compare_38765, compare_38821_sls)
from dataclasses import replace

# Drone detection by the gNBs' own sensing (TR 38.765, baseline 1, one TRP per target)
sense = SensingSimulation(BASELINE_1, seed=1)
res = sense.run(n_drops=20, n_empty=10)          # about 10 s
print(res.summary())                             # position / velocity errors at 90 %, missed detection, false alarms
for name, row in compare_38765(res)["metrics"].items():
    print(name, row)                             # next to the companies' range (case 1-4)
multi = SensingSimulation(replace(BASELINE_1, trp_selection="multiple"), seed=2).run(n_drops=10)

# One satellite, 19 beams, 10 users per beam, FTP model 3 at 20 % resource utilization
sat = SatelliteSimulation(SatelliteConfig(case=9, resource_utilization=0.2), seed=1)   # LEO-600, S band, FRF 1
r = sat.run()                                    # 80,000 slots: about a minute
print(r.summary())                               # served throughput, per-file throughput, BLER, RU
print(compare_38821_sls(r))                      # next to TR 38.821 Table 6.1.1.3-1
```

The last module of System 2.0 puts two new kinds of network into Propagon System: a terrestrial
network that senses drones with its own downlink signals (integrated sensing and communication,
ISAC), and a satellite that serves a country-sized area with many beams (non-terrestrial
networks, NTN). Both rebuild a 3GPP study and compare with what the companies reported there.

### Drone sensing by a macro network (TR 38.765)

`propagon.system.sensing` follows the Rel-20 study on NR sensing, TR 38.765 V20.0.0, use case
"UAV detection by gNB monostatic sensing": every TRP of a macro network transmits a sensing
signal and listens to the echoes at the same time, and the network fuses what one TRP, the 9 TRPs
around the centre site or all 21 TRPs see.

* **Deployment and targets** (Table A-1): UMa-AV, 7 sites with 3 sectors, ISD 500 m, BS height
  25 m, 4 GHz, 100 MHz at 30 kHz, antenna configuration A (8 x 8 x 2 elements, 4 x 8 TXRUs per
  polarization, (0.5, 0.8) wavelength spacing), 52 dBm (baseline 1) or 37 dBm (baseline 2),
  noise figure 5 dB, optional self-interference -94 + X dBm. Five small UAVs (RCS model 1, mean
  -12.81 dBsm) per sector of the centre site at 25 to 300 m height and 0 to 180 km/h.
* **Channels**: the TR 38.901 Clause 7.9 target channels of `propagon.isac.ISACSimulation`,
  whose TRP-UAV links now use the aerial models of TR 36.777 Annex B.1.3
  (`propagon.scenarios.tr36777`: UMa-AV, UMi-AV, RMa-AV LOS probability, path loss and shadow
  fading, K = 15 dB above the aerial height). The background is static in the baseline, and
  the moving-target filter removes it exactly, so it is not generated.
* **Sensing signal** (left to the companies): one symbol per slot on every second subcarrier
  (7.1 % of the resources), a 40 ms coherent processing interval (CPI), one wide 120 x 90 degree
  Tx beam (as LGE and InterDigital; one element or one TXRU sub-array are options).
* **Receiver**: range-Doppler maps per TXRU port (Hann windows, computed in closed form per
  path; a test checks them against the FFT), detection on 2x oversampled DFT beams at a design
  false-alarm rate, angles by a Bartlett search. Four vertical TXRUs 1.6 wavelengths apart make
  the elevation ambiguous; Propagon keeps every candidate inside the sensing area and picks the
  one whose implied RCS is closest to a small UAV's. A point-target test rejects returns smeared
  over angle, detections of one TRP are clustered within 20 m, and a multipath gate removes a
  weaker object just behind a stronger one in the same direction.
* **Fusion and metrics** (Clause 4.1): with several TRPs an object needs two votes within 10 m;
  position is the SNR-weighted mean, velocity a least-squares fit of the radial velocities. The
  metrics are the 90 % horizontal, vertical and velocity errors, the missed-detection probability
  and the two false-alarm probabilities, with the TR's formulas (type 2 per drop with detected
  objects).

The companies' results are the R1-2601668 workbook (21 sources, 127 results in
`data/isac_38765.json`, built by `tools/extract_38765_results.py`); the number of results in
every case of Tables 6.3-1 and 6.3-2 matches the TR. `examples/system/09_sensing.py` runs 100
drops per single-TRP case and 50 per multi-TRP case, plus 60 or 30 drops without targets:

| Configuration (TR case, company results) | Horizontal 90 % | Vertical 90 % | Velocity 90 % | Missed | False alarm 2 |
|---|---|---|---|---|---|
| Baseline 1, one TRP (1-4, 20) | 2.04 m (0.87 to 11.1) | 0.66 m (0.54 to 7.10) | 0.12 m/s radial (0.12 to 4.63) | 13.5 % (3.7 to 23.1) | 20.3 % (0.2 to 79) |
| Baseline 1, 9 TRPs (1-1, 8) | 0.84 m (0.36 to 2.01) | **0.38 m** (0.40 to 1.64) | 0.62 m/s (0.35 to 56.3) | **0.4 %** (1.0 to 4.3) | 0.1 % (0 to 4.7) |
| Baseline 2, one TRP (2-4, 5) | **4.64 m** (1.00 to 2.71) | 1.61 m (0.65 to 2.48) | **0.12 m/s** (0.25 to 0.52) | **25.2 %** (12.6 to 23.0) | 15.2 % (0 to 32.1) |
| Baseline 2, 9 TRPs (2-1, 6) | 2.85 m (0.58 to 4.84) | 1.52 m (0.66 to 3.75) | 0.90 m/s (0.44 to 49.4) | 9.2 % (3.1 to 10.0) | **1.0 %** (1.1 to 3.9) |

In brackets: the smallest and largest company value of the case; bold: outside that range. No
false alarm of type 1 (drops without targets) occurred, as for nearly all companies. 18 of the
24 values lie inside the companies' range. Four of the six outside are better than every
company (vertical error and missed detection with 9 TRPs at 52 dBm, radial velocity with one TRP
at 37 dBm, false alarms with 9 TRPs at 37 dBm); two are worse: with one TRP at 37 dBm Propagon
misses 25 % of the drones (companies 13 to 23 %) and its horizontal error is 4.6 m (at most
2.7 m). The TR's conclusion holds: one TRP per target meets few of the objectives of Table
4.2-1 (5 % missed detection and false alarms, 10 m position and 5 m/s velocity errors at
90 %), several TRPs meet them.

| Variant (baseline 1) | Horizontal 90 % | Vertical 90 % | Velocity 90 % | Missed | False alarm 2 |
|---|---|---|---|---|---|
| One TRP, self-interference X = 5 dB | 2.35 m | 0.84 m | 0.10 m/s | 14.8 % | 18.6 % |
| 9 TRPs, X = 5 dB | 1.29 m | 0.55 m | 0.53 m/s | 0.9 % | 0.6 % |
| One TRP, 160 ms CPI | 1.67 m | 0.49 m | 0.01 m/s | 10.0 % | 22.9 % |
| All 21 TRPs | 0.85 m | 0.39 m | 0.48 m/s | 0.4 % | 0.4 % |
| One TRP, 102 degree electrical tilt | 1.38 m | 0.46 m | 0.12 m/s | 17.9 % | 30.8 % |

What each receiver choice buys (baseline 1, one TRP, 40 drops):

| Receiver | Missed | False alarm 2 | Horizontal 90 % |
|---|---|---|---|
| Propagon defaults | 14.3 % | 22.0 % | 2.00 m |
| Elevation alias from the main lobe (CMCC) instead of the implied RCS | 44.0 % | 48.7 % | 1.22 m |
| Tx beam: one element | 17.2 % | 12.4 % | 3.32 m |
| Tx beam: one TXRU sub-array | 29.8 % | 7.6 % | 3.06 m |
| Blackman-Harris instead of Hann windows | 17.0 % | 23.8 % | 2.00 m |
| No point-target test | 14.3 % | 35.7 % | 1.99 m |
| No multipath gate | 13.5 % | 28.5 % | 2.00 m |
| No per-TRP clustering | 13.0 % | 41.6 % | 2.00 m |

What the physics says:

* The 2-element vertical sub-arrays (0.8 wavelengths apart) of every TXRU have a two-way null
  at 38.7 degrees elevation without tilt (24.6 degrees with 102 degree tilt); drones near it
  are missed by a TXRU-wide Tx beam. A quasi-omni Tx beam fills it, the tilt moves it lower.
* High drones are seen at steep elevations where the 1.6-wavelength TXRU spacing gives grating
  lobes of nearly equal gain: choosing the alias with the strongest two-way gain sends them
  to the wrong height (the 44 % missed detections above); the RCS a candidate implies tells
  them apart.
* The moving-target filter that removes the static background also removes drones with a
  radial speed below about 0.5 m/s; Doppler is unambiguous to +-37.5 m/s (one symbol per
  slot), so faster drones need the alias enumeration of the velocity fit.
* Most false objects are ghosts of the 38.901 target channel: the echo that leaves over the
  LOS path and returns over an NLOS path (about 20 dB weaker, a median 27 m further, in nearly
  the same direction). The point-target test, the clustering and the multipath gate remove
  most of them; with several TRPs the vote removes the rest.

Known limits: one wide Tx beam only (several companies swept narrow beams); background
clutter and inter-site interference not generated (static clutter cancels exactly; the TR's
baselines exclude interference); the target is a point scatterer with RCS model 1; ideal
synchronization between TRPs; association within 10 m as most companies.

### One satellite, many beams (TR 38.821)

`propagon.system.satellite` is the single-satellite system-level simulation of the Rel-16 NTN
study, TR 38.821 V16.2.0 Sec. 6.1.1: one satellite serves 19 beams, surrounded by two (frequency
reuse 1) or four (reuse 3, or 2 with polarization reuse) tiers of beams that only interfere.
The geometry is the calibration of `propagon.ntn_calibration` (beam spacing on the UV plane,
TR 38.811 Bessel pattern, satellite parameter sets 1 and 2, VSAT and handheld terminals); with
every user LOS and no fading, the simulator's drop reproduces it within 0.3 dB (a test).

* **Users**: 10 per beam, uniform in the beam's cell, attached to the strongest beam.
* **Channel**: TR 38.811 rural, the LOS probability of Table 6.6.1-1 at the user's elevation,
  shadow fading and NLOS clutter loss, gaseous absorption; fast fading with the TR 38.811
  K-factor (LOS) or Rayleigh (NLOS) on sub-bands of the coherence bandwidth. All beams of one
  satellite reach a user over the same propagation path, so signal and intra-satellite
  interference share the shadowing and the fading: fading changes only the noise part of the
  SINR (a test checks it), and a 2-antenna receiver cannot separate the beams. Handhelds combine
  two receive branches (Sec. 6.1.1.1); a VSAT dish keeps only the direct path in LOS.
* **Carriers**: per-beam bandwidth by reuse factor as proposed by Nomor Research (R1-1913244
  Table 2: S band 30 or 10 MHz at 15 kHz, Ka band 400, 200 or 100 MHz at 120 kHz), N_RB from TS
  38.104.
* **Traffic and scheduling**: FTP model 3 (0.5 Mbyte files) with the arrival rate set for a
  target resource utilization (RU, the share of a beam's PRB-slots in use; `calibrate`), one
  user per beam and slot by proportional fair, retransmissions first.
* **Round trip**: CSI and HARQ feedback arrive one round trip (TR 38.821 Table 4.2-2,
  transparent payload: 541.46 ms GEO, 25.77 / 41.77 ms LEO-600 / LEO-1200) plus 4 slots late.
  HARQ uses chase combining, up to 4 transmissions and RTT / T_slot processes (as Huawei) or a
  fixed number (16 as Nomor). The outer loop of link adaptation sees its decisions one round
  trip later, with up to one transport block in flight per slot: with the usual 0.5 dB step it
  swung by more than 10 dB and parked users below the lowest MCS. Its step is therefore scaled
  by 8 / (round trip in slots).
* **Interference**: `"load"` (the default: other beams interfere in the slots and on the share
  of PRBs they use; the wrap tiers transmit with the measured RU) or `"full"` (every beam
  always on, as in the calibration).

**Which "UE throughput"?** TR 38.821 does not define the metric of Tables 6.1.1.3-1/-2, and its
values grow with the load (the ~50 % RU values are 2.4 to 3.9 times the 20 % ones), which the
usual per-file throughput cannot do. They behave like the bits delivered to each user over the
run divided by its length: the median is then the offered load per user, and the spread of
Huawei's values matches the Poisson number of files a user gets in about 80,000 slots in both
bands (80 s at 15 kHz, 10 s at 120 kHz). Propagon reports this served throughput over 80,000
slots, and also the per-file throughput (UPT, file size over delivery time) of TR 36.814.

`examples/system/10_satellite.py` runs the eight study cases of Table 6.1.1.3-1 at 20 % and
50 % RU with both interference models (80,000 slots each, about 7 minutes on 4 cores). Served
throughput at 5 / 50 / 95 % in Mbit/s, with the RU reached in brackets:

| Study case | RU | Huawei (Table 6.1.1.3-1) | Propagon, load interference | Propagon, full interference |
|---|---|---|---|---|
| 1 (GEO Ka, FRF 1) | 20 % | 0.96 / 2.70 / 4.93 | 2.32 / 5.11 / 7.25 (16 %) | 0.58 / 2.40 / 4.00 (16 %) |
| 1 (GEO Ka, FRF 1) | 50 % | 5.34 / 8.53 / 12.0 | 4.81 / 7.91 / 10.6 (41 %) | 3.20 / 5.60 / 8.00 (39 %) |
| 2 (GEO Ka, FRF 3) | 20 % | 0.48 / 2.05 / 3.90 | 0.80 / 2.31 / 4.10 (16 %) | 0.40 / 2.00 / 3.60 (16 %) |
| 2 (GEO Ka, FRF 3) | 50 % | 4.03 / 6.61 / 9.99 | 2.40 / 4.79 / 6.80 (36 %) | 2.40 / 5.18 / 7.20 (39 %) |
| 6 (LEO-600 Ka, FRF 1) | 20 % | 2.04 / 4.08 / 6.43 | 3.60 / 6.31 / 8.40 (21 %) | 1.20 / 2.80 / 4.40 (22 %) |
| 6 (LEO-600 Ka, FRF 1) | 50 % | 6.91 / 10.0 / 13.7 | 6.18 / 9.20 / 11.8 (58 %) | 4.40 / 6.80 / 9.20 (51 %) |
| 7 (LEO-600 Ka, FRF 3) | 20 % | 1.02 / 2.78 / 4.70 | 1.60 / 3.20 / 5.60 (20 %) | 1.20 / 2.40 / 4.40 (22 %) |
| 7 (LEO-600 Ka, FRF 3) | 50 % | 4.76 / 7.75 / 11.2 | 4.80 / 7.59 / 10.0 (50 %) | 4.00 / 6.40 / 8.80 (51 %) |
| 9 (LEO-600 S, FRF 1) | 20 % | 0.11 / 0.31 / 0.52 | 0.22 / 0.45 / 0.73 (23 %) | 0.05 / 0.20 / 0.35 (21 %) |
| 9 (LEO-600 S, FRF 1) | 50 % | 0.44 / 0.74 / 1.09 | 0.41 / 0.73 / 1.00 (57 %) | 0.25 / 0.45 / 0.74 (54 %) |
| 10 (LEO-600 S, FRF 3) | 20 % | 0.03 / 0.15 / 0.34 | 0.12 / 0.30 / 0.51 (23 %) | 0.05 / 0.20 / 0.40 (21 %) |
| 10 (LEO-600 S, FRF 3) | 50 % | 0.30 / 0.58 / 0.88 | 0.40 / 0.75 / 1.05 (53 %) | 0.27 / 0.55 / 0.85 (50 %) |
| 14 (LEO-1200 S, FRF 1) | 20 % | 0.11 / 0.30 / 0.52 | 0.22 / 0.45 / 0.70 (26 %) | 0.05 / 0.15 / 0.35 (19 %) |
| 14 (LEO-1200 S, FRF 1) | 50 % | 0.40 / 0.78 / 1.09 | 0.40 / 0.73 / 1.00 (58 %) | 0.25 / 0.48 / 0.74 (53 %) |
| 15 (LEO-1200 S, FRF 3) | 20 % | 0.05 / 0.19 / 0.41 | 0.10 / 0.30 / 0.50 (21 %) | 0.05 / 0.20 / 0.37 (19 %) |
| 15 (LEO-1200 S, FRF 3) | 50 % | 0.31 / 0.60 / 0.90 | 0.37 / 0.75 / 1.03 (53 %) | 0.29 / 0.55 / 0.80 (50 %) |

With load-following interference 34 of the 48 values lie within a factor of 1.5 of Huawei's, at
about 50 % RU all eight medians within 30 % (0.72 to 1.29 times); with every beam always on, 33
of 48. In Huawei's LEO results with reuse 1, a beam delivers the same throughput per used
resource (the median over the RU) at both loads, within 5 %. Full interference has this property
(-13 to +17 %), at a level 31 to 50 % below Huawei's; load-following interference agrees at 50 %
RU but gives 1.45 to 1.9 times Huawei's medians at 20 % RU, where most neighbouring beams are
idle. With reuse 3, where the nearest beams on the same frequency are farther away, full
interference gives 0.78 to 1.33 times Huawei's medians. Huawei did not document its receiver,
fading and interference modelling. One possible reason for its higher level at full load: if
every beam reached the user over its own channel, an MMSE-IRC receiver and frequency-selective
scheduling could gain there; over the shared satellite channel they cannot. The GEO runs stop short of the RU target (16 % and 36 to 41
%), since their short calibration runs see few round trips of 541 ms, and their first
transmissions fail 26 to 34 % of the time with load-following interference: the CSI is 541 ms
old, and whether a neighbour beam transmits changes faster than that.

Nomor's case 14 (Table 6.1.1.3-2: 16 HARQ processes, 16 ms one way, 20 % RU): 0.20 / 0.31 /
0.44 Mbit/s against Propagon 0.25 / 0.50 / 0.80 (load interference) and 0.05 / 0.20 / 0.35
(full interference). Variants of case 9 at 20 % RU (load interference): with every user LOS the
spectral efficiency of the used resources rises from 0.66 to 0.78 bit/s/Hz (the 4 % NLOS users,
16 dB clutter loss, take a large share of the slots); without fast fading it is 0.73; 16 HARQ
processes against the 30-slot round trip cut the median per-file throughput from 20.1 to 13.9
Mbit/s (a user can fill at most 16 of every 30 slots), while the served throughput stays set by
the offered load.

Known limits: one satellite (no inter-satellite interference, no handover between satellites
or beams); no HAPS cells; downlink only; one user per beam and slot (wideband allocation); MCS and HARQ from
the System link abstraction with chase combining; static users (3 km/h handheld fading, no
satellite motion: beams and users are fixed during a run); per-beam bandwidth as proposed by
Nomor; no feeder-link impairments other than the delay (as Table 6.1.1.1-7 NOTE 1).

### Changes in the channel model

* `propagon.isac`: UAV targets now get the TRP-UAV links of TR 38.901 Table 7.9.3-2, i.e. the
  TR 36.777 aerial links (before: `NotImplementedError`), and since the 6G radio study below also
  the UE-UAV links. UAV-UAV links are not modelled.
* `propagon.scenarios.tr36777`: UMa-AV, UMi-AV and RMa-AV (TR 36.777 Annex B: LOS probability,
  path loss and shadow fading for aerial UEs from 1.5 to 300 m, K-factor 15 dB above the aerial
  height) and `aerial_scenario`.

Examples: `examples/system/09_sensing.py` (`--quick`, `--jobs`; writes
`docs/system-sensing.json`, about 10 minutes on 4 cores) and `examples/system/10_satellite.py`
(writes `docs/system-satellite.json`, about 7 minutes). Tests: `tests/test_system_sensing.py`,
`tests/test_system_satellite.py`, `tests/test_tr36777.py`.

System 2.0 is complete with this module.

## System 3.0, module 1: energy and AI-RAN (System 2.1)

```python
from propagon.system import energy as E
from propagon.system import ai_ran as A

# TR 38.864 power model and the energy of a run
model = E.PowerModel(category=1)                 # Table 5.1-3 Set 1: deep 1, light 25, micro 55, DL 280, UL 110
run = E.nes_run("light", txru=32)                # TR 38.864 Set 1 network, 32 of 64 TxRUs, 2 s (~2 min)
base = E.nes_run("light")                        # same users, channels and files
e1 = E.energy(run["activity"], run["kinds"], model)
e0 = E.energy(base["activity"], base["kinds"], model, E.CommonSignals(ssb_period_ms=20))
print(E.saving(e1, e0), e0.summary())            # energy saving gain, time and energy per power state
print(E.saving(E.energy(base["activity"], base["kinds"], model, E.CommonSignals(160)), e0))   # SSB every 160 ms

ev = E.evaluate_38864(processes=4)               # the 34 runs of the TR's Set 1 evaluation (~25 min)
rows = E.compare_38864(E.case_values(ev))        # every company result next to Propagon

# TR 38.843 AI beam management
res, net = A.bm_case1(n_train=20000, set_b=8, processes=4)    # best of 32 beams from 8 measured
print(res.summary(), A.compare_38843(res))
res2, _ = A.bm_case2(set_b=8, processes=4)       # best beam 80 ms ahead from 4 past measurements
```

The first module of System 3.0 adds what an operator's network digital twin needs beyond
throughput: how much energy the base stations use, and AI in the RAN. Both rebuild a 3GPP study
and compare with the companies' results in it.

### Network energy savings (TR 38.864)

`propagon.system.energy` follows the Rel-18 study on network energy savings for NR, TR 38.864
V18.1.0.

* **Power model** (clause 5.1, `PowerModel`): the relative power of the five BS states (deep,
  light and micro sleep, active downlink and uplink) of Tables 5.1-2 and 5.1-3 for BS
  Categories 1 and 2 and reference configurations Sets 1 to 3, the transition times and
  additional transition energies of light and deep sleep (Table 5.1-4), and the scaling of
  clause 5.1.2: P_DL = P_static + s_a [A (P_DL,ref - P_static) + s_f s_p / eta (1 - A)(P_DL,ref -
  P_static)] with A = 0.4 and P_static the micro sleep power (optional forms: A = 0.1 or 0.7,
  1.5 P3, eta = 0.76 below s_f s_p = 0.5, the multiplicative formula). s_f is the occupied share of
  the bandwidth in each symbol, s_a the share of active TxRUs, s_p the power ratio per TxRU. The
  tables are read from the TR's own docx by `tools/extract_38864.py` (`data/nes_38864.json`).
  `deepest` limits the sleep states, as some companies assume.
* **Energy of a run** (`energy`): every OFDM symbol of every cell from the slot activity that
  `DuplexSimulation` now records (PRBs per slot and direction, kept TxRUs, power offset):
  downlink symbols carry the cell's PRBs plus the common signals, uplink symbols are received
  when PUSCH is scheduled, for PUCCH HARQ feedback after downlink data and at random-access
  occasions. Every idle stretch, also across slots, goes to the cheapest sleep state it is long
  enough for (gap at least T, paying E): the BS is assumed to know the whole timeline, as in the
  companies' symbol-level evaluations. `EnergyReport` gives energy, mean power, and time and
  energy per state; `trace` gives one cell's power per symbol.
* **Common signals** (`CommonSignals`): SSB bursts of 1 to 8 blocks at the TS 38.213 V19.5.0
  clause 4.1 positions (Case C at 30 kHz: symbols {2, 8} + 14 n), 4 symbols on 20 RBs each, with
  any period; optional SIB1, CSI-RS / TRS and RACH occasions.
* **Network** (`nes_scenario`, `nes_run`): Annex B Set 1, urban macro with 7 sites x 3 cells and
  wrap-around, ISD 500 m, 4 GHz, 100 MHz at 30 kHz, DDDSU with S = 10:2:2, 8 x 8 x 2 elements in
  4 x 8 TxRUs per polarization at 55 dBm, 80 % indoor users with low-loss walls, 10 users per
  cell, downlink FTP model 3 with 0.5 Mbyte files. TxRU reduction (`tx_ports`, `txru_subset`)
  switches off whole rows and columns of the TxRU grid and keeps the power per TxRU (total power
  scales with the TxRUs, as Table 6.3.1.2-1 assumes); power reduction (`dl_power_offset_db`)
  lowers every PRB; cell DTX (`cell_dtx`, `cell_active`) masks slots. Loads (`NES_LOADS`) are
  calibrated to the resource utilizations of the Samsung results, 2, 7.5, 24 and 42 % (Table A-1
  scenarios very low, low, light and medium).
* **Comparison** (`evaluate_38864`, `case_values`, `compare_38864`, `reference_38864`): 235
  company results of Set 1 from Tables 6.1.1.2-2 (number of SSBs, Samsung), 6.1.1.2-3 (SSB / SIB1
  period: Intel, CATT, Fujitsu, Ericsson, vivo, Nokia, Spreadtrum, Qualcomm), 6.3.1.2-1 (TxRU
  reduction) and 6.4.1.2-1 (power reduction), each with the baseline and scheme the company
  describes (for example Intel: one SSB, SIB1 every 40 ms, RACH; Ericsson: SIB1 every 160 ms;
  CATT: CSI-RS every 10 ms when users are present). A row is *in range* when Propagon lies between
  the lowest and highest company result for the same technique, parameter, load and category,
  and *close* when it is within 2 points or 25 % of the company's own value (many results have
  no other company to compare with).

Result (4000 slots = 2 s per run, seed 1, 34 runs, about 25 minutes on 4 cores):

| Technique | Results | In range | Close | Either | Median difference |
|---|---|---|---|---|---|
| SSB / SIB1 period | 71 | 6 | 18 | 20 | 9.5 points |
| Number of SSBs | 96 | 20 | 87 | 91 | 0.7 points |
| TxRU reduction | 33 | 16 | 18 | 25 | 6.3 points |
| Power reduction | 35 | 15 | 17 | 24 | 3.2 points |

160 of the 235 results are in range or close. Where a company states its assumptions in full,
Propagon matches: at zero load with Category 1, SSB every 80 / 160 ms saves 52 / 74 % against
Ericsson's 49 / 73 % (one SSB), 76.8 % against vivo's 78.8 %, and Spreadtrum's light-sleep-only
29.0 % against 23.8 %; Spreadtrum's micro-sleep-only Category 2 gives 8.9 % against 9.3 %.
Category 1 SSB period results are in range or close for 19 of 27. Category 2 is close for only 1
of 44: its light sleep needs a 640 ms gap, so with any traffic or a 20 ms SSB baseline Propagon's
Category 2 BS can only use micro sleep and saves 2 to 10 %, as Spreadtrum's stated assumption
gives, while Fujitsu (18 to 32 %) and Nokia (40 to 84 %) report much more without saying which
states they use.

TxRU and power reduction lose more user throughput in Propagon than the companies report (median
UPT loss 24 % against 6 % over the rows that give one): with 32 TxRUs the beamforming gain and
the total power both drop by 3 dB, the light-load users are noise-limited at the cell edge, and
the longer transmissions eat into the sleep time. So the TxRU savings are lower than most
companies' (for example 18 % against Intel's 26 % at light load), and power reduction saves
more than some companies at light load (16 % at -6 dB against DCM's 7 %) and less than Intel.

Cell DTX (A-4) is simulated but not compared, since the companies' cell DTX baselines use UE
C-DRX, which Propagon does not model. With all cells on for 10 of every 20 ms it saves nothing
(-1 to -2 % at low and light load) and costs 52 to 67 % of the user throughput: light sleep
already fills the idle gaps without DTX, deep sleep needs 50 ms, and the aligned cells interfere
more while they are on.

### AI beam management (TR 38.843)

`propagon.system.ai_ran` follows the beam management use cases of the Rel-18 study on AI/ML for
the NR air interface, TR 38.843 V19.0.0 clause 6.3, on the datasets of
`propagon.ai.beam_dataset` (Table 6.3.1-1: UMa, ISD 200 m, 30 GHz, 80 MHz at 120 kHz, 32 gNB
beams in 8 azimuths x 4 zeniths, 8 UE beams; L1-RSRP of each Tx beam with its best Rx beam,
reported in 1 dB steps).

* **BM-Case1** (`bm_case1`): spatial prediction, the best of the 32 beams (Set A) from the
  L1-RSRP of 8 or 4 fixed beams (Set B, `set_b_beams`), 80 % indoor static users.
* **BM-Case2** (`bm_case2`): temporal prediction, the best beam 80 ms ahead from the last 4
  measurements, 80 ms apart, of all 32 beams or of 8, outdoor users at 30 km/h on the TR's
  trajectories.
* **Model** (`BeamPredictor`): a NumPy MLP (two hidden layers of 256, ReLU) built from the
  `propagon.link.nn` layers, trained with Adam on softmax cross-entropy; input the measured
  RSRPs relative to the strongest plus its level. KPIs as the TR: Top-1 and Top-2/1 accuracy,
  average L1-RSRP difference of the predicted beam, the non-AI baseline (option 2: best beam of
  Set B), reference-signal overhead reduction 1 - N/M.
* **Comparison** (`reference_38843`, `compare_38843`): every company result of the TR's
  evaluation workbooks (Tx beam, basic: BM-Case1 220 rows, BM-Case2 231 rows; read by
  `tools/extract_38843_bm.py` into `data/ai_bm_38843.json`), as the range of the companies with
  the same Set A and Set B sizes.

Result (BM-Case1: 20,000 training and 5,000 test users; BM-Case2: 4,000 and 1,000 users with
every window of 5 snapshots a sample; 30 epochs, seed 1, about 5 minutes on 4 cores):

| Case | Set B | Top-1 AI | Top-1 companies (median) | Top-2/1 | L1-RSRP diff | Top-1 non-AI |
|---|---|---|---|---|---|---|
| BM-Case1 | 8 | 67.0 % | 46.4 to 96.9 % (79.5) | 86.0 % | 0.80 dB | 21.5 % |
| BM-Case1 | 4 | 51.0 % | 33.1 to 76.4 % (60.5) | 69.1 % | 3.38 dB | 11.4 % |
| BM-Case2 | 32 | 69.1 % | 47.2 to 96.6 % (72.3) | 88.3 % | 0.26 dB | 54.1 % |
| BM-Case2 | 8 | 60.8 % | 55.6 to 93.4 % (73.5) | 80.1 % | 1.25 dB | 17.8 % |

15 of the 16 values lie inside the companies' range. Outside: the non-AI Top-1 of BM-Case1 with 8
beams (21.5 % against at least 22.7 %). AI prediction gains 45 and 40 points of Top-1 over the best
measured beam in BM-Case1, and 15 and 43 points in BM-Case2 with 32 and 8 beams.

These results replace those of the releases up to 9.0.0, where the transmit beams of `beam_dataset`
were mirrored and pointed above the horizon: 75.5, 54.5, 79.4 and 61.7 % with AI, and 41.8, 24.2, 80.3 and
37.7 % without.

Known limits: one gNB per dataset sample (no inter-cell interference in the RSRP), no
measurement error beyond the 1 dB reporting step (`error_db` adds one), fixed Set B patterns,
a plain MLP (the companies used CNNs and LSTMs of many sizes), no generalization tests across
scenarios. The energy model sees only what the slot loop schedules: no UE DRX, no wake-up
signals, and sleep chosen with knowledge of the future.

### Changes elsewhere in System

* `DuplexSimulation`: `cell_active` (slots in which a cell may schedule), `tx_ports` and
  `port_power` (TxRU subsets with the power per TxRU kept or the total kept),
  `dl_power_offset_db`; `DuplexResult.activity` records PRBs per slot and cell in both
  directions. Uplink CSI and the first downlink CSI now use the kept ports (they used the full
  array).

Examples: `examples/system/11_energy.py` (`--quick`, `--jobs`, `--reuse`; writes
`docs/system-energy.json`) and `examples/system/12_ai_ran.py` (`--quick`; writes
`docs/system-ai-ran.json`). Tests: `tests/test_system_energy.py`, `tests/test_system_ai_ran.py`.

## System 3.0, module 2: scale (System 2.2)

```python
from propagon.system import BatchedAbstraction, Campaign, snapshot_throughput

# The MIESM abstraction for whole arrays: same numbers as MIESMAbstraction, on NumPy, PyTorch or CuPy
B = BatchedAbstraction()                         # uses the active backend (propagon.set_backend)
eff = B.effective_sinr(sinr, qm)                 # sinr (B, N) linear, qm (B,): (B,) linear
p = B.bler(eff, mcs, tbs, n_re)                  # (B,)
mcs, tbs, eff_db = B.select_mcs(sinr, n_prb=24)  # link adaptation for every row
th = snapshot_throughput(sinr_prb)               # full-buffer rates of very many users

# A campaign: every combination of the grid, 4 seeds each, cached and resumable
c = Campaign("propagon.system.energy:nes_run", dict(load=["low", "light"], txru=[64, 32]),
             replicas=4, root_seed=7, fixed=dict(n_slots=4000), cache="results/")
res = c.run("process", workers=4)                # same results with any number of workers
c.write_slurm("cluster/", partition="compute")   # campaign.json + campaign.sbatch (job array)
# on the cluster: sbatch cluster/campaign.sbatch; later: c.collect()
```

The second module of System 3.0 is about running large evaluations: many users, many drops,
many configurations, on a laptop or a cluster, with results that do not depend on how the work
was split.

* **Batched abstraction** (`BatchedAbstraction`): the MIESM effective SINR, the
  finite-blocklength BLER per code block and link adaptation of `MIESMAbstraction`, evaluated
  for whole arrays of transport blocks or users at once (ragged allocations through a mask). The
  BICM capacity and dispersion curves sit on a uniform SNR grid, so the lookup is index
  arithmetic, and the inverse uses `searchsorted`; the same code runs on the Propagon compute
  backends (NumPy; PyTorch or CuPy on a GPU through `propagon.set_backend`). The NumPy path is
  checked against the scalar abstraction; the PyTorch and CuPy paths are written but were not
  run here (no GPU or PyTorch in the test environment).
* **Snapshots** (`snapshot_throughput`): full-buffer rates from the per-PRB SINR of every user,
  in chunks, for coverage and capacity maps of whole cities. `drop_geometry` is one drop of a
  preset network with geometry, coupling gain and rates: a cheap campaign job.
* **Campaigns** (`Campaign`, `Job`, `job_seed`): a grid (every combination of parameter
  lists, or a list of keyword sets) times replicas, for any importable function. Each job's seed
  is NumPy `SeedSequence(root_seed)` spawned with a hash of the job's sorted parameters and its
  replica number: it does not depend on the job's position, the other jobs or the number of
  workers. Backends: serial or local processes; for clusters, `write_slurm` writes the campaign
  as JSON and a SLURM job-array script that runs `python -m propagon.system.run_job run
  campaign.json $SLURM_ARRAY_TASK_ID`, one result file per job. Result files are written
  atomically, so an interrupted campaign resumes where it stopped (`done`, `collect`).

Result (`examples/system/13_scale.py`, 4 cores):

* Batched abstraction against the scalar one, 20,000 random transmissions: effective SINR equal
  to 2e-15 (relative), BLER to 3e-14, the same MCS for every one of 2,000 link adaptations;
  46 times faster for the effective SINR, 5 times for the BLER (its code-block segmentation stays
  scalar per distinct TBS), 20 times for link adaptation, all on one CPU core with NumPy.
* A million users with 24 PRBs each: link adaptation, BLER and rate in 5.9 s.
* A campaign of 8 TR 38.864 network runs (System 2.1 `nes_run`: two loads x 64 / 32 TxRUs x 2
  replicas, 400 slots each): 69.8 s on one process, 37.8 s on two (1.85x), 28.0 s on four
  (2.5x; each run slows from 8.7 to 9.7 s when four share the memory bandwidth, and 8 jobs on 4
  workers leave the last round half idle). The PRB activity and throughput of every run are
  bit-identical on 1, 2 and 4 processes.
* Resume: with half the jobs in the cache the campaign runs only the other half (15.3 s) and
  returns the same results. SLURM: the job-array script is written, two array tasks run through
  the command line give the same results as the local runs, and `collect` finds them.

Known limits: the slot-level simulators still decode one transport block at a time (the
abstraction is a small part of their run time; channel generation and CSI dominate); no Dask or
Ray backend (a SLURM array or local processes); results must be picklable; the GPU paths of the
batched abstraction are untested here.

Examples: `examples/system/13_scale.py` (`--quick`; writes `docs/system-scale.json`). Tests:
`tests/test_system_scale.py`.

## System 3.0, module 3: radio digital twin (System 2.3)

```python
from propagon.system import twin

d = twin.fetch_powder("~/.cache/propagon/powder")            # POWDER outdoor RSS dataset, 292 MB
data = twin.load_powder(d / "separated_data/all_data/single_tx.json")
noise = twin.powder_noise_floors(d / "separated_data/all_data/no_tx.json")
surface = twin.SurfaceModel.from_geotiff(d / "corrected_dsm.tif", west=427300, south=4511270,
                                         east=430700, north=4514140, step=4)   # 0.5 m LiDAR -> 2 m

tw = twin.RadioTwin(surface, fc=462.7e6, noise=noise)
tw.fit(train)                          # calibrate on measurements (links at the noise floor censored)
tw.update(new_measurements)            # live: residual kriging per receiver; new receivers join
rss = tw.predict(tx, rx, sites)        # dBm, noise floor included
m = tw.radio_map("cnode-ustar-dd-b210", rx_xy, gx, gy)
(e, n), cost = tw.localize({"cnode-ustar-dd-b210": -71.5, ...}, maps, gx, gy)
```

The third module of System 3.0 builds a radio digital twin of a real network and checks it
against that network's own measurements. Unlike the other System modules there is no 3GPP or
ITU-R evaluation to compare with: the reference is the measured data.

* **The map** (`SurfaceModel`): any projected GeoTIFF surface model, buildings and trees
  included. Blocks of cells keep their highest value, so thin buildings survive downsampling;
  the bare ground is a grey-level opening of the surface (60 m window).
* **The sites**: every receiver by name, with its position, its antenna height (fixed receivers
  2 m above the surface at their position, so on the roof or wall the map shows; mobile receivers,
  the campus shuttles, 3 m above the ground) and its noise floor measured with no transmitter on.
* **The propagation model** (`RadioTwin`): received power = site offset - slope x log10(distance)
  - w_diff x Bullington diffraction loss over the surface profile (ITU-R P.526 eqs. 49 to 57,
  vectorized as `bullington_batch`) - w_clutter x the length of the direct ray that runs below the
  surface, capped at 200 m. The site offset absorbs the uncalibrated receiver gain. Predictions
  are power sums with the noise floor.
* **Calibration** (`fit`): least squares on the links at least 3 dB above their floor; links at
  the floor are censored (when the model predicts them clearly above the floor they join the fit
  at the floor). The baseline `model="log-distance"` fits an offset and a slope per site, nothing
  else.
* **Live updates** (`update`): the residuals of new measurements go to a Gaussian process per
  fixed receiver, over the transmitter position, with an exponential covariance fitted to the
  residuals' variogram (newest 4,000 kept, kriging from the 32 nearest). A receiver that was not
  there at calibration joins the twin from its first 20 measurements above its floor.
* **Uses**: radio maps per receiver (`radio_map`), and maximum-likelihood transmitter
  localization from the RSS at many receivers (`localize`), with the transmitter's power unknown
  (a common offset estimated at every grid point).

### The network: POWDER, University of Utah

The POWDER outdoor RSS dataset (Mitchell, Baset, Kasera, Bhaskara, Zenodo
[10.5281/zenodo.10962857](https://doi.org/10.5281/zenodo.10962857), CC BY 4.0): handheld 1 W
transmitters at 462.7 MHz carried on foot, by bike and by car around the Salt Lake City campus,
received by up to 25 receivers on rooftops, walls, poles and campus shuttles. RSS values are
uncalibrated (relative to each device). Propagon uses its 5,006 single-transmitter samples
(106,371 links, 37 receiver names including the shuttles; April, July and November 2022), the
46 no-transmitter samples for the noise floors (-97 to -73 dBm), the dataset's own train/test
splits and its 0.5 m LiDAR surface model (State of Utah), read at 2 m.

Result (`examples/system/14_twin.py`, about 2 minutes on one core). RMSE in dB of the predicted
RSS on the test links at least 3 dB above the floor; in brackets, all test links:

| Split (train / test samples) | log-distance per receiver | twin (map) | live twin (map + kriging) |
|---|---|---|---|
| random (3,301 / 826) | 7.01 (6.42) | 6.36 (5.90) | 5.15 (5.80) |
| spatial grid (3,461 / 666) | 7.17 (6.63) | 6.46 (6.00) | 5.91 (6.20) |
| seasonal: April and July / November (4,138 / 351) | 8.06 (7.75) | 7.38 (7.15) | 6.57 (7.17) |
| transport: on foot or bike / by car (3,248 / 879) | 8.58 (8.02) | 8.21 (7.78) | 7.66 (7.70) |

* The map is worth 0.4 to 0.7 dB over a per-receiver log-distance fit. The fitted weights are
  small (0.16 of the Bullington loss, 0.045 dB per metre of clutter): at 462.7 MHz the signal
  diffracts and scatters around most campus buildings, and the samples are weighted to
  open walkways.
* The kriged residuals are worth another 0.6 to 1.2 dB on the links above the floor: what is
  left after the map is mostly location-specific (variogram ranges mostly 10 to 170 m per receiver) and
  repeats from one walk to the next. On links at the floor the live twin is slightly worse
  (it learns only from links above the floor, so it pushes predictions up).
* Seasonal: 1,404 November test links are at receivers not in the training months and are left
  out. By car the error grows by 1.5 to 2 dB for every model (vehicle body loss and the antenna
  inside the car are not in the map).

A live network, fitted on April and then fed July and November in time order, 200 samples at a
time, each batch predicted before it is added: RMSE over the 19 batches 7.9 dB with the April
twin, 6.7 dB with the live twin on the same receivers, and 5.5 dB on the 25 receivers (6 of them shuttles) that
only appear from July, which the April twin (12 receivers) cannot predict at all.

Transmitter localization from the 25 fixed receivers (20 m grid, transmitter power unknown),
error in metres, median / mean / 90th percentile:

| Method | random split | spatial grid split |
|---|---|---|
| strongest receiver | 245 / 311 / 637 | 291 / 372 / 753 |
| weighted centroid | 226 / 283 / 593 | 263 / 343 / 806 |
| log-distance maps | 148 / 232 / 457 | 170 / 294 / 671 |
| twin maps | 135 / 209 / 402 | 173 / 274 / 549 |
| live twin maps | 95 / 163 / 371 | 153 / 204 / 373 |

The dataset's authors published learned localization results on these splits; their paper was
not reachable from the build environment, so Propagon's numbers are not compared with them here.

Known limits: one frequency (the measurements are at 462.7 MHz only); no antenna patterns
(receiver antennas differ and are absorbed in the per-site offset and slope); the censoring is
an approximation (a few percent bias in the fitted weights on synthetic data); the shuttles get
no residual field (they move); transmitters carried in cars are modelled as on foot.

Examples: `examples/system/14_twin.py` (`--data DIR`, `--quick`; downloads the dataset on first
use and writes `docs/system-twin.json`). Tests: `tests/test_system_twin.py` (synthetic city:
parameter recovery under censoring, kriging, new receivers, shuttles, localization, the dataset
reader).

## System 3.0, module 4: 6G evaluation and ns-3 (System 3.0)

```python
from propagon.system import imt2030, ns3

req = imt2030.requirements()                     # TR 38.914 clause 5.1: the IMT-2030 requirements
r = imt2030.evaluate_imt2030("DenseUrban-7GHz-128T", drops=1, n_slots=300, warmup=100)
pk = imt2030.peak_rate(layers=8, qm=10, bandwidth_hz=100e6, scs_hz=30e3, direction="DL")
rows = imt2030.scorecard(se={"DenseUrban-7GHz-128T": dict(avg=r.avg, p5=r.p5)}, peak={"DL": pk})

ns3.export_network(lb, "run/")                   # a link budget's network and users -> run/scenario.txt
ns3.write_program("ns-3/scratch/")               # the 5G-LENA program, propagon-network.cc
# in ns-3: ./ns3 run "propagon-network --scenario=run/scenario.txt --output=run/results.txt"
cmp = ns3.compare(lb, ns3.read_results("run/results.txt"))
```

The last module of System 3.0 evaluates Propagon networks against the 6G requirements and runs
them in ns-3.

### IMT-2030 requirements and scorecard

This module was written before the ITU-R published its IMT-2030 reports (M.2576, M.2577 and M.2578,
December 2026). The evaluation that follows those reports is [`propagon.imt2030`](imt2030.md). 3GPP's 6G study report TR 38.914 V20.1.0 (Release 20)
reproduces the requirements in clause 5.1 and the deployment scenarios in clause 4.
`tools/extract_38914.py` reads both from the report (and the peak-rate constants from TS 38.306
V19.5.0 clause 4.1.2) into `data/imt2030_38914.json`; `requirements()` and `scenario_38914()`
return them. Most are three times the IMT-2020 values: average spectral efficiency 27 / 23.4 / 9.9
bit/s/Hz/TRxP (indoor hotspot / dense urban / rural, downlink), 5th percentile 0.9 / 0.675 / 0.36
bit/s/Hz, 5th percentile user data rate 300 Mbit/s (dense urban), area traffic capacity 40
Mbit/s/m² (indoor hotspot), peak spectral efficiency 60 / 30 bit/s/Hz and peak data rate 36 / 18
Gbit/s (over 600 MHz), and new sensing requirements (urban macro: detection probability 95 %,
false alarms 5 %, 5 m horizontal, 8 m vertical, 4 m/s).

The system-level cases (`IMT2030_CASES`) keep the IMT-2020 method of System 1.2
(`evaluate_se`: full buffer, multi-user MIMO from SRS, Report ITU-R M.2412 normalization and
overhead) and the TR 38.914 layouts, which are the IMT-2020 ones, with 6G carriers and arrays:

| Case | Layout | Carrier | BS array (ports) | UE | Layers | Bandwidth for rates |
|---|---|---|---|---|---|---|
| InH-7GHz-64T | 12 TRxPs, 120 m x 50 m | 7 GHz | 4 x 8 x 2 (64) | 4 ports | 16 | 400 MHz |
| DenseUrban-7GHz-128T | macro ISD 200 m | 7 GHz | 16 x 8 x 2, TXRUs of 2 elements (128) | 4 ports | 16 | 400 MHz |
| DenseUrban-4GHz-128T | macro ISD 200 m | 4 GHz | 16 x 8 x 2 (128) | 4 ports | 16 | 300 MHz |
| Rural-4GHz-128T | ISD 1732 m | 4 GHz | 16 x 8 x 2 (128) | 4 ports | 16 | 300 MHz |

TR 38.914 allows up to 2304 BS elements at 7 GHz and 8 UE elements; 8-port UEs and 24 layers
did not fit in the 15 GB of the build machine. The simulated band is 20 MHz; spectral efficiency
does not depend on it, and the data rates and the area traffic capacity use the aggregated
bandwidth (TR 38.914 forbids scaling from a different bandwidth only for those, NOTE 2 of
clause 5.1). `peak_rate` is the TS 38.306 formula; `sensing_check` compares the TR 38.765
drone sensing results of System 2.0 with the sensing requirements; `relative_energy` gives the
TR 38.864 energy at low loads relative to full load (System 2.1); `scorecard` collects them.

Result (`examples/system/15_imt2030.py`: one drop of 10 users per TRxP, 300 slots after 100 of
warm-up, downlink, SRS channel estimates). Requirement / Propagon, met in bold:

| Requirement (TR 38.914, DL) | Indoor hotspot, InH-7GHz-64T | Dense urban, DenseUrban-7GHz-128T | Dense urban, DenseUrban-4GHz-128T | Rural, Rural-4GHz-128T |
|---|---|---|---|---|
| Average SE (bit/s/Hz/TRxP) | 27 / 16.97 | 23.4 / 19.31 | 23.4 / 19.77 | 9.9 / **19.12** |
| 5th percentile user SE (bit/s/Hz) | 0.9 / 0.678 | 0.675 / 0.631 | 0.675 / **0.712** | 0.36 / **0.547** |
| 5th percentile user data rate (Mbit/s) | | 300 / 252 (400 MHz) | 300 / 214 (300 MHz) | |
| Area traffic capacity (Mbit/s/m², 400 MHz) | 40 / 13.6 | | | |
| Mean layers per slot | 12.2 | 14.1 | 14.2 | 12.6 |

The NR configurations of the IMT-2020 evaluation (System 1.2, 32 and 64 ports, up to 12 layers)
reach 12.4 (indoor hotspot), 12.9 and 16.7 (dense urban) and 7.0 to 14.4 bit/s/Hz/TRxP (rural):
with 128 ports and 16 layers the dense urban spectral efficiency grows by 16 to 18 %, the rural one
by a third, and only rural meets the IMT-2030 values. The indoor hotspot stays far below 27: its 12
TRxPs are 20 m apart in an open room, so inter-TRxP interference limits it, which more ports at
one TRxP do not remove. The requirements assume 6G techniques the IMT-2020 method does not
include (larger arrays, more layers, multi-TRxP coordination); Propagon's scorecard shows how far
an NR-style system with 6G carriers and 128 ports gets.

Peak rates by TS 38.306 (100 MHz at 30 kHz, 273 PRBs, R_max 948/1024, overhead 0.14 DL / 0.08
UL): NR's largest configuration, 8 layers of 1024QAM, gives 58.4 bit/s/Hz (35.1 Gbit/s over 600
MHz), just under the 60 required; uplink with 4 layers of 256QAM 25.0 (30 required). 12 downlink
layers (87.6) or 1024QAM in the uplink (31.3) meet them.

Sensing (System 2.0, TR 38.765 Baseline 1 with 9 TRPs fused): detection 99.6 %, false alarms 0,
horizontal 0.84 m, vertical 0.38 m, velocity 0.62 m/s (90th percentiles): all five urban macro
sensing requirements are met (one TRP alone misses the detection probability). TR 38.765's drone
targets and metrics are 3GPP's, not ITU-R's, which has no sensing evaluation method yet.

Energy (System 2.1, TR 38.864 Set 1, Category 1 power model): the network uses 16 % of its
full-load energy with no traffic, 18 % at 1.8 % resource utilization, 24 % at 7 % and 42 % at 24 %.
TR 38.914 has no numeric energy requirement.

### ns-3 export

`export_network` writes the cells (position, sector bearing, power), the users (position,
serving cell) and the radio configuration (carrier, bandwidth, numerology, TR 38.901 scenario,
antenna panel, noise figures, traffic) of a `LinkBudget` to a plain-text `scenario.txt`.
`write_program` writes `NS3_PROGRAM`, a program for ns-3 with the 5G-LENA NR module (checked
with ns-3.49 and 5G-LENA v5.3) that builds the same network on ns-3's own TR 38.901 channel,
attaches every user (`attach`: 5G-LENA initial access by default, or the strongest cell by
ns-3's large-scale loss, or the cell Propagon chose), runs full-buffer downlink UDP and writes
every user's mean downlink data and control SINR and throughput. `read_results` reads them,
and `compare` puts ns-3's SINR distribution next to Propagon's over many draws of the same users
(ns-3 draws its own LOS states and fading, so the comparison is statistical).

Result (`examples/system/16_ns3.py`): TR 38.901 urban macro, 7 sites and 21 sectors, ISD 500 m,
3.5 GHz, 20 MHz, 46 dBm, one 3GPP element per sector (12° downtilt), 10 outdoor users per
sector, no wrap-around. ns-3: 2 runs of 210 users, control-channel SINR (every cell transmits
it in every slot, so it is the full-load SINR). Propagon: the same users, 20 link budgets with
LOS states and shadow fading drawn anew, full-load SINR, strongest-cell attachment.

| DL SINR (dB) | 5 % | 10 % | 25 % | 50 % | 75 % | 90 % | 95 % |
|---|---|---|---|---|---|---|---|
| no shadow fading: Propagon | -1.15 | 0.24 | 2.80 | 8.21 | 15.06 | 20.03 | 24.18 |
| no shadow fading: ns-3 | -1.79 | -0.57 | 2.50 | 7.23 | 15.53 | 24.58 | 28.55 |
| shadow fading: Propagon | -1.66 | -0.27 | 2.43 | 7.46 | 15.38 | 20.85 | 24.33 |
| shadow fading: ns-3 | -1.37 | 0.06 | 3.18 | 8.03 | 15.19 | 23.89 | 30.17 |

* Up to the 75th percentile the two agree within 1 dB. Above it ns-3 is 3 to 6 dB higher: ns-3
  draws the LOS state and shadow fading of every link on its own, so the three sectors of one
  site differ (median spread of the large-scale loss across a site's sectors 12.4 dB with shadow
  fading, 90th percentile 21 dB without), and a user near a site can be in LOS of its own sector
  and out of LOS of the two others. TR 38.901 draws the large-scale parameters per site, as
  Propagon does.
* ns-3 bug, worked around: `ThreeGppPropagationLossModel` stores a zero distance with a link's
  first shadow fading value, so the second evaluation sees a displacement of the whole link
  length and draws a new, independent value (stable from then on). 5G-LENA's initial access
  evaluates first, so users were attached by shadow fading the rest of the run does not see, and
  the 5th percentile SINR was -19.6 dB instead of -1.4 dB. The program evaluates every link twice
  before the initial access (`dump_pathloss=True` writes the loss at the start and the end of the
  run to check it is stable).
* ns-3's throughput (median 0.2 to 0.5 Mbit/s per user, mean 1.8) is reported in
  `docs/system-ns3.json` but not compared: one antenna element per sector, a 0.2 s measuring
  window and 5G-LENA's default RLC and scheduling are not a Propagon configuration.

Known limits: one panel per cell and single-panel UEs, one carrier, downlink full buffer;
ns-3 needs to be installed and built separately (`examples/system/16_ns3.py --ns3 PATH`, about
20 minutes for the four runs on 2 cores, 2 GB each).

Examples: `examples/system/15_imt2030.py` (writes `docs/system-imt2030.json`, about 30 minutes on
one core, 8 GB for the 128-port cases; `--quick` 5 minutes), `examples/system/16_ns3.py` (writes
`docs/system-ns3.json`). Tests: `tests/test_system_imt2030.py`.

## System 3.1: GPU and ray-traced networks (roadmap Phase 1, matching Sionna SYS)

```python
import propagon as pg
from propagon.system import (BatchedSimulation, RTNetworkChannel, rt_link_budget, rt_users,
                             rt_trajectory, network_map, optimize_sites, fair_power_allocation)

# many drops at once on NumPy or PyTorch (CPU or GPU), same physics as SystemSimulation
r = BatchedSimulation(lbs, n_slots=400, backend="torch", device="cuda", precision="single",
                      power_control="fair").run()
r.results()          # one SimulationResult per drop; r.pooled(), r.summaries()

# a network on ray-traced channels
scene = pg.city_grid(6, 6, seed=3)
ues = rt_users(scene, n=90, seed=1)                        # users outside buildings
lb = rt_link_budget(net, ues, scene=scene)                 # coupling, path loss, LOS from traced paths
r = BatchedSimulation([lb], channels=[RTNetworkChannel(lb)], n_slots=400).run()

traj = rt_trajectory(net, start, velocity=v, n_slots=2000, scene=scene, retrace_every=20)
r = BatchedSimulation.from_trajectory(traj).run()           # moving users, re-traced as they move
nm = network_map(net, surface, scene=scene)                 # SINR, best server, SE and rate maps
opt = optimize_sites(pg.DiffTracer(scene, fc=3.5e9), sites, users, fc=3.5e9)
```

**Batched loop** (`batched.py`). `BatchedSimulation` runs the downlink slot loop of
`SystemSimulation` for B drops as arrays: PF / round robin / max-rate on RBGs, delayed CSI,
eigen-beamforming, MMSE-IRC, HARQ (chase combining, retransmissions first, harq_rtt + 4
processes), OLLA and the MIESM abstraction (tables for every PRB count). It reuses
`SystemSimulation._setup` per drop with the same seeds, so results match the reference loop:
on 2 UMa drops (57 cells, 285 users, 200 slots) cell throughput 37.65 / 37.55 and 35.98 / 36.05
Mbit/s, BLER 0.117 in both, per-user correlation 0.9999; torch double equals NumPy exactly.
Speed on 4 CPU cores (no GPU available): reference 46 ms per slot and drop; batched NumPy
14 ms (1 drop) to 111 ms (8 drops, 2,280 users); torch single 9.5 to 50 ms, i.e. up to 46,000
user-slots/s, 7 times the reference. `fair_power_allocation` (proportional-fair power over RBs,
nested bisection) and `expected_goodput` / `network_utility` / `coverage_utility` are
differentiable in PyTorch.

**Ray-traced networks** (`rtnet.py`). `rt_link_budget` traces every site to every UE
(`RayTracer.trace_many`, default two reflections and diffraction) and returns a `LinkBudget`
whose coupling includes each sector's and UE's antenna pattern; `info["rt"]` keeps the paths.
`RTNetworkChannel` implements the `NetworkChannel` interface ray by ray (absolute delays,
per-path Doppler). `rt_trajectory` re-traces every `retrace_every` slots and rotates path
phases by Doppler in between. `network_map` uses `radio_map` with one site per cell and the
MIESM thresholds for SE and rate. `optimize_sites` maximises a proportional-fair utility of
non-coherent gains from `DiffTracer` with a normalised gradient step and a line search.

Results (`examples/system/17_gpu_rt.py`, writes `docs/system-gpu-rt.json`, about 3 minutes):

| Check | Result |
|---|---|
| 6 x 6 city, 9 cells, 90 users, 400 slots | RT 54.4 Mbit/s/cell, p5 1.96; TR 38.901 UMi on the same sites 48.6, p5 1.57; 59 % LOS |
| PF power control | p5 1.93 -> 2.28 Mbit/s for 4 % less cell throughput |
| SINR map, 8 m grid, 1,060 points | coverage 100 %, median 5.6 dB, p5 -1.1 dB |
| 3 users at 54 km/h for 1 s, re-traced every 10 ms | BLER 0.09, 0.09, 0.00 |
| Site placement, 3 sites, 8 steps | mean rate 0.90 -> 2.88 Mbit/s, p5 0.07 -> 0.49 Mbit/s |

**Against Sionna SYS 2.2.1** (`tools/compare_sionna_sys.py`, `docs/system-sionna-sys.json`;
studied from source, no code copied). Same 8 x 8 city: ray-traced gains at 160 points agree to
0.0015 dB median, 0.18 dB max, paths found at the same 87 points. 10 % BLER thresholds at 10 PRBs:
MIESM minus Sionna 0.50 dB median (1.33 max), Propagon Link minus Sionna 0.10 dB (0.82 max);
Sionna has no tables below MCS 3. OLLA on identical SINR traces: SE 4.10 / 4.03 at 31 dB,
2.03 / 1.96 at 12 dB, 0.20 / 0.004 at -4.9 dB (Sionna's lowest MCS fails there). Sionna's
1,140-user slot (scheduler + OLLA + abstraction per RE) takes 135 ms on the same CPU;
Propagon's full slot (with channel synthesis and MMSE-IRC) 39 ms on torch.

**Known limits.** Batched loop: downlink full buffer only. No GPU timings (no GPU on the build
machine). `from_trajectory` keeps the serving cell fixed. The site utility is piecewise
(paths appear and disappear), so the optimiser stops at a local optimum.

Tests: `tests/test_system_gpu_rt.py`.

## System 3.2: network planning and more RAN (roadmap Phase 3)

```python
from propagon.system import stochastic, planning, carriers, sidelink, mec

# Poisson networks and stochastic geometry
net = stochastic.poisson_network(density_per_km2=4.6, side_m=2500, sectors=3, seed=1)
ues = stochastic.poisson_users(net, n=net.n_cells * 10, seed=2)      # PPP or Thomas clusters
p = stochastic.ppp_coverage(T_db, density_per_km2=5, alpha=4, snr_1m_db=None, shadow_db=8)
checks = stochastic.coverage_check()                                  # closed forms vs Monte Carlo

# planning
nb = planning.neighbour_relations(lb)                                 # ANR-style relations
pci = planning.plan_pci(nb, net.site_of_cell, azimuths)               # no collision, no confusion
fp = planning.plan_frequencies(lb, n_channels=3)                      # fp.network has the new carriers
cp = planning.capacity_plan(lb, demand_mbps=2.0, target=0.95)         # which candidate sites to build

# carrier aggregation, dual connectivity
ca = carriers.carrier_aggregation(net, ues, [dict(fc=3.5e9), dict(fc=2.1e9)], ca_share=0.5, joint=True)
dc = carriers.dual_connectivity(macro, small_cells, ues)
sb = carriers.split_bearer(dc.mcg, dc.scg, file_bits=4e6, backhaul_ms=5)

# NR V2X sidelink Mode 2 and edge computing
r = sidelink.simulate_sidelink(sidelink.SidelinkConfig(scheme="sensing"), duration_s=8)
plan = mec.plan_offloading(lb, mec.Tasks())
res = mec.simulate_offloading(lb, mec.Tasks(), plan.offload)
```

**Poisson networks** (`stochastic.py`). `poisson_network` drops sites as a Poisson point
process (or a Matérn hard-core process with `min_distance`) on a wrapped square, with one or
three sectors, and returns an ordinary `Network`, so every System tool runs on it. Closed forms
for the downlink of a PPP network with Rayleigh fading and nearest-site association (Andrews,
Baccelli and Ganti 2011): coverage with and without noise, log-normal shadowing through the
displacement theorem, the multi-tier coverage of Dhillon et al. 2012, the mean rate and the
MISR. `ppp_coverage_mc` checks them by Monte Carlo and also gives the hexagonal lattice of the
same density.

**Planning** (`planning.py`). Neighbour relations from the users' measurements (cells within
6 dB of the serving cell for at least 2 % of a cell's users). PCIs = 3 N_ID(1) + N_ID(2)
(TS 38.211 7.4.2.1): one N_ID(1) group per site by DSATUR colouring of the distance-2 site
graph, then N_ID(2) per sector to cut mod-3 clashes between neighbours. Frequency planning by
greedy start, simulated annealing (single-cell and whole-site moves) and a greedy polish on the
sum of log2 SINR. Capacity planning picks candidate sites one at a time by the share of the
demand served, with a load-coupling model of the interference (cells interfere in proportion
to the resources they use), and stops when no site serves more.

**Carriers** (`carriers.py`). Carrier aggregation runs one link budget per carrier in one
`BatchedSimulation`; the primary carrier picks the serving cell, legacy users are inactive on
the secondary carriers, and `joint=True` gives one proportional-fair metric across carriers
(each user's average over all carriers). Dual connectivity runs the master and secondary nodes
with their own schedulers, against the better single layer per user with each layer serving
only its own users; `split_bearer` gives the optimal split of a file over both legs with the
delay between the nodes.

**Sidelink** (`sidelink.py`). NR V2X Mode 2 broadcast on the TR 37.885 highway: 3 + 3 lanes,
vehicles 2.5 s apart at 140 km/h, the V2V highway channel (LOS probability, path loss, NLOSv
blockage by vehicles with the extra loss and its spread, shadowing correlated over 25 m as in
TR 36.885), 4 receive antennas. Resources by sensing (TS 38.214 8.1.4: exclude resources
reserved above the RSRP threshold, raise it 3 dB until X of them are left) or at random, with
the reselection counter of TS 38.321. PRR per 20 m bin, failures split into half duplex,
collision and low SINR, and the closed form of random selection for a check.

**Edge computing** (`mec.py`). Poisson tasks per user, uplink rates with per-PRB power control,
one server per site; `plan_offloading` decides by best response which users offload, and
`simulate_offloading` runs the queues task by task (Lindley recursion).

Results (`examples/system/18_planning_ran.py`, writes `docs/system-ran.json`, about 5 minutes):

| Check | Result |
|---|---|
| PPP coverage, closed form against 40,000 Monte Carlo drops | largest gap 0.009 (alpha 3), 0.002 (alpha 4), 0.003 (alpha 5), 0.005 with noise, 0.004 with 8 dB shadowing, 0.003 for two tiers |
| PPP mean rate, alpha 4 | 2.15 bit/s/Hz (1.49 nats, as published); MISR 1.00 (theory 1), hexagonal lattice 0.43, a 3.6 dB SIR gain |
| Poisson against hexagonal UMa, same site density | median geometry 5.8 against 8.2 dB, cell throughput 38.6 against 41.9 Mbit/s |
| PCIs, 57-cell UMa | no collisions or confusions, mod-3 clash weight 1.67 (a random plan 7.2) |
| Frequency plan, 3 channels, 57 cells | sum log2 SINR 3,724 against 3,699 for the sector pattern and 1,461 for reuse 1 |
| Capacity plan, ray-traced 6 x 6 city, 25 candidate sites, 300 users | 4 sites for 0.5 Mbit/s and 6 for 1 Mbit/s per user (all satisfied); 14 sites serve 94 % of 2 Mbit/s |
| CA 3.5 + 2.1 GHz, 57-cell UMi, 342 users | mean 5.85 to 12.68 Mbit/s, 5 % 0.68 to 2.02; independent schedulers 11.73 and 1.65; with half the users CA-capable the others get 8.98 (joint) against 6.08 (independent) |
| DC, 2.1 GHz macro + 3.5 GHz small cells | 5 % user 3.52 against 2.92 Mbit/s for the better single layer (means 14.4 and 14.8); split bearer 2.3 times faster at the median |
| Sidelink, PRR at 300 to 320 m | sensing 0.950, inside the TR 38.885 company range for this case (0.847 to 0.997); random 0.732, below the one random-selection result (0.871); random selection against its closed form within 0.015 |
| Edge computing, 105 users | mean latency 333 ms local, 108 ms all offloaded, 105 ms best response (87 % offloaded); server queues within 6 % of M/M/1 up to load 0.64 (15 % at 0.8) |

**Known limits.** The closed forms assume Rayleigh fading and nearest-site association. CA has
no cross-carrier scheduling delay or per-carrier power sharing; DC has no flow control between
the nodes. The sidelink covers Mode 2 broadcast on the highway (no urban grid, no unicast HARQ
feedback, no Mode 1). MEC servers are FCFS with one queue per site.

Tests: `tests/test_system_ran.py`.

## 6G radio study (draft)

3GPP sent the first full draft of its study on the 6G radio, TR 38.760-1 V1.0.0, out for information in
December 2026. The study ends in 2027, and there is no 6G radio specification yet. Propagon has the parts of the draft that
are complete enough to compute with. Every number comes from the document through `tools/extract_38760.py`
(`data/study_38760.json`) or from its formulas, and **may still change**.

```python
import dataclasses
from propagon.system import PowerModel, XRTraffic, bs_array_38760, sensing

array = bs_array_38760("7GHz", 1)                       # 768 elements, one port for each of the 128 transceivers
power = PowerModel(ref_set=4)                           # around 7 GHz, 400 MHz, 256 transceivers, 56 dBm
power.partial_sleep("micro_sleep", "deep_sleep", 0.25)  # a quarter of the transceivers awake: 35 instead of 85
game = XRTraffic("gaming", rate_mbps=300, fps=120)
cfg = dataclasses.replace(sensing.BASELINE_1, scenario="SMa", isd=1299, h_bs=35, max_range_m=1200, period_symbols=7)
sensing.SensingSimulation(cfg).run(30).summary()        # drones over a suburb
```

* **Drones over suburbs** (Clause A.9, `propagon.scenarios.tr36777.SMaAV`): up to 10 m the suburban model SMa of
  TR 38.901, above it the formulas of RMa-AV. `SensingConfig(scenario="SMa")` runs the drone detection of TR 38.765 there.
* **Base station antennas** (Tables A.1-1 to A.1-6, `bs_antennas_38760`, `bs_array_38760`): 32 arrays from 700 MHz to
  30 GHz with up to 4096 elements. Arrays of several panels are listed but not built, because the draft gives no distance
  between the panels. The element is that of TR 38.901, indoors that of Report ITU-R M.2412.
* **Base station power** (Clause A.6.1): reference configuration Set 4, BS Category 2.1 (Category 2 with faster sleep:
  100 ms and 2 s instead of 640 ms and 10 s) and Option 2, where some of the transceivers sleep deeper than the others.
  `energy()` always lets the whole base station sleep; `partial_sleep` gives the power of one state.
* **Traffic** (Tables A.1-14 to A.1-16): immersive games and video sent by the users. These stand in square brackets
  in the draft, which means that the companies have not agreed on them.

Left out, because the draft leaves them open or only confirms 5G: the UE power model, haptic traffic, the new LDPC base graph and
the uplink 1024QAM table. Waveform, numerology and channel codes are otherwise those of NR.

**Check: drones over a suburb.** 30 drops of 15 small drones between 25 and 300 m, one TRP for each target, 52 dBm in 100 MHz at
4 GHz (the setup of TR 38.765, not a result of the 6G study: the draft has no company results to compare with):

| Network | Sensing symbols per slot | Drones missed | False objects | Position error, 90 % | Radial speed error, 90 % |
|---|---|---|---|---|---|
| UMa, 500 m between sites | 1 | 13 % | 20 % | 2.0 m | 0.12 m/s |
| SMa, 1299 m | 1 | 9 % | 15 % | 2.8 m | 0.33 m/s |
| SMa, 1299 m | 2 | 7 % | 13 % | 2.2 m | 0.10 m/s |
| SMa, 1732 m | 2 | 7 % | 17 % | 2.9 m | 0.08 m/s |

One symbol per slot measures radial speeds up to 37 m/s without doubt. In a wide cell drones often fly straight towards the
mast at up to 50 m/s, so some speeds come out 75 m/s wrong: about a tenth of them in the first 4 drops.

Example: `examples/94_sixg_study.py`. Tests: `tests/test_study6g.py`.
