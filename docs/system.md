# Propagon System

Propagon System is the system-level simulator built on Propagon channels. It is a separate
product line with its own versions (System 1.0 multi-cell networks, 2.0 mobility and advanced
RAN, 3.0 6G network digital twin). It ships in the `propagon` package as `propagon.system`;
`propagon.system.__version__` is the System version (1.1.0: System 1.0 complete, and module 1 of System 2.0;
System 2.0 ships module by module as System 1.1 to 2.0). Release notes: [system-changelog.md](system-changelog.md).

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
| `PeriodicTraffic.pose_ul()`, `.audio(rate)` | Tables 5.2-1, 5.1.2.2-1 | XR UL pose/control (100 bytes every 4 ms) and audio/data streams |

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
| UL, proportional fair | 28.3 Mbps | 1.42 b/s/Hz | 0.25 Mbps | 2.56 Mbps | 11.6 % |
| UL, round robin | 26.8 Mbps | 1.34 b/s/Hz | 0.05 Mbps | 2.30 Mbps | 10.8 % |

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

Next (System 2.0, module 3): interference and spectrum.
