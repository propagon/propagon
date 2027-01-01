# Propagon model reference

## Coordinate system
TR 38.901 Sec. 7.1 GCS: z up, zenith angle theta (0 = up), azimuth phi counter-clockwise
from +x. Array orientation is (bearing, downtilt, slant) in degrees, eq. (7.1-1).

## Pipeline per link
1. **Geometry** at the first track position: 2-D/3-D distances, LOS angles.
2. **LOS state**: `Phi(g(x)) < P_LOS(d2D_out)` with `g` a spatially correlated Gaussian field
   (decorrelation distance per Table 7.6.3.1-2), so nearby users share the state.
3. **Large-scale parameters**: seven Gaussian fields (SF, K, DS, ASD, ASA, ZSD, ZSA), each with
   its own decorrelation distance, mixed with the square root of the cross-correlation matrix
   (repaired if not positive definite). Shadow fading is evaluated at every snapshot.
4. **Path loss** Table 7.4.1-1 (incl. UMa effective environment height), O2I loss Sec. 7.4.3.
5. **Clusters and rays**: Sec. 7.5 steps 5-10.
6. **Drifting**: ray m of cluster n with excess delay tau is anchored to a last-bounce scatterer
   on its arrival direction at distance `r = (L^2 - d^2) / (2 (L - d.u))`, `L = d + c tau`
   (single-bounce solution), clipped to a scenario minimum. While the user moves, path length,
   arrival direction, phase and Doppler follow from the scatterer position; departure angles stay
   fixed (static base station).
7. **Coefficients**: eq. (7.5-28)/(7.5-30) polarimetric sum with antenna fields rotated to GCS,
   plane-wave or exact spherical-wave array phases, Ricean LOS path, then path loss and shadowing.
   Rays sharing a (sub-)cluster are combined into one path with their mean delay.

## Random fields
`f(x) = sqrt(2/N) sum cos(k_n . x + phi_n)` with radial wavenumbers drawn from
`F(k) = 1 - 1/sqrt(1 + (k d)^2)`, the 2-D spectrum of `exp(-r/d)`. The field has unit variance and
an exactly exponential autocorrelation in expectation and can be evaluated anywhere.

## Segments (v0.3)

A track whose length, measured as distance travelled relative to the transmitter, exceeds
1.5 x `segment_length` is split into segments that start every `segment_length` metres and
overlap the next one by `overlap x segment_length` metres. Every segment draws its LOS
state, link parameters, LSPs and clusters at its first snapshot. The LOS state and LSPs come
from the same spatially consistent random fields as before, so neighbouring segments agree
where the fields are correlated; cluster draws use a per-segment seed. In the overlap, the
outgoing segment's power falls as cos^2 and the incoming one's rises as sin^2, so the total
power is continuous. Even and odd segments occupy two separate path banks in the output.
This follows the birth/death approach of QuaDRiGa and the TR 38.901 Sec. 7.6.3 procedure
in spirit; the implementation is our own.

## Multi-frequency (v0.3)

`run_multifrequency` builds one `Simulation` per carrier sharing the random fields and the
seed, so the LOS state, the normalised LSP realisations and the random draws behind
clusters are common to all carriers, while the frequency-dependent means and spreads of
TR 38.901 Table 7.5-6 scale the result (Sec. 7.6.5 option 1 style).

## Dual mobility (v0.3)

A transmitter with a `track` moves with the receiver's snapshots. Each NLOS ray gets a
first-bounce scatterer at distance r_tx = (L^2 - d^2) / (2 (L + u_D . d)) from the TX along
its departure direction, mirroring the last-bounce scatterer at the RX. Departure angles,
path lengths and phases follow from both scatterers as both ends move, so the Doppler of
each ray is the sum of the TX and RX contributions. The LOS ray uses the instantaneous
TX and RX positions and orientations.

## Gaseous absorption and sub-THz (v0.4)

Specific attenuation follows Recommendation ITU-R P.676-13 Annex 1 (the same equations and lines as P.676-12): the sum of 44 oxygen and
35 water-vapour resonance lines with Van Vleck-Weisskopf line shapes, plus the dry-air
continuum. The line tables are bundled as data (`propagon/data/p676_lines.json`); the code is
our own. Each path n is attenuated by gamma * c * tau_n, with tau_n its absolute delay, which is
the per-path form of TR 38.901 Sec. 7.6.1. The 38.901 calibration does not include
absorption, so calibration runs do not use it.

TR 38.901 is specified up to 100 GHz. Above that, Propagon holds the delay and angle
spread tables at their 100 GHz values and keeps the frequency term of the path-loss
formulas, and warns with `ExtrapolationWarning`. Release 19 (7-24 GHz) table updates are
tracked separately.

## Reconfigurable intelligent surfaces (v0.5)

A RIS is a grid of unit cells in the local y-z plane; its normal is the local x axis. The
cascaded channel is summed over cells m with exact distances r_t,m (TX to cell) and r_r,m
(cell to RX):

    h = sum_m sqrt(G dx dy lambda^2 / (64 pi^3)) sqrt(F(th_t,m) F(th_r,m)) Gamma_m
        e^{-jk(r_t,m + r_r,m)} / (r_t,m r_r,m) * (antenna fields and array phases)

following Tang et al., IEEE Trans. Wireless Commun. 20(1), 2021. The cell pattern is
F = cos^q of the angle from the normal, and is zero behind the surface. By default the cell
gain is the aperture gain 4 pi dx dy / lambda^2 and q = G/2 - 1. The model reproduces the
closed-form far-field beamforming result to 1e-4 and approaches the mirror result
lambda^2 / (4 pi (d1 + d2))^2 for large specular surfaces in the near field. TX-RIS and
RIS-RX links are line of sight and polarisation is kept on reflection.

## Near field and XL-MIMO (v0.6)

With `spherical_waves=True` each ray's phase at TX element s is exp(-jk(|s_tx - e_s| - r_tx))
with s_tx the first-bounce scatterer, and at RX element u exp(-jk(|s_rx - e_u| - r_rx)) with the
last-bounce scatterer; the LOS path uses the exact element-to-element distance. Plane waves
are the default because they are exact beyond the Rayleigh distance 2D^2/lambda.

Spatial non-stationarity: for each cluster a unit-variance Gaussian field with Gaussian
autocorrelation (exp(-1) at `corr_length`) is drawn over the array aperture; an element sees
the cluster with amplitude sqrt(Phi((g - g0)/w)), where g0 = Phi^-1(1 - fraction) and w is
`transition`. The LOS path is always visible. This is a Propagon model in the spirit of the
COST 2100 visibility regions; its parameters are inputs. For the standardised model use
`StochasticSNS` (v0.7, below).

## TR 38.901 Release 19: FR3 (7-24 GHz) and SMa (v0.7)

All values are taken from TR 38.901 V19.5.0 (2025-09), downloaded from the 3GPP archive.
`tests/test_spec_tables.py` compares the implemented LSP tables with cell text extracted
from the Word file by `tools/extract_38901_tables.py`.

**Release selection.** Rel-19 re-fitted the UMa and UMi-Street Canyon LSP tables (Table
7.5-6 part 1) with the 7-24 GHz measurement campaigns, and the values apply across
0.5-100 GHz. `release=19` is the default; `release=18` (`Simulation("UMa", release=18)` or
`UMa(release=18)`) gives the Rel-14 to Rel-18 tables used by the original calibration
campaign. The IRR-glass loss changed from 23 + 0.3 f to 25.4 + 0.11 f dB. The release also
holds for the TR 38.901 scenarios named on a track. Scenarios of other reports (ITU-R,
WINNER II, mmMAGIC, TR 36.873, TR 37.885) always keep their own tables.

**SMa (suburban macro).** Table 7.2-5 layout (ISD 1299 or 1732 m, h_BS 35 m, 80 % indoor
UTs, 90 % of them in one- or two-floor residential buildings), RMa-type path loss with
h = W = 10 m (LOS break point 2 pi h_BS h_UT f/c, NLOS formula without the max() against
LOS, as written), the clutter-based LOS probability of Table 7.4.2-1 with
`vegetation="none" | "sparse" | "dense"` (r = 0, 10, 20 %), Table 7.5-6 part 4 LSPs and the
Table 7.5-12 ZOD offset. Valid to 24 GHz for the LSPs and 37 GHz for path loss; beyond that
an `ExtrapolationWarning` is raised (RMa likewise above 7 / 30 GHz).

**O2I.** `Receiver(o2i_model="low" | "high" | "low-A")` (low-loss A: 30 % glass, 70 %
plywood), `building="residential"` (indoor distance 0-10 m in SMa) and
`in_car="standard" | "metallized"` (car penetration N(9, 5^2) or N(20, 5^2) dB).

**Number-of-clusters variability (Sec. 7.6.15).** `Simulation(n_clusters="random")` draws
N per link uniformly in [D1, D2] of Table 7.6.15-1 (UMa, UMi, InH); an int or a callable
fixes or chooses N. C_phi and C_theta are interpolated for N not listed in Table 7.5-2.

**Polarization power variability (Sec. 7.6.16).** `polarization_variability=True` multiplies
the four polarization terms of every ray by sqrt(eta), eta' = 10^(Q/10) with Q ~ N(0, 3^2)
dB, normalised by eq. 7.6-62 so each ray keeps its power exactly.

**Near field (Sec. 7.6.13).** With `spherical_waves=True, near_field="3gpp"` the
first-bounce scatterer of cluster n is at d1 = s_TRP L from the TX and the last-bounce one
at d2 = s_UE L from the RX (L = ray path length), with s = 1 for the k1 strongest clusters
and s_TRP ~ Beta(alpha, beta), s_UE = 1 - s_TRP otherwise (Table 7.6-13-1; UMa, UMi, InH,
InF). The default `"geometric"` places them on each ray's single-bounce ellipse.

**Spatial non-stationarity (Sec. 7.6.14).** `visibility=StochasticSNS()` applies the TRP
stochastic model: per UT Pr_sns ~ truncated N(mu, sigma^2); a cluster (the LOS path counts as
one) is limited with probability Pr_sns and then sees a rectangle a x b in a random corner
of the array with V_n = A exp(-(max P - P_n)/R) + B + delta, a ~ U(V_n W, W), b = V_n H W / a,
and the eq. 7.6-58 exponential roll-off (C = 13) outside. UT side:
`grip_attenuation_db(locations, fc)` returns the Table 7.6.14.2-2 hand/head losses for the
handheld antenna locations 1-8 (90 % of UTs impacted, usages 58/29/13 %); pass it as
`Receiver(element_loss_db=...)`. The handheld element pattern of Table 7.3-2 is
`AntennaArray(M, N, pol, "handheld")`.

**Calibration.** `run_calibration(..., release=19)` follows Tables 7.8-1A/7.8-2A (SMa:
mechanical downtilt 95 or 92 deg, low-loss A, 20 % outdoor UTs in cars). The reference
curves are the company averages of R1-2506406, the calibration referenced by TR 38.901
V19 Clause 7.8, extracted by `tools/extract_r19_calibration.py`. Results with 1500 UTs:

| Case | Coupling loss median (Propagon / 3GPP) | Geometry median | DS median | ASA median |
|---|---|---|---|---|
| UMa 7 GHz | -121.9 / -122.4 dB | 8.0 / 7.9 dB | 189 / 214 ns | 60.6 / 60.2 deg |
| UMi 7 GHz | -113.6 / -113.3 dB | 6.6 / 6.6 dB | 153 / 181 ns | 56.5 / 57.7 deg |
| SMa 7 GHz, ISD 1299 m | -103.6 / -104.3 dB | 5.9 / 5.9 dB | 49 / 59 ns | 38.3 / 38.3 deg |
| SMa 7 GHz, ISD 1732 m | -108.8 / -111.3 dB | 6.2 / 6.6 dB | 53 / 58 ns | 40.2 / 39.1 deg |

ZSA and ASA agree within about 5 %; UMa ZSD is 2.4 deg against 2.0 deg. Delay spreads are 10-20 % low, as in the original
campaign (see below).

**Zenith spread of indoor users.** Note 5 of Table 7.5-6 and the heading of Table 7.5-7 give an O2I link the ZSD and
the ZOD offset of its outdoor LOS state (TR 36.873 Note 2 says the same). Since 2.19 Propagon
does so; before, every O2I link used the NLOS values, which made the UMa ZSD 40-50 % too large. The median
is now 2.3 against 1.9 deg in the large-scale campaign and 1.8 against 1.8 deg in the fast-fading one.

**Release 14 tables.** The 2016 campaign ran on TR 38.900 V14.0.0, whose indoor-office
table differs from every version of TR 38.901. `get_scenario("InH", release=14)` holds it
(`tools/extract_38900_tables.py`). With it the InH arrival azimuth spread is 44 deg against 47 deg
of the companies; with the later table it was 31 deg. The indoor delay spread is 12 against 16 ns.

**Fast-fading calibration.** `calibration.run_full_calibration` follows Table 7.8-2 for both antenna
configurations, and `full_reference` returns the company curves of R1-165975 (median, 10 and 90 % of 15
to 19 companies, `tools/extract_38901_full_calibration.py`). Medians at 6 GHz, configuration 2:

| Case | Largest singular value (Propagon / 3GPP) | Smallest | Ratio |
|---|---|---|---|
| UMa | 10.5 / 10.5 dB | -4.3 / -5.4 dB | 14.8 / 15.8 dB |
| UMi | 10.6 / 10.6 dB | -5.6 / -6.4 dB | 16.1 / 16.9 dB |
| InH | 10.5 / 10.4 dB | -16.3 / -19.1 dB | 26.3 / 29.5 dB |

Angle spreads in the calibration use the TR 25.996 Annex A definition that Table 7.8-2
(metric 3) asks for, `metrics.angle_spread_25996` (since 2.1.1; before, the Annex A.1
circular standard deviation, which is unbounded and put the 95th-percentile ASA about
10 deg above the 3GPP curves). Most of the delay-spread gap comes from the calibration
drawing the shadow fading that selects the serving cell and the spreads of that link from
one correlated LSP vector: with DS-SF correlation -0.4 to -0.7, the serving links have the
lower delay spreads. Drawing the serving link's spreads independently of the selection
brings the outdoor medians within about 3 % of the 3GPP averages. The direction of this bias
depends on the sign of SF. Note 2 of Table 7.5-6 defines it: a positive SF means more received power
than the path loss predicts, which is what Propagon does. With the opposite sign the serving-link
medians come out 2-11 % above the 3GPP averages, where the specified one puts them 11-21 % below (UMa,
UMi and SMa at 6-7 GHz, 2000 UEs, seed 1). The company averages lie between the two, so the
campaign most likely mixed both. `run_full_calibration(shadowing=)` shows each choice.

## Non-terrestrial networks, TR 38.811 (v0.8)

All tables come from TR 38.811 V15.4.0 (2020-09), the 3GPP study on NR for non-terrestrial
networks. `tools/extract_38811_tables.py` reads them from the official Word file into
`propagon/data/tr38811_tables.json`; `tests/test_ntn.py` spot-checks cells against the spec.

**Scenarios.** `NTN-DenseUrban`, `NTN-Urban`, `NTN-Suburban`, `NTN-Rural` (satellite) and
`NTN-HAPS-*` (high-altitude platform), or `NTN(environment, platform, band, gas,
scintillation, latitude_deg)`. Every parameter depends on the elevation angle of the platform
seen from the user, taken from the link geometry; the tables are given at 10, 20, ..., 90 deg
and, as in the spec, the nearest reference elevation is used. `band=None` uses the S-band
tables below 6 GHz and the Ka-band tables from 6 GHz.

**Large-scale model (Sec. 6.6).** LOS probability of Table 6.6.1-1. Path loss
PL = FSPL(d) + CL + SF + PL_g + PL_s with FSPL = 32.45 + 20 lg f[GHz] + 20 lg d[m], the clutter
loss CL (NLOS only) and shadow-fading std of Tables 6.6.2-1..3. Gaseous absorption on the slant
path, PL_g = A_zenith(f) / sin(elevation) (eq. 6.6-8); A_zenith integrates the ITU-R P.676-13
Annex 1 line-by-line absorption through the ITU-R P.835 mean annual global reference
atmosphere (sea level, 7.5 g/m^3) and matches the full P.676 method to about 1 %. NTN
scenarios switch off the per-metre absorption used by the terrestrial scenarios.
Scintillation (Sec. 6.6.6): below 6 GHz the ionospheric loss
A_IS = 1.1 (f/4)^-1.5 / sqrt(2) dB for latitudes within +/-20 deg (2.2 dB at 2 GHz, the spec
example) and 0 dB elsewhere; from 6 GHz the 99 % tropospheric values of Table 6.6.6.2.1-1.
Indoor users keep the outdoor LOS/NLOS state and add the ITU-R P.2109 building entry loss of
eq. 6.6-5 at a random probability level (`Receiver(indoor=True, high_loss=True)` selects
thermally-efficient buildings).

**Fast fading (Sec. 6.7.2).** The 38.901 procedure with Tables 6.7.2-1a..8b (2 to 4 clusters,
C_phi and C_theta for 2 and 3 clusters from Tables 6.7.2-1aa/ab). For satellites the departure
spreads are zero (Note 8): all rays leave along the LOS direction. HAPS use the tabulated ASD
and ZSD. Where the cluster delay spread is N/A the two strongest clusters keep a single delay.

**Satellite antenna (Sec. 6.4.1).** `ntn.satellite_antenna(radius_wavelengths=10,
peak_gain_dbi=None)`: G = 4 |J1(ka sin t) / (ka sin t)|^2, scaled by the aperture directivity
(ka)^2 unless a peak gain is given. J1 is computed with numpy only.

**Platforms and orbits.** `ntn.satellite_position(elevation, azimuth, altitude, ue)` and
`ntn.satellite_transmitter(...)` place a static platform at the slant range of eq. 6.6-3 and
point its boresight at the user (or a beam centre). `ntn.satellite_pass(altitude, times,
max_elevation_deg, heading_deg)` computes a circular orbit around a spherical Earth in the
user's local frame, so delay and Doppler of every path follow from the geometry
(Sec. 6.8.1); for an overhead pass the Doppler equals the Sec. 6.9.2 formula
f_d = (v/c) (R/(R+h)) cos(alpha) f_c. The summary of Table 5.3.4.3.2-7 (600 km, 2 GHz:
+/-48 kHz and -544 Hz/s; 1500 km: +/-40 kHz, -180 Hz/s) is close to the orbit computed here
(+/-46.1 kHz, -581 Hz/s; +/-38.4 kHz, -182 Hz/s); the Earth's rotation is not modelled. For NTN links, `Simulation.run` starts a new segment
every 5 deg of elevation change or every `segment_length` metres of user motion. Segment
cross-fades now keep the LOS path coherent (amplitude cross-fade when both segments are LOS),
which removes a power bump of up to 3 dB at segment overlaps in LOS conditions; this also
applies to the terrestrial scenarios.

**Faraday rotation (Sec. 6.8.2).** psi = 108 / f^2 degrees rotates the polarization of every
path (eq. 6.8-1). On by default for satellites, off for HAPS (`faraday_rotation=`).

**Link level (Sec. 6.9).** `ntn.ntn_tdl("NTN-TDL-A".."D", delay_spread, fc, times, ue_speed,
elevation_deg, altitude_m, k_factor_db)` returns tap delays, powers and time-varying
coefficients: Jakes-spectrum Rayleigh taps, a LOS tap with a specular component at 0.7 f_D,
and the satellite Doppler shift on all taps. `ntn.ntn_cdl("NTN-CDL-A".."D", delay_spread,
elevation_deg, zsa_deg, mean_zoa_deg, k_factor_db)` returns the clusters with ZOD = 90 + alpha
(eq. 6.9-1) and the ZOA translation and scaling of eq. 6.9-2. K-factor changes follow 38.901
Sec. 7.7.6 with re-normalised delay spread.

**Not modelled.** The ITU-R P.681 two-state flat-fading model (Sec. 6.7.1; its parameters are
not in TR 38.811), rain and cloud attenuation (Sec. 6.6.5; the baseline is clear sky) and the
Earth's rotation. TR 38.811 publishes no calibration curves, so the module is validated
against the spec tables and formulas.

## Integrated sensing and communication, TR 38.901 Clause 7.9 (v0.9)

`propagon.isac` implements the Rel-19 ISAC channel model of TR 38.901 V19.5.0. An
`ISACSimulation(scenario, fc)` on UMa, UMi, RMa, InH or InF generates the channel between a
sensing transmitter and a sensing receiver (`SensingNode`, a TRP or a UE). Use the same node for both
for monostatic sensing. The channel is the sum of one target channel per `SensingTarget` and a
background channel (eq. 7.9.4-16). The tables come from the spec's Word file
(`tools/extract_isac_tables.py`, bundled as `data/tr38901_isac_tables.json`).

**Targets (Sec. 7.9.2).** Kinds `human`/`child` and `uav-small` use RCS model 1 (eq. 7.9.2-2,
sigma_M from Table 7.9.2.1-1, -3 sin(beta/2) in the bistatic angle). `human-2`, `uav-large`,
`vehicle`, `vehicle-5`, `agv` and `agv-5` use RCS model 2 (eq. 7.9.2-3 with Tables
7.9.2.1-2..7):
- The bisector of the incident and scattered rays, in the target's own coordinates, selects
  the parameter set.
- Targets with a `-5` suffix have five scattering points (front, left, back, right, roof),
  each with its own set.
- Each path gets a log-normal sigma_S with unit mean (eq. 7.9.2-1), capped at mu + 3 sigma.
- Each path gets a target cross-polarisation matrix with the XPR of Table 7.9.2.2-1.

A human scatters at 1.5 m (Sec. 7.9.3); vehicles and AGVs at half their height, or at the
five points of the Table 7.9.6.1-3 note. Vehicle type 2 measures 5 x 2 x 1.6 m (TR 37.885).

**Reference links (Sec. 7.9.3).** Each STX-target and target-SRX link is an ordinary 38.901
link: LOS probability, path loss, correlated LSPs, clusters and rays.
- TRP-target links use the TRP-UE model. For UMa/UMi the target height is used, except
  h_UT = 1.5 m in the breakpoint distance.
- UE-target and UE-UE links follow TR 38.858 Annex A.3 option 2: UMi street canyon outdoors,
  and InH or InF indoors, with h_BS = 1.5 m and the ASD/ZSD statistics set to ASA/ZSA.
- TRP-TRP links use the scenario with the second TRP as the UT, ASA/ZSA set to ASD/ZSD and
  zero ZOD offset. In UMa the LOS probability is 75 % up to one ISD (pass `isd=`).
- In InF-SH/DH, a "BS" below the clutter height (a UE) uses the low-BS LOS formula, because
  the high-BS one is undefined there.

**Target channel (Sec. 7.9.4.1).** Rays of the two links are coupled at each scattering point
(Step 9). The LOS ray and type-2 EO rays couple with every ray. NLOS rays couple either one by
one at random (`coupling="option2"`, default, paths 40 dB below the strongest dropped) or all
with all (`"option1"`, 25 dB).

For monostatic sensing:
- the STX-target and target-SRX links are one and the same link;
- the random coupling is an involution;
- sigma_S, the XPR and the phases are shared by a path and its reverse, with the target CPM
  transposed.

The channel matrix is therefore reciprocal (H = H^T).

Each path has:
- power sigma_D sigma_S P_rx P_tx (eq. 7.9.4-1);
- absolute delay with Delta-tau (Table 7.6.9-1, bounded by 2L/c indoors) on the NLOS rays of
  both links (eq. 7.9.4-2);
- Doppler from the STX, SRX and target velocities (eq. 7.9.4-5, plus micro motion).

The whole target channel is scaled by both path losses and shadowing and by
sqrt(4 pi sigma_M / lambda^2) (eq. 7.9.4-14).

**Background channel (Sec. 7.9.4.2).**
- *Bistatic:* the STX-SRX reference link, with absolute delay.
- *Monostatic:* three reference points drawn from the Gamma distributions of Tables
  7.9.4.2-1 (TRP) and 7.9.4.2-2 part 1 (UE), 120 deg apart in azimuth. Each is an NLOS link
  whose arrival angles equal its departure angles. Rays more than 40/10/0 deg above the
  horizon are dropped in UMi/UMa/RMa. The delay is offset by max(d - sqrt(c_d^2 +
  (c_h - h)^2), 0)/c.

**Additional components (Sec. 7.9.5).**
- `Wall(start, end, z, material)` is a type-2 environment object. It adds a specular ray
  (eqs. 7.9.5-1..13, Fresnel coefficients with the Table 7.6.8-1 materials) to the
  STX-target and target-SRX links and to the bistatic background. It forces NLOS when it
  blocks the direct ray (LOS option 1, `eo_los_blocking=True`).
- `mobile_scatterers=(p, v)` adds the moving-clutter Doppler of eq. 7.9.5-14.

**Outputs.** `ISACChannel` holds the coefficients `(T, n_rx, n_tx, P)`, absolute `delays`,
`doppler`, and `component` (target index, or -1 for the background) for each path. It also
has `power_db(component)`, `frequency_response()` and `range_doppler()`.

**Drones (UAV targets).** A link between a TRP and a UAV uses the aerial models of TR 36.777 Annex B
(UMa-AV, UMi-AV, RMa-AV). A link between a UE on the ground and a UAV uses UMi-AV with the UE in the place
of the TRP, at 1.5 m (Table 7.9.3-1 Case 7); in RMa its LOS probability above 10 m is that of RMa-AV. Over
suburbs, `ISACSimulation("SMa", ...)` follows the draft TR 38.760-1 V1.0.0 (December 2026) Clause A.9: SMa up
to 10 m, the formulas of RMa-AV above, and the monostatic background of RMa. The draft may still change, and it
covers drones only: other targets and the bistatic background in SMa are ordinary SMa links.

**Steep rays of the background.** Step 4 of Sec. 7.9.4.2 leaves out rays that arrive from above. Up to
V19.5.0 the limit belongs to the scenario (50 degrees in UMi, 80 in UMa, 90 in RMa). V19.6.0 takes it from the
height of the sensing node: 50 degrees from 10 m, 80 from 25 m, 90 from 35 m, none below 10 m. The default
`background_drop="scenario"` keeps the older rule, which is closer to the companies' curves;
`"height"` is the new one. A TRP at its usual height gets the same background from both. Seen from a
UE, the median background at 6 GHz is 1 dB stronger in UMa and 3 dB stronger in RMa with the new rule.

**Calibration (Sec. 7.9.6).** `isac_calibration.run_isac_calibration(case, mode, fc, full=)`
reproduces the 3GPP large-scale and full calibrations:
- Cases: human in UMa, UMi, InH and InF-SH, and AGV in InF-SH.
- Modes: TRP monostatic, TRP-TRP, TRP-UE, UE-UE and UE monostatic, at 6 and 30 GHz.
- The best four STX-SRX pairs are selected per drop.
- The reference curves come from R1-2509126 (median over companies,
  `tools/extract_isac_calibration.py`).

The campaign was run with the 38.901 tables before the Rel-19 7-24 GHz update, so the
calibration uses `release=18`. With the new tables the UMa spreads come out about half as
large.

Results (medians):
- **TRP monostatic and TRP-TRP, large-scale coupling loss:** within 1 dB for UMa and UMi,
  3 dB for InH and 4 dB for AGV-InF.
- **Monostatic background:** within 2 dB.
- **UMa TRP monostatic, full calibration:** coupling loss within 4 dB. ASD/ZSD within 15 %
  for the target and the background.
- **UE-involving modes:** 1-10 dB. The companies themselves spread by up to 27 dB there
  (UMa UE-UE: -150 to -177 dB at the median). UEs are dropped outdoors and the O2I loss of
  indoor UEs is not modelled.

Known differences:
- In InF-SH, the full-calibration coupling loss of the target channel is 2-7 dB above the 3GPP curves.
  Up to 2.13.0 it was 20-25 dB below them; the LOS probability of InF-SH was wrong.
- In some TRP-UE sheets the companies' ASD and ASA look swapped relative to ours (STX = TRP).

**Not modelled.**
- Aerial UEs as sensing nodes, and links between two UAVs.
- Highway, Urban grid and HST (TR 37.885 / 38.802 links).
- Spatial consistency between sensing links (Sec. 7.9.5.1).
- Low-power clusters (Sec. 7.9.5.5), which need 360 single-ray clusters.
- Blockage by targets (Sec. 7.9.5.6).
- Power normalisation (Sec. 7.9.5.3).

## Compute backends (v1.0)

The frequency response of a link is

H[t, f, u, s] = sum_p a[t, u, s, p] exp(-j 2 pi f tau[t, p]),

with `a` the path coefficients and `tau` the delays (relative to the first arrival unless
absolute delays are requested). `propagon.backend` evaluates it as a batched matrix product
`E[t] @ A[t]`, with `E[t] = exp(-j 2 pi f tau)` of shape (F, P) and `A[t]` the coefficients
reshaped to (P, U S). The product is chunked over time and, if needed, over frequency so
that each chunk holds at most `max_elements` complex values. Phases `2 pi f tau` are formed in
float64 even when `precision="single"` (complex64 products): a phase of a few hundred
radians in float32 would carry an error of about 1e-5 rad, while the float64 phase keeps the
single-precision response within about 3e-7 of the double result. Apple MPS has no float64,
so there the phase is float32.

Backends: NumPy (default), PyTorch (CUDA, MPS or CPU) and CuPy (CUDA). The CuPy path uses
the same code as NumPy; the PyTorch path is tested in CI on CPU. Large-scale parameters,
clusters and ray geometry are generated in NumPy for every backend, so results do not
depend on the backend beyond floating-point rounding.

## Site-specific scenes (v1.1)

`propagon.scene` represents the environment as triangles. A building is its footprint
extruded from `base` to `base + height`: two triangles per wall segment and an ear-clipped
roof. Each building (or each group of 64 triangles of a mesh) is a block with an
axis-aligned bounding box. A ray `o + t d` is first tested against all boxes (slab test),
then against the triangles of the boxes it crosses (Moller-Trumbore); hits closer than
1 mm to the origin are ignored, so points on a wall are not self-blocked.

OpenStreetMap coordinates are projected to east-north metres on the tangent plane at the
origin, using the WGS84 prime-vertical and meridian radii at the origin latitude (error
below 1 cm over 1 km). Building height: `height` tag, else `building:levels` (+
`roof:levels`) x 3 m, else 10 m; base from `min_height` or `building:min_level` x 3 m.

Map data for any place (v1.2): `fetch_osm_bbox` cuts a lat/lon box into tiles of a
fixed global grid (default 0.01 deg) and caches each Overpass response on disk, so any
box is assembled from tiles already downloaded plus the missing ones; duplicates across
tiles are dropped by OSM id. `fetch_overture` reads the Overture Maps buildings theme
(GeoParquet on public S3) with HTTP range requests: the footer of every file gives the
bounding box of each row group, this index is cached per release, and only the row
groups that overlap the box are downloaded. `from_geojson` takes the footprints: height
from `height`, else `num_floors` x 3 m; base from `min_height`, else `min_floor` x 3 m.
Credits for the data are in `propagon.ATTRIBUTION`.

Map-based LOS (`Simulation(scene=)`): the LOS state of an outdoor link is whether the
straight TX-RX segment crosses any triangle, replacing the TR 38.901 LOS probability draw.
A receiver inside a building footprint (and below its roof) is an O2I user, with
d_2D-in equal to its distance to the nearest wall of that footprint. Everything else
(path loss formulas, LSPs, clusters) still follows the scenario tables; deterministic
ray-traced paths follow in the ray-tracer module.

Materials follow TR 38.901 Table 7.6.8-1: eps_r' = a f^b, sigma = c f^d (f in GHz),
eps_r = eps_r' - j sigma / (2 pi f eps0).

## Ray tracer (v1.10)

`RayTracer` computes deterministic paths on a `Scene` (TR 38.901 Clause 8, Sec. 8.4 Steps
2-3). Faces are the planar groups of scene triangles (one per wall segment, one per roof);
the ground is the plane `z = scene.ground_z`.

Specular reflections use the image method: the TX is mirrored in each face of the
sequence, the reflection points are found backwards from the receiver, each must lie inside
its face, and every segment of the chain must be unblocked. All faces are tried for one
bounce; sequences of two or three bounces come from a shoot-and-bounce launch of `n_rays`
directions (Fibonacci sphere) and from every (wall, ground) and (ground, wall) pair of the
valid single bounces. At each bounce the field is split into the component normal to the
plane of incidence (TE, `e_s = k_i x n`) and the one in it (TM, `p = e_s x k`) and
multiplied by the Fresnel coefficients of ITU-R P.2040 eq. (31)-(32) with the complex
permittivity of the face material, and by `exp(-2 (k sigma_h cos theta_i)^2)` for rough
surfaces. Amplitude: `lambda / (4 pi L)` over the unfolded length L.

Diffraction: single diffraction on convex vertical building corners (exterior angle
`n pi` from the footprint) and roof edges (n = 1.5). The diffraction point follows Keller's
law on the edge line. Coefficients are the UTD of Kouyoumjian and Pathak (1974) with the
transition function `F(X)` (quadrature below X = 30, asymptotic series above) and the
reflection terms weighted by the soft and hard Fresnel coefficients of the two faces
(Luebbers 1984). Field: `E_i(Q) D sqrt(s' / (s (s + s')))` in the edge-fixed bases
(beta, phi). Edges are first screened by their visibility from the TX at five points.

Diffuse scattering (effective roughness model): tiles of `tile_size` re-radiate `S^2` of the
power that a smooth wall would reflect, with a Lambertian pattern: path gain
`(lambda / (4 pi r_i r_s))^2 S^2 |R|^2 A cos(theta_i) cos(theta_s) / pi`, where
`|R|^2 = (|R_TE|^2 |E_TE|^2 + |R_TM|^2 |E_TM|^2) / |E|^2` at the angle of incidence `theta_i`,
a random phase, and the polarization carried by the rotation from the incident to the
scattered direction; specular reflections keep `1 - S^2` of their power. `|R|` is taken at the
angle of incidence only, so scattered power is the same in both directions of a link only for
metal. Up to 9.0.0 the factor `|R|^2` was missing. Where surfaces overlap, the tiles and
reflections count once. Only the `max_tiles` tiles with
the strongest incident power density are kept.

How many tiles and rays are enough depends on the scene. The tiles nearest a rooftop base station
are lit most, but often face away from the street, so `max_tiles=400` (the default) leaves users deep in
shadow with too little scattered power or no path. In nine city scenarios, 3,000 tiles raised 12 % of the
links not in view by more than 1 dB at 3.5 GHz (32 % in Chicago and Seoul); in dense centres the total
still grows beyond 15,000 tiles. Tracing 500 users took 0.3 to 0.7 s with 400 tiles and 1.6 to 5 s with
15,000. `n_rays=20000` (the default) misses some weak double reflections: with 200,000 rays 1.8 % of
the links not in view changed by more than 1 dB. Links in view hardly depend on either setting. Raise
both when the shadowed users matter.

`tiles_per_user=K` draws K tiles for each receiver among all the tiles the transmitter lights,
instead of keeping `max_tiles` for every receiver. Tile `i` is drawn with probability `p_i`
proportional to the estimate `S^2 A cos(theta_i) cos(theta_s) / (r_i^2 r_s^2)` at that receiver,
by systematic sampling (K evenly spaced points with one offset per link); a tile drawn `n` times
keeps `n / (K p_i)` of its power. The expected scattered power is that of every lit tile, tiles
the receiver does not see counting zero. The offset comes from the positions of the two ends and
`seed`, so a link gets the same tiles at every carrier, in every run and whichever receivers are
traced with it. In nine published city scenarios at 3.5 GHz, against every lit tile, 39 to 90 %
of the links not in view were more than 1 dB off with `max_tiles=400`, 4 to 52 % with 100 drawn
tiles and 1 to 39 % with 400 (median error 0.01 to 0.6 dB). Finding every lit tile takes seconds
in a city, once per transmitter. Pruning to the strongest paths should then keep the scattered
power (`prune_paths(..., keep_scattered_power=True)`, which the scenario library does): each drawn
path stands for a share of it.

Limits: a path bends around one edge at most unless `mixed`, `scattering_depth` or `roof_waves` add
more, so without them deep shadows behind tall buildings may have no path; the hybrid module adds
the stochastic components of Clause 8 there. Interaction coefficients are evaluated at the
carrier frequency.

### Whole towns

Three additions for links behind many buildings. They are off by default, and results without them stay the same.

**Several bounces** (`scattering_depth=2` to 6, `propagon.bounces`). Paths that scatter once light only what a wall
in sight of the transmitter sees. With `scattering_depth=n`, paths with 2 to n contacts join them: mirror
reflections and scatterings in any order, at least one of them a scattering. Their number is far too large to list,
so they are drawn:

1. `scattering_rays[0]` rays leave the transmitter evenly in all directions. At each contact a ray goes on as a
   mirror reflection or, with a share of `max(0.3, S^2)`, in a direction drawn from a cosine law. Its weight keeps
   the expected power.
2. `scattering_rays[1]` rays leave each receiver and go over mirrors only. Every point they reach on a scattering
   surface gathers the light there: that of the transmitter itself, if a mirror lies in between (a single scattering
   is counted by the tiles), and that of the rays of step 1 that came down in the same cell, `tile_size` wide.
3. As many straight lines go from the receiver to contacts of step 1. They are chosen by blocks of 32 m, in
   proportion to the power that a block sends on over the square of its distance. Rays find the walls close by,
   lines the bright ones far down the street. Each cell shares its power between the two in proportion to how often
   either finds it (multiple importance sampling, balance heuristic).
4. Of all pairs, `scattering_paths` are drawn per receiver by systematic sampling, in proportion to an estimate of
   their power at 3 GHz without polarization. A drawn pair keeps its power divided by its probability.

Each drawn path is then computed like any other: mirror points by the image method, Fresnel or slab coefficients,
the scattering pattern and the polarization at the carrier. The expected power does not depend on the numbers of
rays; more rays and paths make it vary less with the `seed`. In central London, with a million rays and 4,000 per
receiver (`atlas.TOWN_TRACER`), one draw differs from the mean of many by 1.4 dB (rms) at places behind buildings,
and by 6 dB at the darkest tenth, which has no other path. Checked against sums over all pairs of tiles between
three metal houses, the power of the sequences S-S, R-S and S-R agrees within 0.2 dB. The draw depends on the two
positions and the seed only, thus a link gets the same paths at every carrier and whatever else is traced with it.
Left out: edges between the bounces, and walls that waves pass through.

**Waves over several roofs** (`roof_waves=True`, `propagon.rooftops`). For each receiver a string is pulled tight
from the transmitter over all roof edges in the upright plane through both ends. If it touches two edges or more, a
path along it is added. Its strength is the field behind thin black screens at the edges that the string touches,
and at those that reach into the first Fresnel zone below it: the repeated Kirchhoff integral of Vogler (1982) and
Whitteker (1990). The integrals run along lines turned by 45 degrees in the complex plane, where the kernels are
bells, each of them as far and with as many nodes as it takes for 0.01 dB. Marching the same wave from edge to edge
on a grid of heights with Fourier transforms gives the same strength and phase. For `N` level edges it is `1/(N+1)` of
the field, as it should. The last edge matters most, because a wave that runs along a roof is short-circuited by its
surface. It is therefore the wedge of the tracer with its materials, not a screen. A path over a single edge
stays that of the tracer, weakened by the edges below it.

Against full solutions of Maxwell's equations in two dimensions (`tools/check_roofs.py`, `docs/roof-waves.json`),
for random rows of one to four concrete houses, the power 4 to 16 m behind the last house is 3, 5 and 8 dB too
strong at 450, 900 and 1800 MHz where the roofs are flat slabs: only the last roof short-circuits the wave here, in
truth each of them does. The spread from street to street is 2 to 3 dB. Real roofs have parapets, which catch the
wave before it runs along the roof. With parapets of 0.4 to 1.4 m the power is 4, 2 and 0 dB too weak. Pitched roofs
are higher than the box that a map makes of them, and there it is 4, 8 and 12 dB too strong. In the same streets a
path over one edge alone, without `roof_waves`, is 6 to 9 dB (flat) and 6 to 15 dB (pitched) too strong where there
is one, which is the case in half of them. Waves that go over some roofs and around others are left out.

**Trees from a map of heights** (`Scene.set_tree_map`, `Scene.fetch_tree_map`, `propagon.treemap`). Every straight
piece of every path is followed over the map in steps of half a cell. Between `base` (2.5 m) and the height of the
map there are leaves, and `d` metres in them cost `0.45 f^0.284 d` dB up to 14 m and `1.33 f^0.284 d^0.588` dB
beyond, with `f` in GHz (Weissberger 1982, trees in leaf). The wave that bends over the highest crown, as over a
knife edge (ITU-R P.526), is added in power, as in ITU-R P.833, so a tall forest does not cost more than the way
over it. Not counted: what leaves scatter, trunks, and the seasons. A row of single trees modelled with
`Scene.add_tree` (v7.5) has all of that, for scenes where each tree is known. The open map of Meta and the World
Resources Institute has a typical error of 3 m and shows some buildings as trees, which is why cells within 3 m of a
building count as empty.

Together, in central London (`tools/check_city.py --town`, the transmitter on the deck of the station, the town of
2015), they lower the rms error from 10.2 to 8.5 dB at the places that had a path before (TR 38.901 UMa: 10.5 dB).
The 9 % of the values that had none get one, 18 dB too weak on average. In a drive test of Vienna
(`tools/check_vienna.py`, `docs/vienna-measurements.json`; level, direction and tilt fitted for each cell and model)
the error falls from 11.1 to 9.8 dB (UMa 10.5, the loss of free space alone 9.2). A trace takes about twice as long.

## Parameter tables and simulation settings (v1.3)

A scenario can be described entirely by a parameter table (`propagon.ScenarioParameters`):
LSP means and spreads with frequency, distance, height and elevation dependence
(mu = mu0 + gamma*log10(fGHz) + ... ), decorrelation distances, the 28 inter-LSP
correlations, cluster settings, XPR, per-cluster spreads and a path-loss model
(`logdist`, `logdist_simple`, `constant`, `dual_slope`, `triple_slope`, `nlos`,
`satellite`). Tables load from JSON or `key = value` text (`propagon.read_conf`) and are
turned into a scenario by `propagon.GenericScenario`, which takes one table per
propagation state (LOS/NLOS/O2I) and a LOS-probability law. Bundled tables
(`3GPP_38.901_UMa`, `_UMi`, `_Indoor`) reproduce the built-in TR 38.901 Rel-18 classes
within calibration accuracy; utility scenarios `Freespace`, `LOSonly` and `Null` are
included.

Simulation settings: `use_3gpp_baseline=True` (no drifting, fixed delays and
directions, planar waves, as TR 38.901 7.5), `absolute_delays`, `random_initial_phase`,
`sample_density` with `Track.resample()`, `Simulation.set_speed()`, `run_many()` with a
progress bar and `Simulation.checksum()`.

## Spatial consistency and path generation (v1.4)

Random fields come from sum-of-sinusoids generators (`propagon.sos.SoS`): the wave vectors
sample the power spectrum of the chosen autocorrelation function (exponential, Gaussian,
or Gaussian up to the decorrelation distance and exponential beyond it) in 2 or 3
dimensions, at stratified quantiles so that one realisation already matches the ACF. ACFs
without a closed-form spectrum are fitted with non-negative spectral weights (least
squares), which gives the closest valid ACF when the target is not positive definite.

With `ssf_consistency=True` every small-scale random variable of TR 38.901 steps 5 to 10
(cluster delays and shadowing, angle signs and offsets, ray coupling, XPR, initial phases)
is drawn from its own spatially consistent field (Sec. 7.6.3.1, Table 7.6.3.1-2), evaluated
at the segment start; variables stay attached to their cluster when the delays are sorted.
`absolute_toa=True` adds the lognormal NLOS excess delay of Sec. 7.6.9.

Sub-paths: `legacy` (Table 7.5-3 offsets, sub-clusters), `laplacian` (offsets widened by
sqrt(2), ray powers weighted towards the cluster centre so the power-weighted rms spread
stays at c), `wideband` (Sec. 7.6.2.2: uniform offsets in (-2c, 2c), one delay per ray in
[0, 2 c_DS), unequal powers per eq. 7.6-6, ray count per eq. 7.6-8).

Drifting: `single` (last-bounce scatterer from the arrival angles; a first-bounce
scatterer from the departure angles for moving transmitters) or `multi` (both scatterers on
their rays, path length conserved, connecting segment as short as possible, at least
`scatterer_min_distance` from either array; rays without a solution fall back to a single
bounce and take the departure direction of that scatterer).

## Polarization, ground reflection and multi-frequency (v1.5)

Ground reflection (TR 38.901 Sec. 7.6.8) adds one path per LOS link, computed from the mirror
image of the receiver in flat ground at z = 0: delay d_GR/c, angles from the geometry, the
Fresnel coefficients R_par and R_per applied to the theta and phi field components, and an
amplitude d3D/d_GR relative to the direct path (both inside the K/(K+1) share). The ground is
a material name (`very-dry-ground`, `medium-dry-ground`, `wet-ground`, ITU-R P.2040 models),
a `Material`, a complex relative permittivity, or `"random"`: a spatially consistent choice
among the three grounds (50 m correlation distance). `False` switches it off; `None` follows
the scenario table (`GR_enabled`, `GR_epsilon`). `TwoRayGR` is free space plus this path.

`polarization="geometric"` replaces the four random phases of Step 10 by a Jones matrix per ray:
M = [[cos g e^{jk}, sin g e^{-jk}], [sin g e^{jk}, -cos g e^{-jk}]] e^{j phi}, with
g = arccot(sqrt(XPR_ray)) and k = arccot(sqrt(XPR_cluster)). XPRs scatter around a per-link
value drawn from N(mu_XPR, sigma_XPR). The matrix preserves power (unit-norm columns), so the
total received power does not depend on the antenna polarization, unlike the 3GPP form.

Multi-frequency: `run_multifrequency(method="3gpp")` (default) reuses every random draw so the
clusters scale with the frequency-dependent spreads (Sec. 7.6.5). `method="alternative"`
applies Sec. 7.6.5.1: delays and angles come from the anchor-frequency spreads with r = 1.5
and are the same at every carrier; the powers use the scaling factors g_DS, g_ASD, g_ASA,
g_ZSD, g_ZSA so that the realised spreads follow the spreads at each frequency (on average
within a few percent; one realisation can differ). LOS links scale the delays by
sqrt(1 + K/2) and the angles by sqrt(1 + K). All clusters are kept (no -25 dB pruning), so
cluster indices match across carriers.

## Antenna toolbox (v1.6)

`PatternArray` holds sampled far-field patterns: `e_theta` and `e_phi` of shape
(K, n_elevation, n_azimuth) in the local spherical basis, with geographic angles (elevation
from the horizon, azimuth counter-clockwise from boresight +x). Elements map to patterns
through `element_pattern`, so a 256-element panel with two slants stores two patterns.
Fields at any direction come from bilinear interpolation (complex, or SLERP: amplitude
linear, phase on the shortest arc) and are rotated into global coordinates exactly as for
the analytic arrays (TR 38.901 Sec. 7.1). The coupling matrix maps elements to ports.

Generators follow the published definitions: dipoles from the textbook far fields, the
TR 38.901 Table 7.3-1 element and polarization model 2 for 3gpp-3d/3gpp-mmw (K = M column
sub-arrays use the TR 36.873 tilt weights), TR 36.814 Table A.2.1.1-2 for the macro sector
antenna (theta measured below the horizon, so a positive tilt points down), the circular
aperture of TR 38.811 Sec. 6.4.1 for the parabolic reflector, and for `custom` the
parametric beam A sqrt(B + (1 - B) cos(e)^C exp(-D phi^2)) with
D = -4 ln((0.5 - B)/(1 - B)) / HPBW_az^2 and C = ln((0.5 - B)/(1 - B)) / ln cos(HPBW_el/2),
normalised to unit radiated power. Circular polarization uses two crossed short dipoles fed
with [1, +j]/sqrt(2) (LHCP) or [1, -j]/sqrt(2) (RHCP).

QDANT files store the fields as magnitude in dB and phase in degrees, one line per elevation
from -90 to 90 deg, plus grids, element positions in metres, the coupling matrix (columns
separated by spaces) and the centre frequency (300 MHz when missing).

## Tracks, layouts and channel tools (v1.7)

Track segments carry a scenario and an optional LOS/NLOS state. `Simulation.run` draws a new
set of large- and small-scale parameters at every segment start, with the segment's
scenario (a copy of the simulation with its own random fields, so changing scenario
decorrelates the parameters) and state, and cross-fades consecutive segments over `overlap`
times the length of the next segment (sin^2/cos^2 power ramps, LOS path faded in amplitude
when both segments are LOS). `correct_overlap` moves starts back by half that length so the
transition is centred on the nominal start.

`Channel.interpolate` interpolates amplitudes and delays linearly and the unwrapped phase
linearly or with a natural cubic spline, along the distance travelled. Times are first
mapped to distances with the snapshot times, which is how variable speed is applied after
the channel was generated at fixed spatial sampling. `quantize_delays` splits each path
over the two neighbouring taps with amplitudes (1 - f) and f.

`Layout` positions are local east/north/up metres; `reference` ties the origin to WGS84 for
KML, converted through ECEF (WGS84 ellipsoid, exact to well below a millimetre).


## Link-level models and scenario library (v1.8)

`propagon.cdl` implements TR 38.901 Clause 7.7. The CDL and TDL tables (7.7.1-1..5,
7.7.2-1..5), the scaling examples (7.7.3-1/2) and the reference scale factors (7.7.5.1-1)
are extracted from the V19.5.0 Word file. Delays are kept normalised (DS = 1) and multiplied
by `delay_spread`. A K-factor change scales the Laplacian clusters (Rayleigh taps) by
K_model - K_desired, where K_model is eq. (7.7.6-2) (LOS power over the sum of all other
clusters, about 9 dB for CDL-D; the first-tap K1 of the TDL notes is 13.3 dB), then divides
the delays by the new rms delay spread.

Angle scaling follows eqs. (7.7-5a..d): angles are taken relative to the power-weighted
mean (Annex A.4), wrapped, multiplied by s and translated to the desired mean. The scale
factor s is the smallest root of AS(s x) = AS_desired (Annex A.5) computed on the cluster
angles relative to their mean; this reproduces every entry of Table 7.7.5.1-1 to 1e-4
(CDL-D AOA 30 deg, which sits on the maximum of AS(s), to 0.02).

`CDL.channel` draws the 20 rays per cluster with the Table 7.5-3 offsets, couples them at
random (Step 2), uses the fixed XPR of the model (Step 3) and computes Steps 10-11 of
Clause 7.5 with every cluster a "weaker" cluster (Step 4). The LOS row of CDL-D/E has one
ray and the polarisation matrix diag(1, -1). Doppler follows eq. (7.5-25); with a moving
transmitter or scatterers, eqs. (7.6-45/46).

`CDL.spatial_filter` applies eq. (7.7-4): each cluster power is weighted by the TX and RX
filter gains at the cluster angles, after rotating the filters so their boresight points at
the strongest cluster (or a given direction).

`TDL.channel` sums 32 sinusoids with random angles and phases per tap and antenna pair
(classical Doppler spectrum). The specular part of a Ricean tap rotates at 0.7 f_D. Antenna
correlation is applied as `Rrx^(1/2) G Rtx^(1/2)^T`; `correlation_36104` builds the TS
36.104 Annex B.5.1 matrices (exponent (i - j)^2 / (n - 1)^2).

Scenarios: TR 36.873 V12.7.0 `3D-UMa` / `3D-UMi` (Tables 7.2-1, 7.2-2, 7.3-2, 7.3-4, 7.3-6
to 7.3-8), TR 37.885 V15.3.0 `V2X-Urban` / `V2X-Highway` (Sec. 6.2, Table 6.2.3-1) and the
measured industrial halls of Jaeckel et al. (arXiv:1906.12145, combined LOS/NLOS columns of
Tables II and III, cluster parameters from 38.901 InF). For V2X, a link in the same street has
a LOS path; with the probability of Table 6.2-1 it is NLOSv instead, uses the NLOSv column and
adds the blockage loss max(0, N(mu, sigma)) of Sec. 6.2.1. The vehicle antennas of Sec. 6.1.4
are `arrayant.generate("vehicular", ...)`.

## The last scenario families (v2.16)

Tables are extracted from the reports by `tools/extract_*.py`; the choices a report leaves open
are listed in the docstring of each module.

- `scenarios/winner2.py`, WINNER II D1.1.2 V1.2: Tables 4-4 to 4-7. The outdoor-to-indoor
  column lists the indoor terminal first, so its angles are swapped for a base station outdoors.
- `scenarios/m2135.py`, ITU-R M.2135-1 Annex 1: Tables A1-2, A1-3, A1-4 and A1-7.
- `scenarios/mmmagic.py`, mmMAGIC D2.2: Table 4.2 and Secs. 4.3.1 and 4.5.
- `scenarios/measured_uma.py`, Jaeckel (Ph.D. thesis, TU Ilmenau, 2017): Tables 4.2 and 4.3.
- `scenarios/d2d.py`, TR 36.843 A.2.1.2: the WINNER+ B1 constants come from 3GPP R1-131923.
- `Jaeckel2020_NTN_*`, arXiv:2010.01002 Tables III and IV.

Spread matching (`_matched_steps` in `clusters.py`), used by mmMAGIC, the measured cities and
the satellite tables, follows mmMAGIC D2.2 eqs. (4-8) to (4-22). Path 1 is the direct path
alone, with the share K/(K + 1). Delays are multiplied by the ratio of the drawn to the actual
delay spread. Angles start from a Gaussian draw, and the scale whose power-weighted spread is
closest to the drawn one is searched. TR 38.901 instead corrects delays and angles with
polynomials in K fitted for moderate K; at the 20 to 30 dB of satellite links these leave the
delay spread more than ten times too small. A link with one dominant path cannot reach every
angular spread, and then gets the closest one.

`propagon/lms.py` is ITU-R P.681-11 Annex 1 Sec. 6 with the Annex 2 tables: GOOD and BAD events
of lognormal length, a Loo distribution within each event, and linear transitions in dB. The
predicted distribution of the statistical method agrees with synthesised series within 0.05.

## Builders and spatial consistency at both ends (v2.17)

**Stages.** `Simulation.run` calls four steps per segment: `large_scale` (state, loss, spreads, K),
clusters (TR 38.901 Steps 5-10), scatterers (Sec. "Drifting") and coefficients. A `Builder` stores
the result of each step, and the state of the random generator before it, per link. A later
stage always reads the stored earlier ones, so edits carry through.

**Combining paths.** Received powers are conserved. A link with loss `L` and K-factor `K` has direct
power `K / (K + 1) / L` and scattered power `1 / (K + 1) / L`. Added clusters append their powers to
the scattered part; the loss, the K-factor and the normalised cluster powers follow. Along the
track, added clusters share the path-loss and shadowing trend of the link. Clusters with fewer rays
are padded with rays of zero power (group -1).

**Both ends.** With `link_consistency="both"` a parameter of the link between `a` and `b` is
`f(a, b) = sum [cos(k_n a + q_n b + phi_n) + cos(k_n b + q_n a + phi_n)]`, scaled to unit variance: the
link is reciprocal, and moving one end by `r` decorrelates it like the ACF at `r`. TR 38.901 gives
one decorrelation distance per parameter; it is used at both ends.

**Paired transitions.** The overlap is cut into as many intervals as the two segments have scattered
paths in common. Paths are paired by power rank. In the interval of a pair the old path falls as
`cos^2` and the new one rises as `sin^2`; the order of the pairs is random. Paths without a partner
(the weakest of the richer segment) share the intervals.

**K-factor along the track.** The direct and scattered amplitudes are rescaled at each snapshot
so that their mean power ratio is `K(x)` and their sum stays constant.

**Delays per antenna pair.** Each path stores the mean change of its length across the receive and
transmit arrays. A port gets the average over its elements, weighted with the squared port
weights. The two array offsets are added, which leaves out their product term (relevant only
when both arrays are in each other's near field).

**XPR.** When a parameter table correlates XPR with other parameters, the link draws an XPR from
the conditional distribution given the other seven, and the rays scatter around it.

**Streets of Berlin.** `tools/measure_street_lengths.py --box 52.47 13.30 52.56 13.47` on Overture
release 2026-12-16.0: 7,475 ways between crossings (junctions closer than 35 m merged), median 126 m,
mean 150 m, 5 % below 46 m, 5 % above 321 m; a lognormal with log-standard deviation 0.586.

## Satellites, meshes, analysis and calibrations (v1.9)

`propagon.orbit` propagates Keplerian elements with Kepler's equation (Newton iteration) and
the first-order secular J2 rates of the right ascension of the node, the argument of perigee
and the mean anomaly (Vallado, *Fundamentals of Astrodynamics*, Sec. 9.6; the same model is
used for non-GSO systems in ITU-R S.1503). The Earth is a sphere of 6371 km (TR 38.811) turning
at 7.2921150e-5 rad/s from its Greenwich mean sidereal time at the epoch (IAU 1982). Walker
delta constellations i: T/P/F put plane p at RAAN p 360/P and satellite s at argument of
latitude 360 (s/S + p F/T). TLEs are read as mean elements and propagated with the same model
(not SGP4), which places Vallado's test satellite 00005 within 6 km of the SGP4 result at
epoch. For a low orbit expect tens of km after a day. `Constellation.tracks` turns the satellite positions in the user's east-north-up frame
into tracks for `Transmitter(track=)`, so delay, Doppler and elevation-dependent parameters
come from the orbit.

`propagon.ntn_calibration` reproduces the TR 38.821 Sec. 6.1.1 single-satellite calibration:
beam centres on a hexagonal UV grid with the adjacent beam spacing of Table 6.1.1.1-6, beams
with the TR 38.811 eq. 6.4.1 aperture pattern and the maximum gain and EIRP density of Tables
6.1.1.1-1/-2, users uniform in the inner 19 hexagonal cells, attachment to the strongest
beam, interference from beams of the same colour (reuse 1, 3 or 2 x 2 polarizations) over 2 or
4 wrap-around tiers, free-space and gaseous loss, noise from the antenna temperature and noise
figure of Table 6.1.1.1-3. Medians of all 30 cases are within 0.3 dB of Table 6.1.1.2-1; the
5 % / 95 % coupling-loss points of the Ka-band GEO and set-2 cases are wider in the 3GPP
average (company spread) than the beam roll-off alone gives.

`propagon.calibration_36873` follows TR 36.873 Tables 8.2-1/8.2-2 with the 3D-UMa/3D-UMi
scenarios of v1.8. In phase 2 the channel of the strongest four sites is computed ray by ray
(TR 38.901 eq. 7.5-22 form) for 50 PRBs at t = 0; the other sectors enter the SINR with their
LOS-direction coupling loss. Eigenvalues are those of H H^H with path loss and shadowing
removed. The co-polarized 2 x 2 case matches. With the K=M=10 cross-polarized arrays the
eigenvalues and coupling loss are about 3 dB below the 3GPP median. Two of the 21 companies
report our values, and the later 38.901 campaign with cross-polarized ports matches Propagon in absolute
coupling loss, so the 3 dB look like a port-power convention of the 2014 campaign.

`propagon.mesh.diffraction_loss` approximates the Fresnel-Kirchhoff integral over the
obstructed Fresnel zone: rays run along curves of constant Fresnel parameter (nu_x, nu_y)
(offset nu sqrt(lambda d1 d2 / 2d) from the LOS line), each with the complex weight of its
cell, the integral of exp(-j pi (x^2 + y^2) / 2) over it divided by (1 - j)^2. Unblocked rays
add up to the received field, so a single screen in one plane is exact up to the cell size
(a half plane gives 6.02 dB, the knife-edge curve of ITU-R P.526 follows within about 1 dB
with the default 32 x 32 rays); obstacles at several distances block each ray wherever they
hit it.

## Materials and terrain (v1.11)

The material library holds the ten classes of TR 38.901 Table 7.6.8-1 and the 38 rows of
ITU-R P.2040-4 Table 3 (`itu-*` names). Each P.2040 row is a fit `eps_r = a f^b`,
`sigma = c f^d` (f in GHz) over one frequency band; a class with several rows (glass, metal,
grounds) uses the band that contains the carrier, and outside all of them the nearest band
with an extrapolation warning.

Slabs and layered walls use the characteristic matrix of each layer (P.2040 Sec. 2.2.2):
`[[cos d, j sin d / Y], [j Y sin d, cos d]]` with `d = k0 t sqrt(eps - sin^2 theta)` and the
TE admittance `Y = sqrt(eps - sin^2 theta)` (TM: `eps / sqrt(...)`), multiplied in order
and terminated in free space. The reflection and transmission of the stack follow from the
product; for an infinitely thick lossy layer they reduce to the Fresnel coefficients of
eqs. (31)-(32), and for one layer to the closed-form slab formula. With
`RayTracer(wall_model="slab")` wall reflections use the stack instead of a half-space.

Terrain comes from the Copernicus DEM (GLO-30, 1 arc-second, or GLO-90) on AWS Open Data. The
cloud-optimized GeoTIFF tiles are read by range requests (only the 1024 x 1024 blocks that
cover the area), decoded by a small built-in reader (DEFLATE, floating-point predictor), and
resampled onto the local east-north grid of the scene. The DEM is a surface model: buildings
and trees are in it; `remove_objects_m` applies a morphological opening of that width to keep
the bare ground under the explicit building meshes. In a scene the terrain is a triangle mesh
that blocks and reflects rays like any other surface.

`terrain_loss_map` computes the diffraction loss along each terrain profile with the Bullington
method of ITU-R P.526-16 Sec. 4.5.1 (eqs. 49-57) on an effective Earth of radius k x 6371 km
(k = 4/3 by default), with the knife-edge loss J(nu) of eq. (31).

## Places on the Moon and Mars (`propagon.atlas.worlds`)

**Ground.** Heights every 5 m within 2.2 km of the middle and up to 100 m apart at 10 km. The middle comes from a fine map where a public one exists: the
laser altimeter of LRO at the south pole of the Moon (5 m), stereo pictures of LROC at Apollo 17 (1.5 m) and of HiRISE on Mars (1 m), all CC0 from USGS
Astrogeology. Single wrong points of the two maps of the whole Moon, up to kilometres off, are left out first, and within 87 degrees south the polar map of 5 m takes their place. The map of Mars with a point every 200 m has hills that do not exist on 13 % of
the planet; where one lies near a place (Gusev, Meridiani, Ares Vallis) the laser map with a point every 463 m is taken around it. The coarse map of the whole world around it is moved by the median difference, and the step left at the edge of the fine map fades out
over 400 m. `meta["map_spacing_m"]` and `meta["fine"]` say which map a place has. Ground from a map with 59 m or more between its points is too smooth.
Shadows of single boulders and of anything smaller than the map are missing everywhere.

**Links on the ground.** The wave equation on the slice of ground below each link (`TerrainWave`, regolith in layers) at 0.44, 2.6 and 5.8 GHz. Higher bands
are left out: there the roughness that no map shows decides.

**Echoes.** Every piece of ground (20 m wide; 40 m with a satellite, which changes the sum by less than 0.2 dB) in sight of both ends throws back a wave by the radar
equation (`surface.ground_echo`). Twelve paths stand for all pieces: these are put in the order of their delay, their power is cut into twelve equal
shares, and one piece is drawn from each. The sum is exact, the phases are random, and 12 % of the power is in the other polarization. The
strength of the ground is known to about 6 dB. Echoes of echoes, and ground that only one end sees, are left out.

**Relay satellites.** 169 directions from 2 to 90 degrees, at 0.44, 2.25 and 27.25 GHz (Moon) or 0.44, 8.42 and 32 GHz (Mars). `Sky` moves the paths to any
orbit as for cities, with three additions for open ground. The direct wave and its mirror off the ground add as fields, with the extra way of the mirror in the
new direction. Behind a hill, the loss is that of a sharp edge that takes as much in the traced direction, seen under the new angle. The skyline of each
antenna, up to some 150 km away, decides exactly whether it sees the satellite; ground beyond the 10 km takes what a single sharp edge does. A wave that would lose more
than 30 dB at a single sharp edge in place of the hills nearer than that is left out, since real hills take some 20 dB more and the echoes are far stronger. Ridges more than 100,000
wavelengths away (1.1 km at 27 GHz) count as sharp edges. Far slopes count as echoes, not as mirrors.

**Checks.** `docs/worlds-benchmark.json` has the results for every place of the library (`tools/check_worlds.py`). Recommendation ITU-R P.2170 differs from the
losses by 2 to 12 dB (rms) in view and by 3 to 16 dB behind hills. Satellites between the traced directions, computed again: 0.4 dB off (median) above 20
degrees, 1.5 dB between 6 and 20, and 2.7 dB between 2 and 6 degrees, where one link in ten is off by more than about 9 dB. A coarse map in place of the
fine one changes the gain at 0.44 GHz by 2 to 20 dB (rms).

**Limits.** The only measured links on the ground of another world that we could compare with are those of Apollo 17 below 20 MHz, and the model of the soil
was set with them in view. We know of no measured echoes between antennas there. Far behind hills the losses are uncertain. On short
lines over real steep ground of the Moon they agree with exact solutions within 0.7 dB (rms) down to 80 dB below free space at 0.45 and 2.5 GHz. On lines of 4 km
pieces of ground three times finer change them by about 0.5 dB (rms) at most down to there at 0.44 and 2.6 GHz; the change passes 1 dB at about 70 dB with 5.8 GHz and at
about 60 dB with 27 GHz and above. Values beyond 90 dB say no more than that the link is very weak. The orbits of `lunar_relays` are plans, and the places of the satellites of `mars_orbiters` on their
orbits are assumed. The air and the dust of Mars are left out: below 0.1 dB on a clear day.

## Coverage and site planning (v1.12)

`coverage_map` evaluates every site on a receiver grid at a fixed height above the ground (or
terrain). With the ray tracer the power of each path is multiplied by the transmit antenna gain
towards its departure direction, so one trace serves all sectors of a mast; the gain map is the
sum over paths, the delay spread the power-weighted RMS delay, and the angular spread the
circular azimuth spread `sqrt(-2 ln |sum p e^{j phi} / sum p|)` of the arrival directions. With
the 3GPP engine the median path loss of the scenario is used with the LOS state of every
point taken from the map (a ray cast between the antennas); without a map it is drawn from the
LOS probability.

Received power assumes an isotropic receiver. The SINR of a point is the best-server power
over the sum of all other sites plus thermal noise; all sites transmit on the same carrier at
full load. Spectral efficiency is `min(0.6 log2(1 + SINR), 7.4)` bit/s/Hz (an attenuated
Shannon bound; both numbers can be changed).

`plan_sites` computes the candidate maps once and adds, one at a time, the candidate that
raises the objective most. For the coverage objective (share of points above a power
threshold) the objective is monotone and submodular, so the greedy set is within 1 - 1/e of the
best set of the same size (Nemhauser, Wolsey and Fisher 1978). SINR-based objectives are not
submodular; the greedy result is then a good starting point, not a bound.

Known limit: in ray-traced maps, points behind tall buildings that need more than one
diffraction get no path (see v1.10); the hybrid module adds the stochastic part there.

## Hybrid channels (v1.13)

`HybridModel` implements the map-based hybrid model of TR 38.901 Clause 8.4. For each link the
ray tracer supplies the deterministic paths (Step 3); only paths within 25 dB of the strongest
are kept and they are sorted by delay. The LOS state of the link is that of the trace. Then:

* Step 4 draws DS, ASA, ASD, ZSA, ZSD and K with the cross-correlations of the scenario table.
* Step 5 draws L'_RC random delays from an exponential distribution whose mean
  `mu = max(r DS + L_RT/(L'_RC + 1) (r DS - mean tau_RT), mean tau_RT)` accounts for the
  deterministic delays, scales them with C_tau in LOS and removes the first one and every random
  cluster closer than `tau_th = mu ln(1/(1 - p0))` to a deterministic delay.
* Step 6 gives random and deterministic clusters virtual powers from one exponential power-delay
  profile with per-cluster shadowing (K-factor added to the first deterministic cluster in LOS);
  the random powers are scaled by the ratio of ray-traced to virtual deterministic power, so the
  stochastic part follows the strength of the traced link.
* Step 7 draws random-cluster angles with the inverse wrapped-Gaussian (azimuth) and Laplacian
  (zenith) laws of Clause 7.5, centred on the power-weighted circular mean of the deterministic
  angles (ZOA at 90 degrees for indoor users).
* Steps 8-12 drop clusters 25 dB below the strongest, spread every cluster (deterministic or
  random) into M rays with the Table 7.5-3 offsets and the intra-cluster spreads, draw XPRs
  (deterministic clusters around their ray-traced XPR) and random phases.

The LOS path keeps its ray-traced polarization matrix (one ray). Ray matrices are normalised so
that each cluster keeps its power. Clause 8 sets the channel to zero when no path is found;
`no_path="3gpp"` instead generates a Clause 7.5 NLOS channel with the scenario's path loss and
shadow fading, a Propagon extension for coverage studies behind tall buildings.

Validation: for a link with a single NLOS ray-traced path, 300 hybrid draws give a median delay
spread and azimuth arrival spread within 8 % and 6 % of the TR 38.901 UMi medians.

## Measurement calibration (v1.14)

A measured link is an omnidirectional PDP given as multipath components (delay, power) with the
logged transmitter and receiver positions. `pdp_loss` compares it with the traced components:

1. Alignment. Without a synchronised sounder only relative delays are known. The measured PDP is
   shifted either so that its strongest component meets the strongest simulated one, or by the
   maximum of the cross-correlation of the two binned PDPs (dB above a floor 25 dB below the
   peak). `align="auto"` takes the correlation when its coefficient exceeds 0.5. With a
   synchronised sounder use `align="none"`, which keeps absolute delays and constrains positions
   much more strongly.
2. Peak matching. For every simulated component within 25 dB of the strongest, the best measured
   match of `|dtau| / 100 ns + |p_sim - p_meas|` (linear powers relative to each PDP's strongest),
   weighted by `exp(-tau / 500 ns)`.
3. Peak count. `0.5 |N_sim - N_meas| / max(N_sim, N_meas)`.
4. Shape. One minus the correlation of the aligned binned PDPs (smoothed over 5 ns).

The total is `0.7 (peak + count) + 0.3 shape`. The structure follows Ying et al. (2025), who use
peak matching and an unmatched-peak penalty with the same delay and weight constants. The shape
term and the exact combination are Propagon's.

`calibrate_location` searches the horizontal position of the TX, the RX or both within `d_max` of
the logged one. It runs a coarse grid over the whole disc, then a fine grid around the best point,
then a bounded Powell search. For both ends it alternates until neither moves by more than 10 cm.

`calibrate_materials` multiplies the permittivity and/or conductivity coefficients of chosen
materials (all frequency bands) by factors within one decade. It minimises the RMS path-gain error
over all measurements with the same bounded Powell search in log space. Parameters are only
identifiable when they change the received power by more than the measurement noise. Wall
conductivity, for example, barely changes reflections at a few GHz, so `fit="eps"` is the robust
default for few measurements.

## Measurement-based statistical model (v1.15)

`propagon.tcsl.TCSLModel` draws temporal and spatial structure separately: time clusters
(multipath arriving close in time, from any direction) and spatial lobes (main directions of
departure and arrival). Each subpath belongs to one cluster and is assigned uniformly at random
to one departure and one arrival lobe; angular offsets inside a lobe are Gaussian (Laplacian for
outdoor arrival azimuths). Total power comes from the close-in path-loss model.

| Item | Outdoor street (UMi) | Indoor office (InH) |
|---|---|---|
| Procedure | arXiv:1510.03081 Steps 1-12 | arXiv:2103.17127 Table IV |
| Temporal/spatial parameter bands | 28, 73 GHz (LOS: combined set) | 28 (all set), 140 GHz (common set) |
| Clusters | DU[1, 6] | 1 + Poisson(lambda_c) |
| Subpaths per cluster | DU[1, 30] | 1 + (1 - beta) delta + beta DE(mu_s) |
| Intra-cluster delay | (m-1)/B to the power (1+X), X ~ U(0, X_max) | Exp(mu_rho) |
| Minimum cluster gap | 25 ns | 6 ns |
| Lobes | min(5, max(1, Poisson(mu))) | DU[1, L_max] |
| Path loss (6.75-142 GHz) | arXiv:2410.17539 Table III | arXiv:2405.01358 Table III |

Propagon choices: (1) PLE and shadow-fading deviation are interpolated in log-frequency
between the measured bands and held outside them; (2) the temporal-spatial set of the nearest
band (log-frequency) is used; (3) with `delay_scaling="measured"` all delays are multiplied by
the ratio of the measured mean omnidirectional delay spread at `fc` to the one at the set's band
(measured means from the same two tables), which leaves powers unchanged; (4) lobe azimuths are
referenced to the LOS bearing and, in LOS, the first subpath is the exact direct path; (5) the
inter-cluster lognormal `logn(mu, sigma)` of the indoor tables is read as the parameters of
`ln(tau / 1 ns)`; (6) subpaths beyond the papers' measurable path loss (180 dB outdoor,
152/145 dB indoor) are dropped (`apply_threshold`).

(7) Delay-spread calibration (2.0.1, `ds_calibration=True` by default): the published
procedure, implemented as written, gives median omnidirectional RMS DS of UMi 28 GHz LOS 16.6,
NLOS 28.1, 73 GHz NLOS 32.2 ns and InH 28 GHz LOS 7.6, NLOS 16.3, 140 GHz LOS 2.1, NLOS 4.7 ns
(20,000 draws), against 16, 32, 39, 10.8, 16.7, 2.6 and 6.7 ns reported for the papers' own
simulators. All delays of a set are multiplied by the ratio (0.96 to 1.43, stored in
`data/tcsl_ds_factor.json` and refitted by `tools/fit_tcsl_ds.py`), which leaves powers and
angles unchanged and puts each median on the published one. `ds_calibration=False` turns it off.
(8) InH below 28 GHz: the subpath angular-offset deviations use the expected lobe RMS ASA, ASD,
ZSA and ZSD measured at 6.75 and 16.95 GHz (arXiv:2409.03013 Table I; 10 dB lobe threshold
against 15 dB for the 28 GHz set), interpolated in log-frequency to the 28 GHz set and held below
6.75 GHz. The 6.75 and 16.95 GHz time-cluster and lobe-count statistics are not openly
published, so the temporal structure still comes from the 28 GHz set.

Validation (default settings, measurement threshold on): median omnidirectional RMS DS UMi 28 GHz
LOS 16.2 vs 16 ns, NLOS 31.2 vs 32 ns, 73 GHz NLOS 39.2 vs 39 ns; InH 28 GHz LOS 10.2 vs 10.8 ns,
NLOS 16.4 vs 16.7 ns, 140 GHz LOS 3.0 vs 2.6 ns, NLOS 6.0 vs 6.7 ns (the 140 GHz sets are sparse,
1 to 3 clusters, so their medians move more with the threshold and the sample).

### Blockage, rain and foliage (`propagon.environment`)
- TR 38.901 V19.5.0 7.6.4 model A: self-blocking 30 dB inside (phi'_sb, x_sb, theta'_sb, y_sb)
  = (260, 120, 100, 80) deg portrait or (40, 160, 110, 75) deg landscape; four blockers with
  L = -20 log10(1 - (F_A1 + F_A2)(F_Z1 + F_Z2)), F = atan(+-pi/2 sqrt(pi/lambda r (1/cos(A) - 1)))/pi,
  + signs inside the blocker and - for the nearer edge outside. Step d (spatial consistency) is
  not modelled.
- Model B: vertical screens turned to face each path, four-edge knife edge (eq. 7.6-29/30), D1 +
  D2 - r for the direct path and D1 - r' for others; losses of several screens add in dB.
- Rain: ITU-R P.838-3, gamma = k R^alpha dB/km. Foliage: ITU-R P.833-10 eq. (1)-(4), (7) and
  the 60.5 GHz single-tree Weibull fits of Table 11.

## Setup files and ns-3 export (v2.0)

`propagon.config` reads a whole run from one TOML, JSON or YAML file: `[simulation]` (model
`3gpp`, `raytrace`, `hybrid`, `tcsl` or `coverage`, scenario, carrier, bandwidth, seed),
`[scene]` (`city_grid`, `geojson`, `osm` or `mesh`), model options (`[raytrace]`, `[hybrid]`,
`[tcsl]`), `[[transmitters]]`, `[receivers]` (`positions` or `grid`) and `[output]` (`dir`,
`formats`). Paths in the file are relative to it. `propagon run` writes `summary.json` and a
normalised `setup.toml` next to the results, so every result folder carries its own setup.
`csv` adds one table of paths per transmitter, `links.csv` (`3gpp`) or `coverage.csv` (`coverage`).
A setting that Propagon does not know gives a warning; `propagon check` lists such settings and
missing files without running anything, and returns 1.

`export_ns3_qd` writes the quasi-deterministic trace layout that the ns-3 `QdChannelModel`
reads (described from the reader's behaviour; no code from it is used):
`<scenario>Input/paraCfgCurrent.txt` (tab separated: numberOfTimeDivisions, totalTimeDuration
in s, carrierFrequency in Hz), `<scenario>Output/Ns3/NodesPosition/NodesPosition.csv` (x,y,z per
node; ns-3 matches nodes by exact position) and `<scenario>Output/Ns3/QdFiles/Tx<i>Rx<j>.txt`
with, per time step, the number of paths and comma-separated lines of delays (s), path gains (dB
power), phases (rad), zenith and azimuth of departure, zenith and azimuth of arrival (degrees).
ns-3 adds the propagation phase `-2 pi f tau` and its own antenna patterns, so the exported phase
is the path phase without it and antennas are not included. For 3GPP drops, export channels made
with single-port (omni) arrays: the phase is `angle(h) + 2 pi f tau` and the angles come from the
path records.

## AI/ML datasets (`propagon.ai`, 3.0 module 1)

Generators for the use cases of 3GPP TR 38.843 V19.0.0, each a `Dataset` (arrays with one UE per
row, `meta` with configuration, references and version; `.npz` save/load, `split`, `to_torch`).

| | CSI (`csi_dataset`) | Beams (`beam_dataset`) | Positioning (`positioning_dataset`) |
|---|---|---|---|
| Source table | 6.2.1-1 | 6.3.1-1, Clause 6.3.1 trajectories | 6.4.1-1, TR 38.857 Table 6-1 |
| Scenario | UMa (Dense Urban macro), ISD 200 m, BS 25 m | UMa, ISD 200 m, BS 25 m | InF-DH 120 x 60 m (or 300 x 150 m), clutter {0.6, 6 m, 2 m} |
| Carrier | 2 GHz, 10 MHz, 15 kHz | 30 GHz, 80 MHz, 120 kHz | 3.5 GHz / 100 MHz / 30 kHz or 28 GHz / 400 MHz / 120 kHz |
| gNB | (8, 8, 2) or (8, 4, 2) elements, (dH, dV) = (0.5, 0.8), 2 x 8 (or 2 x 4) x 2 ports | (4, 8, 2), 32 or 64 DFT beams | 18 TRPs at 8 m, (4, 4, 2) facing down or (4, 8, 2) 3 sectors |
| UE | (1, 2, 2) or (1, 1, 2) | two (1, 4, 2) panels, 4 or 8 beams each | (1, 2, 2), 1.5 m |
| Mobility | 80 % indoor 3 km/h, 20 % outdoor 30 km/h; prediction: outdoor, CSI every 5 ms | spatial: static, 80 % indoor; temporal: trajectory options 1-3 | static |
| Arrays | `H`, `W`, `eigval`, `snr_db` | `rsrp_dbm`, `best_tx`, `best_pair`, `snr_db` | `cir`, `toa_ns`, `first_path_ns`, `los`, `rsrp_dbm` |

Propagon choices where the tables leave them to the evaluator: UEs are dropped in the hexagon of
the centre site (minimum 35 m, TR 38.901 indoor floors) and served by the sector whose boresight
is nearest to their bearing (geometry-based association, as the beam study asks); CSI ports
combine 4 vertical elements with the TR 38.901 Sec. 7.3 tilt weights (zenith 102 deg); `H`
includes path loss and is sampled at PRB centres (`n_prb` defaults to floor(B / 12 SCS));
eigenvectors are of the per-subband covariance (4 PRBs). Tx beams are azimuth (uniform in sine
over +/-60 deg) x 4 zenith angles (95-110 deg), Rx beams 4 or 8 azimuths per panel; RSRP is the
mean over subcarriers and Tx polarizations, summed over Rx polarizations; Set B defaults to every
other azimuth at every other zenith. The TR 38.901 Table 7.3-1 element stands in for the TR
38.802 patterns. Positioning uses the absolute time of arrival of TR 38.901 Clause 7.6.9; the CIR
is the IFFT of the full-band response, tap n at n / B.

Metrics: `sgcs` (squared generalized cosine similarity per layer, mean over subbands) and
`beam_metrics` (Top-1, Top-K/1 and the average L1-RSRP difference of the Top-1 predicted beam,
genie Top-1 Tx beam per Option A). Example 27 scores non-AI baselines with them.

## Differentiable channel (`propagon.ai.diff`, 3.0 module 2)

`DiffChannel(rt, tx, rx, fc)` takes the path sets of `RayTracer.trace` (the faces each
line-of-sight or specular-reflection path hits) and recomputes every path in PyTorch: image
points, reflection points, the ITU-R P.2040 Fresnel coefficients (eq. 31-32) with complex
permittivity eps_r - j sigma / (2 pi f eps0), the polarization matrices, the lambda / (4 pi L)
spreading, the array phases and the OFDM response. The result is a differentiable function of the
transmitter and receiver positions, of eps_r and sigma per material, of the element positions and
of the bearing and downtilt of a TR 38.901 Table 7.3-1 element; each path carries its carrier
phase exp(-j 2 pi fc tau), as in `Paths.to_channel`. `check()` compares it with the ray
tracer (relative gain error about 1e-16; the downtilted element ignores the polarization tilt, a
difference of about 2 % at 10 deg).

Which faces a path hits is a discrete choice with no gradient, so it is held fixed while gradients
flow and refreshed by `retrace()` after large moves, as in other differentiable ray tracers.
Diffraction, diffuse scattering and penetration are not differentiable here.

Inverse problems:

* `locate` finds a receiver from its measured frequency response. The loss is the squared
  difference of the normalised delay profiles. It has many local minima on the scale of
  c / bandwidth, so an optional grid search (`search_radius`, `search_step`) scores candidates
  with profiles smoothed over `search_step` metres, the descent then runs from the `n_starts` best
  candidates with the smoothing narrowed to zero over the retrace blocks, and the run with the
  lowest final loss wins. By default (`coherent="never"`) the model profile adds the paths in
  power: the coherent profile swings with the carrier phase of paths that share a delay tap (here
  the direct path and its ground reflection), which puts local minima a centimetre apart. In the
  3 x 3 city grid at 28 GHz with 400 MHz, starts 6-8 m away all end 16 cm from the true position
  (the bias of the power sum where paths overlap; example 28, about 15 s on a CPU).
* `calibrate_materials` fits log eps_r and log sigma of the named materials by the mean squared
  error of the frequency responses at known positions; with four positions it recovers a changed
  concrete exactly in 300 Adam steps (about 1 s).

## Generative channel models (`propagon.ai.generative`, 3.0 module 3)

`ConditionalDiffusion(x_dim, c_dim)` is a denoising diffusion model (DDPM, arXiv:2006.11239) with
the cosine noise schedule of arXiv:2102.09672 and T = 100 steps. The noise predictor is a
multilayer perceptron (3 hidden layers of 128 SiLU units) on `[x_t, c, sinusoidal embedding of
t]`, written in NumPy with its own backward pass and trained with Adam (cosine learning-rate
decay). Inputs and conditions are standardised; the model, its normalisation and metadata are
stored as JSON (float32 weights in base64, about 200 kB).

Bundled models (`tools/train_generative.py` rebuilds them in about 5 minutes on a CPU; training
data from the release-18 TR 38.901 tables):

* `statistics_model`: the seven serving-link statistics of a Sec. 7.8 calibration drop (coupling
  loss, geometry, DS, ASD, ASA, ZSD, ZSA, spreads in log10) given scenario (UMa, UMi, InH) and
  log10 carrier. 2000 UEs at each of 12 carriers from 2 to 100 GHz that leave out 6, 30 and
  70 GHz. On those carriers the two-sample KS distance to a fresh generator drop is 0.02-0.09
  (0.14 for InH ZSD at 6 GHz), and the median distance of its percentiles to the 3GPP curves is
  within about 1.3 dB, 1.7 ns or 3 deg of the generator's own (`validate_statistics`). It
  inherits the generator's known differences from the 3GPP curves (DS 15-20 % low outdoors, InH
  ASA).
* `link_model`: path loss minus shadowing (plus O2I loss) and the five spreads of one link given
  scenario, carrier, log10 2-D distance, UT height and LOS / NLOS / O2I state (Secs. 7.4-7.5, LSPs
  from the correlated Sec. 7.5 Step 4 draw). On 30 GHz links the KS distance per scenario and
  state is 0.02-0.10.

`fit` takes any arrays, so the same model learns from measured statistics conditioned on
whatever the measurement records.

## Neural radio maps (`propagon.ai.radiomap`, v2.18)

`NeuralRadioMap` predicts the path gain on a 4 m ground grid (receiver at 1.5 m, 3.5 GHz) around
one transmitter from the building map alone, in about 0.05-0.1 s per 256 x 256 m map in NumPy,
instead of 0.6-0.8 s for the ray tracer it learned from (`RayTracer(max_depth=2, diffraction=True)`).

* Inputs per cell (`FEATURES`): building height, inside a building, map line of sight
  (`Scene.is_los`), log10 3-D distance, transmitter height, a Gaussian blob at the transmitter,
  the length of the direct ray inside buildings and the largest knife-edge parameter along it.
* Network: a fully convolutional dilated residual network (3 x 3 convolutions, dilations
  1-32, 32 channels, receptive field about 500 m) built from `propagon.link.nn`, so inference
  needs only NumPy and runs in the browser. Two outputs per cell: the excess loss over free space
  (`gain = -(FSPL + excess)`) and the probability that a traced path arrives at all.
* Training (`tools/train_radiomap.py`, `train_network`): PyTorch twin of the network on the CPU,
  loss = MSE of the excess loss on cells a path reaches + 0.5 x cross-entropy of the path / no-path
  output, rotation and flip augmentation, one-cycle learning rate. The bundled model saw 1,240
  generated cities (`random_city`: random rectangular and rotated blocks, 15-45 % built-up,
  6-45 m tall) with rooftop or street transmitters; 60 passes took 21 minutes on 4 CPU cores.
  Since 9.2 the bundled model is trained on maps of version 9.1.1; the one before had learned from maps of 2.18.

Accuracy against the ray tracer on 10 generated cities it never saw (`evaluate_radio_map`), on the
cells the tracer reaches:

| | RMSE | median abs. error |
|---|---|---|
| all cells | 10.2 dB | 3.4 dB |
| line of sight | 1.1 dB | |
| non line of sight | 11.0 dB | 4.5 dB |

On a 3 x 3 Manhattan grid (`scene.city_grid`, a layout unlike the training cities) the RMSE is
7.5 dB (LOS 0.9, NLOS 8.7; 8.3 dB with the model before 9.2). The no-path output flags 69 % of the cells where the tracer finds no
path and wrongly flags 3.5 % of the cells it reaches.

Limits: most of the NLOS error is in the labels themselves. With two bounces and one diffraction the
ray-traced map jumps between neighbouring cells (the RMS difference of NLOS neighbours is 8.9 dB),
and a network can only learn the local average. A constant per-state guess gives NLOS RMSE
15.7 dB and a linear fit on the same features 12.8 dB. The model is trained for one carrier,
grid and receiver height; other settings need retraining.

## Building loss, probe antenna and channel files (v2.19)

**Building loss.** `Simulation(o2i_low_loss=p)` chooses the low-loss wall model of TR 38.901 Table 7.4.3-2 with
probability `p`, otherwise the high-loss one. The choice comes from one random field over the
receiver position with `o2i_corr_dist` (50 m) as decorrelation distance, so neighbours share a
kind of building. `o2i_shared=True` seeds the wall loss, its random part and the indoor distance
from the receiver only, so every site sees the same building.

**Probe antenna.** `analysis.sphere_test_array` puts 28 vertical and 28 horizontal elements at one point, each
with the power pattern ((1 + cos psi)/2)^4 around one of 28 nearly equidistant directions.
Without spacing between the elements their amplitudes alone identify the direction, at any carrier.
`estimate_angles` finds it by least squares over both polarizations and `estimate_xpr` solves for the two
field components. A cluster of many rays gives its power-weighted mean direction.

**Beam explorer.** `plotting.mrt_pattern` uses the weights w = conj(j_v F_theta + j_h F_phi) of the elements at the target
direction, scaled to unit norm, and evaluates |F w|^2 everywhere.

**MAT-files.** `matfile` writes the MAT-file Level 5 format from its public description, in NumPy only. Dimensions
are `[rx, tx, path, snapshot]` with snapshots last, so in uncompressed files a block of
snapshots is contiguous on disk and partial reads touch only that block. One variable can hold up to 4 GB.

**External ray tracers.** `read_paths_csv` turns rows of delay, gain and optional phase and angles into channels:
h = sqrt(g) exp(j (phase - 2 pi fc tau)).

## Every other channel model (v2.21)

**IMT-2020 (`propagon.scenarios.m2412`).** Channel models A and B of Report ITU-R M.2412-0 for InH, UMa, UMi and RMa. The
tables in `data/m2412_tables.json` are read from the official PDF by `tools/extract_m2412_tables.py`. Model B follows
TR 38.901 and model A keeps its own values below 6 GHz. The optional InH models I and II are left out. The
cross-polarization deviation of 11 dB for indoor users of UMi model A is used as printed.

**COST 2100 (`propagon.cost2100`).** Clusters are fixed in space and seen from their visibility regions. A user's cluster
amplitude follows the smooth region gain of the model; the base station and user sides of twin clusters
are joined by a link delay. Distances are exact for every antenna element at both ends. The extension
for large arrays (arXiv:1905.04931) adds visibility regions along the array and a Gaussian gain per
component around the user. Parameter sets: arXiv:1905.04931 Table II (indoor LOS; outdoor NLOS with
a physically large array) and MAMMOET D1.2 Table 7.1 (outdoor LOS and NLOS). Checks: the mean number of
visible clusters is 15.2, 15.6 and 14.5 against the published 15, 15 and 14, and 31.4 against 31.0 along the
large array. With nine users around one twin cluster the component gain lowers the condition number
of the channel (128 antennas) from 10.9 to 7.3 dB, the direction reported in the paper. With randomly
placed clusters in the full indoor set the change is below 1 dB; the paper finds about 10 dB with the
cluster positions of its measurement.

**ITU-R models (`propagon.itu`).** Written from the text of P.1812-8, P.452-18, P.526-16, P.528-5, P.1546-6, P.2108-2 and P.2109-2.
Against ITU's validation files: P.1812 within 5e-8 dB (63 cases), P.452 within 0.0004 dB (595 cases). P.528
against the tables of the Recommendation: median difference 0.09 dB and 95 % below 0.6 dB over 21,200 points;
close to the radio horizon single points differ by up to 37 dB. ITU-R does not allow its digital maps and
curves to be redistributed, so they are fetched from itu.int on first use.

**ITU-R models for short links (`propagon.itu.short_range`).** Written from the text of P.1238-13 (indoors) and P.1411-13
(outdoors, up to about 1 km), both of September 2025. `p1238` and `p1411` need only the kind of place, the distance and the
frequency (0.3 to 300 GHz indoors, 0.45 to 300 GHz in a town). The other functions use what is known of the place:

| Function | Section | Range |
|---|---|---|
| `p1238(d, fc, environment, los)` | P.1238-13 Tables 2 and 3 | office, corridor, factory, conference room |
| `p1238_floor_loss`, `p1238_power_law` | P.1238-13 eq. (2), Table 5 | floors in between, 0.9 to 5.8 GHz |
| `p1411(d, fc, environment, los, above_roof)` | P.1411-13 Tables 4 and 8 | towns with high or low buildings, houses |
| `p1411_los` | 4.1.2 | along a street, with a breakpoint up to 15 GHz |
| `p1411_corner` | 4.1.3 | round a corner, 0.8 to 38 GHz |
| `p1411_over_roofs`, `p1411_over_roofs_suburban` | 4.2.2 | mast above the roofs, 0.8 to 26 and 38 GHz |
| `p1411_low_terminals`, `p1411_street_grid`, `p1411_residential` | 4.3 | two devices near the ground, 0.3 to 26 GHz |

The losses are medians. `rng=` in `p1238` and `p1411` draws random locations, which without line of sight never lose less
than free space. Four places of P.1411-13 needed a reading. Equation (14) has lost its minus sign, which P.1411-8 still has.
"log" in equation (30) is read as log10. Equation (82) gives the visible distance among houses in kilometres, although the text says
metres: with metres one could see 4 cm. Equation (65) takes the line-of-sight loss of Sec. 4.1.2, as (69) does, where its text says 4.1.1.
ITU has no validation files for these two Recommendations that we know of. The checks are Table 9 and Figure 6 of P.1411-13, free
space close by, no jumps between the regions, and the COST 231 model, whose equations are the same in part. Not included: delay
and angular spreads, and the exponents for particular narrow antennas (P.1238-13 Table 4). Example: `examples/95_short_links.py`.

**Longley-Rice (`propagon.longley_rice`).** Adapted from NTIA's public-domain implementation, whose authorship is acknowledged
in the file. 6,000 random links, point-to-point and area mode, agree within 1e-5 dB.

**Planning formulas (`propagon.empirical`).** TR 43.030 Annex B and ITU-R SM.2028-2. Inputs outside the fitted range warn.

**Dominant path (`propagon.dominant`).** One route per receiver, chosen for the least total of distance, wall and corner loss.
The result equals an exhaustive search on 60 random plans.

**Tunnels and trains (`propagon.tunnel`, `propagon.trains`).** Image rays and waveguide modes use the same wall reflection. The
fitted decay of the rays (0.00339 dB/m) matches the lowest mode. Straight rectangular tunnels only; the next paragraphs have
the others. Trains: the single-tap, single-frequency-network and head-switching profiles of TS 38.101-4 Annex B.3.

**Tunnels of any shape (`propagon.underground`).** Waves in a tunnel many wavelengths wide nearly vanish on its walls. Their
pictures across the tunnel solve `laplace(psi) + kt^2 psi = 0` with `psi = 0` on the wall, found with elements of high order.
The walls take power through `Zs/Z0` and `Z0 Ys`, `1/sqrt(e - 1)` for a field along the wall and `e/sqrt(e - 1)` for one that
stands upright on it, times the square of the slope of `psi` at the wall. On sloping walls the two mix, which turns the
polarisation. A bend adds `k^2 (2 y/R - (y/R)^2)`, in the coordinates of the bend, and couples the waves. The sharper it is and
the higher the frequency, the more waves it takes; a warning says when `Line(..., modes=...)` is too small. Where a train begins
or ends, or a side street opens, the fields on both sides are matched over the opening. Bumps of height `h` and length `l` take
`exp(-2 (k h)^2 sin(a) m)` from a reflection at the grazing angle `a`, with `m` the mean of the sine over all directions into
which they scatter. The likeness of two places on a wall falls as `exp(-distance / l)`, as in a scanned mine.

**What uneven walls scatter (`propagon.underground.scatter`).** The power that bumps take from the guided waves goes on in other
directions, turns into side tunnels and arrives late. It is followed by 24,000 rays. Each one draws its own lots, always the
same ones, so that every computer gets the same result. With other lots the mean level at one place changes by 0.3 to 1.7 dB
(standard deviation), most of it in side tunnels and far behind crossings, and a delay spread by up to 0.35 ns; `Line(...,
rays=...)` sends more of them. The antenna gives them the power and the steepness of the waves that fit into the tunnel. At a
wall a ray is scattered with the share `1 - exp(-4 (k h)^2 sin(a) m)`, else reflected as Fresnel says. A scattered ray changes
its wavenumber along the wall by one draw from the spectrum of the bumps if they are low, and by many if they are high in
wavelengths. How much goes from one direction to another is the same there and back. It follows the small-slope approximation
for a single change. For many changes it lies between this and small mirrors (Kirchhoff's method), one third of the way in
decibels. This third is the only number that is fitted, to exact solutions between two uneven plates. The field turns as on a
small mirror that sends the ray this way. Rays drift outwards in bends, bounce off trains and enter side tunnels. None leaves
the outer wall of a bend flatter than the lowest wave that creeps along it, `1.9 (k R)^(-1/3)`. Few find a way into a side
tunnel. Thus eight scouts, each with an eighth of the power, go along with every ray that comes near a crossing, and only they
are counted in the side tunnels. Only mean powers come out, without phases, and only for walls with a length of their bumps.
`Field.mean_loss`, `delay_spread` and `reach` include them, `Field.loss` and `gain` do not. Left out: what the antenna sends
backwards, and what comes back out of a side tunnel.

**Close to the antenna (`propagon.underground.rays`).** Rays across the tunnel run like a ball on a billiard table with the shape
of the cross-section, whatever their speed along it. All ways between two points over up to 14 reflections are found once, with
the width of the bundle after each curved wall, and serve at every distance. Modes hand over to rays gradually, by their
wavenumber across the tunnel: every wave is counted once.

**Soil and rock (`propagon.underground.Earth`).** Electric and magnetic dipoles, coils and wires above, in and below flat
layers, by Sommerfeld integrals along a path that avoids the poles; no approximation for depth or distance. Moist soil follows
Mironov, Kosolapova and Fomin (2009): the refractive index of the dry soil plus that of the water bound to its grains and of the
free water, each with its relaxation and its ions, set by the share of clay. Recommendation ITU-R P.527-6 can be chosen instead.
Below about 1 GHz its formula goes wrong for some soils: water in sand then amplifies, and dry clay gets a negative
permittivity. Such cases raise an error. A coil under ground loses power into the rock around it, which `Earth.ohms` adds to its
resistance. The quality of a call through rock compares the magnetic field with natural noise (P.372-15), weakened on its way
down, and with the noise of the receiver.

**Checks of the underground model** (`tools/check_underground.py`, results in `docs/underground-benchmark.json`, measured values
with their sources in `docs/underground-measurements.json`, except those of the coal mine and the coils, whose papers do not allow
copies):

| Against | Result |
|---|---|
| Road tunnel, Massif Central, France, 2.5 km, 900 MHz; one free constant | 9.4 dB/km, measured 9.5; fades at 749, 1205, 1700 and 2179 m, measured 750, 1193, 1693 and 2167 m; means over 100 m differ by 2.2 dB (rms) |
| The same at 2.1 GHz | means over 100 m differ by 3.9 dB (rms), half of them by less than 1.7 dB, near 1.7 km by up to 13 dB; 3.4 dB/km, measured 0.5 |
| Iron mine, Kiruna, Sweden, 2.45 GHz, delay spread | 1.9 to 4.6 ns with smooth walls, 2.3 to 4.2 with walls as uneven as in the mine in Slovenia, measured 2.3 to 12 ns |
| Mine, Litija, Slovenia, 4.0 GHz, delay spread, eight places up to 30 m | with the scanned bumps 1.3 to 1.9 ns beyond 10 m, measured 1.1 to 1.4; closer by 1.8 to 2.1 ns, measured 1.8 to 2.2; with smooth walls 1.6 to 3.1 ns. Late echoes at 35 m (3.6 ns measured, 1.2 computed) are not in the model |
| Basement tunnel, Linkoping, Sweden, 3.5 GHz, delay spread | 1.0 to 2.5 ns, measured 2.7 to 15.5 ns: its metal pipes and doors are not in the model |
| Around a corner in a dam, 455 MHz to 5.8 GHz (doi:10.19150/trans.7324): loss from the main tunnel to one place in the side tunnel, 15 values | 7.9 dB (rms) with 70 m to the corner, 5.2 with 10 m; nothing is fitted |
| The same in a coal mine, 90 m to the corner, 8 values | 8.7 dB (rms) with smooth walls, 7.6 with the bumps of the mine in Slovenia, 7.5 and 8.0 with lower ones; for an antenna along the side tunnel 6 to 10 dB (4 values). The paper does not say how uneven the walls are |
| The same in a small mine full of cables, rails and steel, 8 values | 15 dB (rms), and 24 dB for an antenna along the side tunnel (4 values): metal things in tunnels are not in the model |
| Coal mine, India, 2.4 GHz, 1 to 20 m (arXiv:1501.05802) | 3.5 dB (rms), little better than free space (3.7 dB): the readings scatter by 2 to 8 dB |
| Two coils of 10 cm in dry sand, 8 MHz, 0.4 to 2.2 m (arXiv:1503.02519); one free constant | 2.9 dB (rms) side by side, 3.4 face to face; the paper does not say how they stood |
| Radios 15 and 30 cm deep in four fields in Tasmania, 433 MHz, 3 to 200 m (doi:10.3390/s19194232) | fall with distance within 2.1 dB (rms, one free constant per field and depth); 15 cm more soil cost 12 to 18 dB, computed 2 to 8 dB; levels of the fields and depths within 9.4 dB (rms, one free constant for all) |
| Permittivity of 20 soils in laboratories, 0.3 to 19 GHz, 759 values (doi:10.5281/zenodo.25375861) | real part within 11 to 17 % (rms); loss factor 0.8 to 1.1 times the measured one (median of a band), two thirds of the values within a factor of 2.1 at 0.3 GHz, 1.5 at 1.4 GHz and 1.3 from 5 GHz |
| 100 of these values, from 10 soils that the model was not made from, 0.3 to 5.8 GHz | real part within 12 to 19 % (rms); loss factor 1.0 to 1.4 times the measured one, two thirds within a factor of 1.3 to 1.8 |
| Wavenumbers of the modes of a round tunnel against the zeros of the Bessel functions | the first 100 within 3e-10, all 300 within 1e-4 |
| Level in curves of 80 and 250 m radius of an arched tunnel, 1.5 GHz, waves against rays, up to 115 m into the curve | within 0.8 dB |
| Rays against modes in a round tunnel, 45 to 150 m | mean levels within 0.5 dB, the turned field within 0.9 dB |
| Scattered waves against the theory of coupled waves, bumps of 2 cm over 0.25 to 2 m, 900 MHz, 6 to 150 m | levels within 1.2 dB, most within 0.5 dB |
| The same for high bumps, in two dimensions: 25 cm over 2 m (0.9 and 2.4 GHz) and 5 cm over 0.5 m (0.9 GHz) on two plates 2.4 m apart, against exact solutions after 5 to 40 m | power that goes ahead 1.5 dB (rms), 1.0 dB too high on average, 4 dB at most. Such solutions were also used to set the law |
| Train, finite differences on a grid of 5 cm | levels within 0.05 dB; field 6 to 23 % apart, less than half of that on a grid of 2.5 cm |

Not compared with measurements yet: calls through rock.

**Measurement-based model.** `TCSLModel` also covers:

| Item | UMa | RMa | Factory (InF) |
|---|---|---|---|
| Time clusters and lobes (arXiv:2305.01828 Tables 1-3) | 28, 140 GHz | 28, 140 GHz | 140 GHz |
| Path loss | 2, 28, 142 GHz | 73 GHz, base station 10-150 m (arXiv:1703.10300) | 142 GHz |

The source gives UMa the cluster statistics of UMi and RMa one cluster of one or two paths; these are the
published choices, not separate fits. `delay_scaling` has no effect here because no measured spreads at
other carriers are published. The factory LOS probability is the mean of the four TR 38.901 factory halls.

*Moving users* (`TCSLModel.channel`, after arXiv:1908.09762 Sec. III). Shadowing and the LOS state come from random fields
shared by all users of a base station. Every 10 to 15 m of track is a segment with its own clusters. A subpath of
length L arriving from direction a comes from the image point p0 + L a, which gives the exact delay, phase and
arrival angle at every position. The departure angle follows from the user's motion seen through the same reflections,
u(p) = L d + R (p - p0), with R the rotation (even number of reflections) or mirroring (odd) that maps -a to d.
Clusters of neighbouring segments are exchanged one at a time, the weakest first, and the total follows the path loss.
The small-scale paths of two users are independent even when they stand close together.

**METIS.** The tables of METIS deliverable D1.4 are not included: the project's web site no longer exists, and CORDIS, the EU's
archive, does not hold this report. The map-based part of METIS has a counterpart here in the ray tracer and the map-based
hybrid model of TR 38.901 Clause 8 (`propagon.hybrid`).
## CSI compression and prediction (`propagon.ai.csi`, v2.24)

Reference tasks for the two CSI use cases of TR 38.843 Sec. 6.2, on `csi_dataset` channels
(Table 6.2.1-1: UMa, 2 GHz, 32 ports, 4 UE antennas, 10 MHz, 14 subbands of 4 PRBs). The score is
the SGCS of the layer-1 eigenvector, averaged over subbands and users.

**Compression benchmark.** `etype2` is the Rel-16 enhanced Type II codebook of TS 38.214 V19.5.0
Sec. 5.2.2.2.5, rank 1: `paramCombination-r16` 1-8 from Table 5.2.2.2.5-1, the reference amplitudes
of Table 5.2.2.2.5-2, the differential amplitudes of Table 5.2.2.2.5-3 and 16-PSK phases. The
payload is counted from the index ranges of that clause (N3 <= 19, R = 1). How the UE picks beams,
delay bases and coefficients is not specified; Propagon picks the most power, and leaves a
coefficient out of the bitmap when zero is closer than the smallest level.

**Compression model.** `CSICompressor` keeps the codebook's strongest L beams and M delay bases, sorted by power
(the basis bits say which were chosen and their order, which the decoder needs) and compresses the 2LM coefficients with an encoder / decoder network (two hidden layers of
256 GELU units, sigmoid latent, 2-bit scalar quantization trained with the straight-through
estimator). Fewer bases pay off at small payloads (found by the AI benchmarks): bundled model X
uses L = 2, M = 3 (22 basis bits) and 29 latents (80 bits), Y L = 4, M = 5 (37 bits) and 46 latents
(129 bits), Z L = 4, M = 7 (44 bits) and 95 latents (234 bits). Trained on 56,000 users, tested on
2,000 others.

**Prediction.** `prediction_windows` cuts `purpose="prediction"` datasets (CSI every 5 ms) into 4
observed snapshots and the one 5 ms later. Benchmark 1 is the nearest historical CSI, benchmark 2
a Wiener predictor (one complex 4-tap filter fitted by least squares at each speed). `CSIPredictor`
works in the beam-delay domain: a network of two hidden layers of 64 units, shared by all taps,
maps a tap's last values (relative to the newest) and its relative power to the next value. It was
trained on 10, 30 and 60 km/h together.

Results on unseen users, next to the company results of the TR 38.843 V19.0.0 workbooks (Table 1
compression rank-1 sheets, 24 entries; Table 6 prediction, 36 entries; `compare_38843`):

| | Propagon | companies (median) |
|---|---|---|
| codebook, X (<= 80 bits) | 0.757 (65 bits) | 0.705 |
| AI gain at the same payload, X | +0.055 (80 bits) | +0.062 |
| AI gain, Y (100-140 bits) | +0.016 (129 bits) | +0.037 |
| AI gain, Z (>= 230 bits) | -0.013 (234 vs 228 bits) | +0.047 |
| nearest CSI, 30 km/h | 0.757 | 0.759 |
| Wiener, 30 km/h | 0.879 | 0.944 |
| AI gain over nearest CSI, 30 km/h | +0.170 | +0.172 |
| AI gain over nearest CSI, 60 km/h | +0.068 | +0.098 |

Limits: the AI compressors are small dense networks (about 0.2 M weights; company models are often
transformers with millions), gain much less than the company median and do not beat the codebook at the highest payload. Rank 1 only; no
UPT (system-level) results; the bundled models are for this one configuration.

## Benchmarks (`propagon.benchmarks`)

Edition v2: 32 frozen `.npz` files (eight tasks; train, val, test, shift), built by
`tools/build_benchmarks.py`, listed with SHA-256 checksums in `data/index_v2.json` and downloaded on
first use. A published edition never changes. Edition v2 replaces the two beam tasks of v1, where the
transmit beams pointed the wrong way (corrected after 9.0.0), and keeps the v1 files of the other six tasks.

| Task | Source | Test | Shift | Main score |
|---|---|---|---|---|
| radio-map | scenario library atlas-1, 3.5 GHz, 5 m grid | 16 other cities | Africa and Oceania | RMSE of the excess loss on reached cells |
| csi-compression | TR 38.843 Table 6.2.1-1, UMa, 32 ports, 14 subbands, layer 1 | other deployments | UMi, 10 m mast | SGCS, mean of 64, 128 and 256 bits |
| csi-prediction | TR 38.843, UMa, 30 km/h, 16 ports, observation noise -20 dB | other deployments | 60 km/h | NMSE over 5 to 20 ms |
| beam-spatial | TR 38.843 Table 6.3.1-1, 8 of 32 beams | other deployments | UMi | top-1 |
| beam-temporal | the same, five looks 80 ms apart, 30 km/h | other deployments | 90 km/h | top-1 over the next four |
| positioning | TR 38.843 Table 6.4.1-1, InF-DH {60 %, 6 m, 2 m}, thermal noise | same hall | another hall, {40 %, 2 m, 2 m} | 90th percentile error |
| materials | generated scenes, `RayTracer(max_depth=2, diffraction=True)`, 1 dB noise | other scenes | 28 GHz | median error of the permittivity |
| measured-rss | POWDER RSS (CC BY 4.0), the dataset's own 'grid' split | blocks never measured | November | RMSE above noise floor + 3 dB |

Choices of the benchmark, not of a specification: the split sizes, the payload budgets, the noise
levels, the shift conditions and the choice of the main score. Deployments are separate simulation seeds (125
devices each), so train and test share no large-scale parameter field; in `positioning` train and test
share the hall on purpose (fingerprinting needs a survey), but small-scale clusters are drawn per link.
Validation data of `measured-rss` is whole 150 m tiles of the training blocks. RSS of receivers without
training data is left out, and receivers without a transmitter-off recording take their weakest 1 % of
training links as noise floor.

`score` recomputes everything from the predictions. The 95 % interval is a bootstrap over groups: cities
in `radio-map`, transmitter positions in `measured-rss`, samples elsewhere. It covers the finite test
set, not the randomness of training. `evaluate_codec` counts a payload from the bits a decoder really gets.

Reference methods (`reference.py`) are deliberately plain. `materials / ray-tracer-fit` is a
regularised Gauss-Newton inversion of the tracer that made the data, so it shows what the noise
allows rather than what a real street would. `radio-map / network-real` is the network of
`propagon.ai.radiomap` trained on the 60 training cities. `csi-prediction / network` sees one series
at a time (one beam, delay tap and receive antenna) and learns from the 30 km/h training split;
`network-any-speed` adds as many random series, each the sum of one to four clusters of ten waves at a
speed drawn between 0 and 66 km/h. At 30 km/h both reach -5.1 dB. At 60 km/h the first fails (9.6 dB)
and the second holds (-3.5 dB). `csi-compression / network` is a `propagon.ai.CSICompressor` per
budget, trained on the training split and seven symmetric copies of it (another phase between the
polarisations, polarisations swapped, directions and delays mirrored). Its report is written out as
bits: 4 for the beam group, 4 for each beam and each delay after the first, both in the order of their
power, and 2 per latent value. It uses 2 beams and 3 delays at 64 bits, 4 and 5 at 128, 4 and 7 at 256
(best on the validation split). It beats the enhanced Type II codebook at 64 bits (SGCS 0.789 against
0.776) but not at 128 (0.833, 0.846) or 256 (0.861, 0.897).

and the second holds (-3.5 dB).

## Learned calibration (`propagon.ai.calibration`, `propagon.ai.bayes`, v2.23)

A fit returns samples of the posterior `p(parameters | measurements)`, proportional to the
likelihood times the prior.

**Inference (`bayes`).** Every parameter is a function of an unbounded variable `u`: `a + b u` (normal
prior), `shift + exp(a + b u)` (log-normal) or a logistic curve (uniform). `method="gradient"`
climbs the log posterior with BFGS and uses the inverse Hessian as the covariance (Laplace
approximation, in `u`). `method="hmc"` runs Hamiltonian Monte Carlo (Neal 2011) in coordinates whitened by
the covariance, which is re-learned twice during warm-up; trajectory length uniform in
0.4-1.4 times pi/2, step size by dual averaging (Hoffman and Gelman 2014, target acceptance
0.9). Split R-hat, effective sample size and divergences are checked and a warning is raised.

**Materials (`infer_materials`).** The tracer finds the paths once; materials do not move them. The
`half-space` engine recomputes line of sight and reflections in NumPy with the analytic derivative
of the Fresnel coefficients (they are analytic functions of the complex permittivity), and keeps the
traced power of other paths. The `full` engine differentiates every path kind with
`propagon.difftrace`. Observations are the total path gain of a link, or single components paired
one to one by absolute delay; there the `half-space` engine uses only line of sight and
reflections, because the traced power of the other paths belongs to the library materials. Residuals in dB are Gaussian (or Student-t with 4 degrees of
freedom) with a fitted standard deviation, which holds the measurement and the model error. Default
priors: `eps_r - 1` log-normal around the library value (factor 1.6), conductivity log-normal
(factor 3). Several carriers share one parameter through the library's frequency law.

**Path loss (`infer_pathloss`).** `loss = B_s + 10 n_s log10(d / d0) + sum(w_k x_k) + shadow`, with
`B_s ~ N(B, tau_B)` and `n_s ~ N(n, tau_n)` per site. Links below the noise floor contribute
`log Phi((mean - limit) / sigma)`. With positions, the shadowing covariance is
`sigma^2 ((1 - q) exp(-distance / D) + q I)`. Sites with 8 or more values above the floor are sampled by
their own level, others by their deviation in units of the spread.

**Tables (`infer_table`).** For each large-scale parameter a shift of the mean and a factor on the
standard deviation of the base table; trends and correlations are kept.

**Checks** (`tools/check_calibration.py`, numbers in `docs/learned-calibration.json`).

* Simulated fits with parameters drawn from the prior (100 per row), and how often the true value of a
  parameter lies in the interval:

| case | 50 % interval | 90 % interval | runs with a convergence warning |
|---|---|---|---|
| materials from link gains | 50 % | 89 % | 0 |
| materials from path powers | 49 % | 89 % | 14 |
| path loss, 6 sites, 20 % of the links below the floor | 54 % | 92 % | 0 |
| path loss, correlated shadowing | 52 % | 92 % | 0 |
| scenario table | 52 % | 92 % | 0 |

  The warnings come from short chains (600 draws) on very precise path powers, where reflections near the
  Brewster angle make the posterior sharply folded. More draws help in most cases, not in all.
* The sampler against `emcee` on one material posterior: medians within 0.5 % for the permittivities.
* Glass wall of a university hall (Lafir et al., Zenodo 10.5281/zenodo.22924163, CC BY 4.0). The data
  has components without identified reflectors; those off the glass wall were found from their
  departure and arrival angles, and the wall distance computed from each component alone agrees
  within 0.6 m. Permittivity 5.6 (90 % interval 4.5-7.2), ITU-R P.2040-4: 6.58 at 234 GHz, 5.79 at
  318 GHz. The conductivity stays at its prior: reflections at these frequencies do not depend
  on it. Assumed: vertical polarization, one thick pane.
* POWDER campus (Zenodo 10.5281/zenodo.10962857, CC BY 4.0; 462.7 MHz, 25 fixed receivers, about 40 % of
  the links below the noise floor), test split of the dataset, mean of 5 training draws:

| training links per receiver | RMS error | least squares | in the 90 % interval |
|---|---|---|---|
| 3 | 7.4 dB | 10.9 dB | 95 % |
| 5 | 7.0 dB | 9.9 dB | 94 % |
| 10 | 6.5 dB | 8.3 dB | 94 % |
| 20 | 6.4 dB | 7.0 dB | 93 % |
| 50 | 6.3 dB | 6.8 dB | 94 % |

  A receiver with no measurement of its own, predicted from the other 24: 7.3 dB, 95 % in the interval. Errors
  are of the reported power, which never falls below the noise floor. On the links above the floor
  alone, least squares is better from 20 links on (7.5 against 7.7 dB; 7.2 against 7.6 dB with 50),
  because it is fitted to exactly those links.

Limits: material fits need the geometry and positions to be right first
(`propagon.measurement.calibrate_location`). One path gain per link hardly constrains a
permittivity; the powers of single paths do. Material fits have been checked on simulated scenes and
on one real wall, not on a full measured scene.

## Model hub (`propagon.ai.hub`, v3.0)

`propagon/data/model_cards.json` holds one card per trained model, written by
`tools/build_model_cards.py`, which runs the full evaluation of the models it can evaluate in
minutes (the two generative models, at the carriers left out of their training) and reads the
results the training tools stored for the others (radio map, CSI and receivers, measured on unseen
data when they were trained). A card has the task, inputs and outputs, training data, valid range,
metrics with their reference method, limits, intended uses, the number of weights, file size and
SHA-256.

**Checks.** Each card stores a check: a small evaluation with fixed seeds (one unseen city for the
radio map, 150 unseen users for each compressor, 8 slots for each receiver, 400 users or links for
the generative models). `verify(id)` checks the file hash and reruns the check; the result is
deterministic, so it matches the card exactly on the same NumPy, and the tolerance (0.002 for
rates and SGCS, 0.02 for KS distances, 0.05 dB for the radio map) allows for other BLAS libraries.
All ten checks take about 20 s.

**Files.** `save_model(path, card, payload)` writes `{"format": "propagon-model", "card", "payload"}`,
where the payload is the model's `to_dict()` with a `kind` naming a Propagon class; the card's
SHA-256 is the hash of the payload, so `load_file` refuses a changed file. `register(folder)` adds
such files to the hub. `fetch(id)` reads `/models/index.json` on the website (`index()` writes it),
downloads the file into `~/.cache/propagon/models`, checks its SHA-256 and loads it.

| Model | Task | Headline result on unseen data | Reference |
|---|---|---|---|
| channel-statistics-diffusion | network statistics | median KS 0.040 to the generator; coupling loss 1.2 dB from the 3GPP curves | generator 0.7 dB |
| channel-link-diffusion | link statistics | median KS 0.041 | |
| neural-radio-map | coverage map | LOS RMSE 1.1 dB, NLOS 11.0 dB, 0.06 s | ray tracer 0.6 s |
| csi-compressor-80 / 129 / 234 | CSI feedback | SGCS 0.812 / 0.847 / 0.882 | eType II 0.757 / 0.831 / 0.895 |
| csi-predictor | CSI prediction, 30 km/h | gain +0.170 over the last report | companies +0.172 |
| neural-receiver-qpsk / 16qam / 64qam | PDSCH receiver, 120 km/h, 1 DM-RS | BMD rate 0.897 / 0.831 / 0.764 | LMMSE 0.827 / 0.544 / 0.461 |
