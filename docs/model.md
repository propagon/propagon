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

Specific attenuation follows Recommendation ITU-R P.676-12 Annex 1: the sum of 44 oxygen and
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
campaign. The IRR-glass loss changed from 23 + 0.3 f to 25.4 + 0.11 f dB.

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
| UMa 7 GHz | -122.4 / -122.4 dB | 7.3 / 7.9 dB | 185 / 214 ns | 60.2 / 60.2 deg |
| UMi 7 GHz | -112.6 / -113.3 dB | 7.0 / 6.6 dB | 145 / 181 ns | 55.2 / 57.7 deg |
| SMa 7 GHz, ISD 1299 m | -103.6 / -104.3 dB | 5.9 / 5.9 dB | 48 / 59 ns | 39.1 / 38.3 deg |
| SMa 7 GHz, ISD 1732 m | -108.8 / -111.3 dB | 6.2 / 6.6 dB | 52 / 58 ns | 40.6 / 39.1 deg |

ZSA, ZSD and ASA agree within about 5 %. Delay spreads are 10-20 % low, as in the original
campaign, and UMa ZSD is about 0.6 deg high (a known difference since v0.1).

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
path, PL_g = A_zenith(f) / sin(elevation) (eq. 6.6-8); A_zenith integrates the ITU-R P.676-12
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
