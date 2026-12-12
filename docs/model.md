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
COST 2100 visibility regions; its parameters are inputs. The TR 38.901 Release 19 SNS model
will be added together with the Release 19 tables.
