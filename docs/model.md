# Propagon model reference (milestone 1)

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
