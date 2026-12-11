# Changelog

## 0.3.0
- New: segments for long tracks. `Simulation.run` splits tracks longer than 1.5 x
  `segment_length` (default 20 m) into overlapping segments with their own LOS state, LSPs
  and clusters, and cross-fades neighbours with a sin^2/cos^2 power ramp. `Channel.segments`
  lists each segment's range, state, LSPs and crossfade power weight. `segment_length=None` turns it off.
- New: `Simulation.run_multifrequency(tx, rx, frequencies)` gives channels at several
  carriers with shared LOS state, random fields and random draws.
- New: dual mobility. `Transmitter(track=...)` moves the transmitter; rays get a
  first-bounce scatterer at the TX, and the LOS path follows both ends.
- `Simulation.large_scale` accepts a snapshot subset (`idx`).

## 0.2.0
- New: TR 38.901 indoor factory scenarios `InF-SL`, `InF-DL`, `InF-SH`, `InF-DH`, `InF-HH`
  with configurable hall size and clutter (density, size, height).
- Fix: shadow fading is applied as a power gain, matching the sign convention of the 3GPP
  LSP correlation tables.
- Fix: the calibration uses one correlated LSP draw per link for both cell selection and the
  serving link's spreads. InH delay spread now matches the 3GPP average.
- `los_probability` accepts the BS height (needed by InF-SH/DH).

## 0.1.0
- TR 38.901 UMa, UMi, RMa, InH; spatially consistent LSP fields; clusters and rays; antenna
  arrays; drifting channel engine; 38.901 calibration with 3GPP reference data.
