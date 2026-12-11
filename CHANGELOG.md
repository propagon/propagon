# Changelog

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
