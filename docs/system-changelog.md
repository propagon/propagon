# Propagon System changelog

Propagon System has its own version line; it ships inside the `propagon` package
(`propagon.system.__version__`).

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
