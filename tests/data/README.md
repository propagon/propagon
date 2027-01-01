# Test data

- `tr38901_v19_lsp_tables.json`: values extracted from the official 3GPP TR 38.901 V19.5.0 file.
- `west_oakland.osm.bz2`: a small OpenStreetMap extract (West Oakland, CA), as distributed
  with the OSMnx test suite. Map data (c) OpenStreetMap contributors, available under the
  Open Database License (ODbL) 1.0, https://www.openstreetmap.org/copyright.
- `chicago_1130_s_michigan.geojson`: Overture Maps buildings (release 2026-11-18.0) within
  150 m of 1130 S Michigan Ave, Chicago. Buildings (c) OpenStreetMap contributors, Overture
  Maps Foundation, available under the Open Database License (ODbL); includes Microsoft Global
  ML Building Footprints (ODbL) and USGS 3DEP heights.
- `person_exact.npz`: fields behind a person of metal, and fields of small antennas 1 to 2 cm above
  limbs, a chest, a trunk and a person of metal, computed with the method of moments of
  `propagon.fullwave`. `python tools/check_people.py --solve` computes them again.
- `exact_hills.npz`: 16 steep slices of the Moon around Apollo 17, Haworth crater and a ridge near the south pole (height maps of
  NASA and the USGS, public domain), with the exact loss of a wave over them at 200 places each. `python tools/exact_ground.py`
  computes them again.
