# Changelog

## Unreleased
- New: channel models for whole networks on Mars and the Moon, `"Mars-plains"`, `"Mars-hills"` and `"Moon-pole"`. They work like `"UMa"`, in `Simulation`,
  coverage maps, networks and studies, and `scenarios.worlds.name_for` tells which one fits a place. Until now Propagon computed single links and maps there.
  - Nobody has measured such links yet. The models are statistics of computed ones: waves over hills and echoes along 1,800 lines of 5 km at 225 places of Mars
    with a 1 m map and 1,616 lines at 176 places around the south pole of the Moon, for 0.15 to 5.8 GHz and masts of 2 to 30 m. The share of places that lose
    less than 10 to 50 dB beyond free space is right within 4 points (rms) on Mars and 6 points on the Moon, also at places not used for the formulas.
  - Who stands in a hollow is hidden from several masts at once. `link_budget` draws half of the chance once for all masts of a user of these models
    (`Scenario.site_correlation`, 0 for all others). With three masts on the 1 m maps of Mars this is right within 2 points among hills (up to 120 dB of loss at
    2.4 GHz). On plains the formulas promise 7 to 8 points too much. `Simulation` draws each mast by itself.
  - `Network.hexagonal` puts the users of these models outside. `docs/world-ground.json`, `tools/world_ground/`, example 102.
- New: typical small hills for places on Mars without a fine map, `small_hills.add_small_hills` (`propagon.small_hills`). The global maps show no hills
  narrower than about 1.5 km, and on them a radio seems to reach too far: at 225 places with a 1 m map 54 % of the places along lines of 2 km see a mast
  of 10 m, and the global maps say 77 %. The function adds hills that are drawn by chance, and its result goes as `source` into `planets.fetch_heights`,
  `fetch_profile`, `skyline` and `surface.ground_lines`. With them it is 54 %, and the mean loss below free space is 18.5 dB at 450 MHz and at 2.4 GHz.
  The 1 m maps give 18.3 dB, the global maps alone 13.2 and 8.8 dB.
  - How high the hills are was measured at these places: the waves of each half octave from 2 km down to 22 m, against the larger hills around, which the
    global maps do show. Beyond 30 degrees of latitude they are lower, near the poles less than half as high, because a young mantle with much ice has
    smoothed the ground there. 1,659 other places with a 20 m map, up to 60 degrees north and south, agree. Each drawing differs from the typical ground
    like one of the measured places.
  - It is an estimate. At a single place the mean loss at 2.4 GHz is still off by 11 dB (rms; 15 dB without the hills), and the truth lies in the range of
    twelve drawings at 73 % of the places. Take about twelve drawings: the middle is the estimate, the range its uncertainty.
  - With `source="mars-20m"` the hills come on top of the mean of the 20 m maps. That mean has the full height of hills wider than 500 m, 80 % of it at 300 m
    and 26 % at 100 m, and links on it lose 16.6 dB where the 1 m maps say 18.9 dB (2.4 GHz, 166 places); with the small hills 19.4 dB.
  - One number, which makes all drawn hills 30 % lower than the measured ones, was chosen so that the share in view is right: hills drawn by chance hide more
    than real ones of the same height. The losses above were not used for it. `tools/make_small_hills.py`, `docs/small-hills.json`, example 101.
- New: wrong input gets a clear message in more than 60 functions of `planets`, `deepspace`, `spaceweather`, `laser`, `lunanet`, `surface` and `orbit`. Before,
  many of them gave a wrong number without a word: for a frequency in GHz instead of Hz, a latitude of 120 degrees, a density in kg/m3 instead of g/cm3, a
  distance in m instead of astronomical units, an orbit height in km instead of m, or the height map of the other world. An unknown spacecraft is a
  `ValueError` now, not a `KeyError`. For years outside 1800 to 2050, where the positions of the planets are not good, there is a warning.
- New: a warning where a line or an area goes beyond the mean of the 20 m maps of Mars or a map with drawn hills. The global map goes on there and shows no
  small hills. Before, nothing said so.
- Faster: `surface.ground_lines(source="mars-20m")` makes the mean of the 20 m maps once for all its lines. Before it did so for each line, which took minutes.
- Faster: a map server that stops answering is given up after 20 seconds instead of 60, and asked again.

## 9.4.1 - Deep shadows behind hills, and false hills on Mars
Corrects three errors that 8.0.0 to 9.4.0 have: too little loss deep behind hills, on the Earth as on the Moon and Mars; hills in the global height
map of Mars that do not exist, among others where Spirit, Opportunity and Pathfinder landed; and deep pits where a height map has gaps. Results with
losses of less than 60 dB beyond free space hardly change, except on Mars where the map was wrong. New are finer hills for 21 % of Mars.
- Corrected: the wave over hills (`fullwave.TerrainWave`, `RayTracer(terrain_waves=True)`, `surface.ground_lines`, `surface.echoes`) gave too little
  loss deep behind hills. Where the wave is up to 60 dB weaker than in free space hardly anything changes. Against an exact solution with waves in all
  directions, on 11 steep slices of the Moon at 450 MHz, the error (rms) was 0.2 dB at 40 to 60 dB, 3 dB at 60 to 80 dB and 11 dB at 80 to 93 dB. Now
  it is 0.02, 0.4 and 1 dB. There were three causes: the ground behind the mast was taken as level, what the ground just ahead of a place sends back
  was only counted roughly, and on round worlds the slope of ground far above or below the reference level was slightly wrong (5 km above the level of
  the Moon that alone cost 1 dB at 40 to 60 dB).
  - From either end a link now has the same loss also in deep shadow: over the South Massif of Apollo 17 the two differ by 0.4 dB (rms) at 60 to 80
    dB, before by 7 dB.
  - `detail` is 0.1 by default, not 0.15: a line of 4 km takes 0.2 to 0.4 s and a map of 10,000 places 26 s on 4 cores, before 12 s. `detail=0.2`
    takes 15 s and is good to 60 dB. For losses beyond 80 dB, above 5 GHz beyond 70 dB, use `detail=0.05`. The advice in the notes of 9.4.0 to use
    `detail=0.0375` in deep shadow did not help there, because the error was in the equation.
  - Behind balls of 60 to 500 m radius the error against the exact series, which has nothing in common with the equation of the solver, is 0.1 dB at
    40 to 60 dB, 0.4 dB at 60 to 70 dB and 2 dB at 70 to 80 dB (before 0.4, 2 and 5 dB).
  - What remains: behind smooth, steep hills losses of 80 to 90 dB are uncertain by 5 dB, and with an antenna less than one wavelength above the
    ground those of more than 50 dB.
  - Numbers of earlier notes that change: near the south pole of the Moon the hidden places that lose more than 60 dB lose 108 dB in the middle (2.4
    GHz, 5 m mast), not 83. There the echoes of other slopes are stronger than the wave over the hill at 49 % of the hidden places (46 %), and then by
    39 dB (16). In Gale crater they are at 29 % (24 %), by 19 dB (10). The path model of ITU-R P.2170 is 6 to 7 dB too low at hidden places with an
    rms of 25 dB (4 to 5 dB, 16 dB).
- Corrected: heights of Mars. The global 200 m map (`"mars-200m"`), which joins pictures of ESA's Mars Express with NASA's laser altimeter, shows hills
  that do not exist on 13 % of the planet: hills and holes of 100 m and more in strips, as in Gusev crater, where Spirit landed, and bumps of 20 to 50 m
  on smooth land, as where Pathfinder and Opportunity landed. There `planets.fetch_heights`, `fetch_profile` and `skyline` now read the laser's own 463 m
  map (`"mars-463m"`). Who names the other map for such a place gets a warning. The areas were found by a comparison of both maps all over Mars
  (`tools/make_mars_wrong_areas.py`). 304 finer maps from other pictures confirm them: inside the 200 m map is off by 20 m (rms in areas of 20 km,
  median) and the laser's map by 12 m, outside by 24 and 31 m.
  - What a map means for a radio link was compared at twelve places with that of a 1 m map (`tools/check_mars_maps.py`, `docs/mars-maps.json`): loss of
    links up to 2 km, up to 60 dB below free space, 2.4 GHz. At the three landing places the error (rms) falls from 15, 42 and 26 dB with the 200 m map
    to 8, 17 and 8 dB with the laser's map (Spirit, Pathfinder, Opportunity).
  - The maps of the Moon are better (`tools/check_moon_maps.py`, `docs/moon-maps.json`): near the south pole the error is 4 dB with the 5 m laser map and
    5.5 dB with the global 118 m map, against the 1 m map of Haworth crater, and in the valley of Apollo 17 it is 11 dB with the 59 m map.
- Corrected: gaps in a height map became pits as deep as the lowest ground of the area in `planets.fetch_heights`. This concerns maps of your own
  (`source="map.tif"`) and areas of 12 km and more around Jezero crater, whose 1 m map has a ragged edge. Now the next coarser map goes on there, and in
  a map of your own the ground around a gap is stretched over it, with a warning when more than 1 % of the places have no height.
- New: finer hills for Mars, `source="mars-20m"` in `planets.fetch_heights`, `fetch_profile` and `skyline` (`propagon.picture_maps`). On Mars the height map
  decides how good a radio map is. The U.S. Geological Survey has 126,618 maps with a height every 20 m, made from pairs of pictures, but a single one has a
  noise of 2 to 4 m, which looks like small hills, and lies some 100 m beside its true place. The function finds the maps of a place in about 5 s, those that
  agree best with the laser altimeter first, moves up to eight of them on top of each other, takes the mean and removes the noise on which they do not
  agree. With a single map it estimates the noise from the shortest wavelengths, which hold no hills. On some plains, as where Opportunity landed, these
  maps are bent by 5 to 20 m over some km; where they do not agree on such long waves the laser altimeter decides. The result stays on the disk.
  - At eleven places with a map that has a height every meter, the error of the loss over hills up to 2 km away is 4 dB at 450 MHz and 7 dB at 2.4 GHz
    (rms, the middle of the places), with the global maps 8 and 17 dB (`tools/check_mars_maps.py`, `docs/mars-maps.json`). At 2.4 GHz it is smaller at
    each of the eleven, at 450 MHz at ten. Two or three maps do as well as eight, a single one is 1 to 2 dB worse.
  - These maps cover 21 % of Mars, mostly places that missions have looked at, and nothing beyond 60 degrees of latitude. Elsewhere the function says so.
  - `picture_maps.find_maps` lists the maps of a place, `picture_maps.average_maps` gives the mean with its uncertainty and the maps in it.
    `planets.locate_on_map` finds a place on the mean.
  - The same was tried on the Moon, with the 32 m maps of Japan's Kaguya in the valley of Apollo 17. It brings nothing there: the global 59 m map is
    made from the same pictures.
- New: `planets.locate_on_map` tells where a place lies on a height map that is shifted sideways. Maps made from pictures can lie beside their true
  place: the 1 m map of Pathfinder's landing place by 1.5 km, the 20 m maps of the Context Camera often by 0.1 to 0.6 km. It moves the map over a coarser
  one until the hills fit, and warns where the ground is too flat for that.
- New: `planets.skyline(source=[...])` reads the ground close by from one map and the rest from others: `None` in the list stands for the maps that the
  function chooses by itself, `(map, lat, lon)` for a map on which the place has other coordinates.
- New: height maps in GeoTIFF files that are packed with LZW can be read.
- Corrected: the hills around three landing places of `deepspace.places("mars")`, which came from that map. Around Pathfinder in Ares Vallis they rose
  to 4.9 degrees in the east; now the Twin Peaks of its pictures are the highest, 2.1 degrees in the west-southwest. Around Spirit in Gusev crater a
  false ridge of 2.5 degrees stood in the southwest; now the Columbia Hills are the highest, 1.8 degrees in the east-southeast. Around Opportunity they
  reached 1.1 degrees; now the plain is flat to 0.1 degrees. Elysium, Utopia, Chryse, Phoenix and Malapert also use the finest public map for the ground
  close by; they move by 0.1 to 0.8 degrees (rms) and by 2 degrees at most. Valles Marineris, Olympus Mons and Oxia Planum use the mean of the 20 m maps and
  move by 0.1 to 0.3 degrees (rms).
- New: the exact field over hills for checks of your own (`tools/exact_ground.py`), 16 slices of the Moon solved with it
  (`tests/data/exact_hills.npz`), and `tools/check_planets.py shadows`.

## 9.4.0 - Mars and the Moon, underground, under water, satellites over cities
Radio links to, from and on the Moon and Mars, with the Sun, the ground and the air in them, checked against real missions. Communication under water,
over the sea, in tunnels and through soil and rock. The ray tracer follows trees, several bounces and waves over the roofs, and was compared with
measured cities. Ready-made studies, channel models of your own, error bars, the draft 6G radio study, and faster tracing of whole cities. Several
results of earlier versions change: see the first section.

### Results that change
- Fixed: walls of the generated offices and factory halls (`atlas.office_scene`, `factory_scene`, `indoor_scenario` and the
  catalog's indoor entries) weakened a wave twice, because each was a box of two surfaces and the ray tracer counts the wall's
  whole thickness at every surface. One wall also used up two of the wall crossings that a path may have. At 3.5 GHz a concrete wall
  took 38 dB instead of 19, a glass one 6.3 instead of 3.2. They are single surfaces now. Make such scenarios again.
- Fixed: reflections between two walls were missed when the transmitter is far outside the scene, as a satellite is. The
  tracer sent its rays in all directions, and none met the scene. It now sends them at the scene when the transmitter is more
  than three scene radii away. Channels of the `"satellite"` variant of `atlas.city_scenario` change.
- Fixed: heights from PLATEAU and EUBUCCO could come from a small building inside a large footprint, such as a shed, instead of
  the one that covers most of it.
- Fixed: `from_osm` made several wrong buildings, or none, from an outline that the map cuts into several ways, and left out a
  house whose middle lies in the bounding box of a part of another building.
- Fixed: `from_geojson` left out raised building parts of unknown height; they get the default height, as in `from_osm`.
- Fixed: scenario files forgot that a scene has no ground plane (`scene.ground_plane = False`), and an own terrain material that
  has the name of a built-in one. New tracers on the scene of such a file added reflections off a ground that is not there.
- Fixed: scenario files forgot the radius of the world under a terrain (`Terrain.radius`, `curve`) and that a terrain has no
  triangles, thus new traces of hills on the Moon or over long ways on Earth were made on flat ground. They also forgot the
  settings `terrain_waves`, `volume_rays`, `volume_walks` and `body_rays` of the ray tracer.
- Fixed: `Scenario.retrace` with other settings left the old settings in the scenario, thus a check of the file could fail. It
  also traces receivers in the groups of the file now.
- Fixed: `place_base_stations` could put a roof mast inside a taller building that overlaps the roof.
- Fixed: `SiteModel.from_scene` left out objects that are not boxes, and moved boxes whose position is not their middle.
- Fixed: `RayTracer(scene, terrain_waves=True)` with a satellite low above a hill that still rises at the edge of the height map. The calculation
  stopped at the open end of the hill, and the loss behind it was wrong: up to 30 dB too low in the valley of Apollo 17, and up to 70 dB too high
  behind an even slope. Level ground now follows beyond the edge.
- Fixed: `RayTracer(scene, terrain_waves=True)` stopped with an IndexError when the terrain was added with `mesh=False` and a
  wave went around a corner of a building, as in the example of `propagon.fullwave.landscape`.
- Fixed: the 3D viewer and the scene files left out a terrain that was added with `mesh=False` and showed flat ground. The
  viewer stopped with `max_paths=0`.
- Fixed: `StreetNetwork.to_sumo` did not say that a network with traffic on the left needs netconvert's option `--lefthand`.
- Fixed: `planets.lunar_temperature` stopped after 6 lunar days, and the ground below 10 cm still remembered its start value: away from the equator it
  was too warm, by up to 20 K at 60 degrees of latitude and 32 K at 85 degrees. It now agrees with 700 lunar days in a row within 0.05 K. Closer than
  2 degrees to a pole it takes the yearly motion of the Sun into account.
- Fixed: the noise from the ground of the Moon (`planets.ground_temperature`, `antenna_temperature`) was too high, most of all at low frequencies, which
  come from deep in the ground. Below 1.3 m the ground became warmer by 3 K per metre, down to 60 m. After the boreholes of Apollo 15 and 17 it is
  1.6 K per metre down to 10 m, and the rock below leads heat much better. With the point above the ground at 450 MHz is now 31 K colder at the equator,
  48 K at 60 degrees of latitude and 60 K at 85 degrees, and at 2.4 GHz 6, 23 and 34 K. An antenna that hears ground and sky alike gets 137 K and not
  152 K at 450 MHz.
- Fixed: `planets.skyline` left out all ground beyond the map of the polar region (87 degrees south). From a ridge near the south pole of the Moon the
  Earth is in view for 51 % of the year and not 59 % (10 m mast).
- Fixed: height maps that end at 180 degrees or at a pole gave holes in skylines and terrain near there. The hills around Von Karman crater
  (`deepspace.places("moon")["change4"]`) now come from as far as those of the other places, up to 2 degrees higher in the east.
- Fixed: the two large height maps of the Moon (`"moon-118m"`, `"moon-59m"`) hold single wrong points, up to 8 km off near the south pole and up to
  950 m at low latitudes, and near the poles also stripes between the tracks of the laser. `planets.fetch_heights`, `fetch_profile` and `skyline` took
  them as they are. Now they leave out points that stand out by more than the distance between two points, and average the stripes
  (`terrain.sample_map(spikes=)`). Against the 5 m map of the south pole nine of ten points are then within 2.3 m and not 4.5, and the largest error is
  52 m. At 3 of 10 random places between 80 and 87 degrees south the hills in some directions move by more than 1 degree, up to 2.8; below 60 degrees
  by 0.1 at most (15 places). The hills around Malapert massif (`deepspace.places("moon")["malapert"]`) move by 0.2 degrees on average and 0.7 at most.
  Places south of 87 degrees use the 5 m map and hardly change. Patches of up to 2 km that are 150 m off remain in the 59 m map, on 0.01 % of the ground.
- Corrected: the notes of 8.0.0 say that the formula of ITU-R P.526 gives 10 dB less loss than the wave at hidden places of the lunar south pole. That
  came from a single mast. Around nine masts at each place it gives 5 dB less there, 4 dB less in the Apollo 17 valley and 1 dB less in Gale crater
  (medians at 2.4 GHz, places that lose less than 60 dB beyond free space); single masts lie between 10 dB less and 3 dB more (`tools/check_planets.py
  sites`).
- Corrected: the Zenodo page of the city library (10.5281/zenodo.25701175) named Propagon 2.18.0 as the version that made it. It was
  9.3.0. The page also says now where building heights come from, and that the files of 508 of the 608 places record the
  population. The files are the same. `tools/zenodo_library.py correct` changes the text of a published record like this.
- Corrected: the wave over hills (`RayTracer(terrain_waves=True)`, `fullwave.TerrainWave`) is less exact in deep shadow on real ground than its
  description said. With the usual steps the loss is right to about 1 dB where the wave is up to 45 dB weaker than in free space. Deeper in the shadow
  most places are still right, but single ones lose up to 48 dB more than computed. `detail=0.0375` is right to about 1 dB at most places down to 80 dB
  and takes 4 to 6 times as long. Losses beyond about 65 dB are lower limits, whatever the steps are.

### The Moon, Mars and the planets
- New: links from Mars and the Moon to the Earth (`propagon.deepspace`). Where the planets and the Moon stand, light time, Doppler,
  solar conjunctions, the Earth and the Sun in the sky of a place behind its hills, link budgets to the large ground stations,
  relays around Mars and on the orbit of the Earth, what helps on a bad day (`remedies`), and 24 places with their skylines.
  `mars_orbiters()` gives the two relays at work at the end of 2026; Mars Odyssey, whose mission ended in December, is there by name.
- New: what the Sun does to a link (`propagon.spaceweather`). Noise of the quiet Sun and of bursts, scintillation and fading near the Sun, and the
  ionosphere of Mars by day, at night and in a storm of energetic particles: delay, absorption, short waves that hop over the horizon. The storm of
  September 2017 takes 9.5 dB from a wave of 20 MHz straight up, the least that the radar SHARAD lost when its echo vanished, and 0.3 dB at 400 MHz
  (1.5 dB at 10 degrees); how deep its particles reach is not known, and with it the loss at 400 MHz lies between 0.03 and 1.6 dB.
- Near the Sun `deepspace.Link` keeps a reserve for the fades: what the turbo code of Mars orbiters needs to lose no more than 1 % of its blocks
  (`spaceweather.fade_margin(span=)`). It was computed with a decoder for that code (`tools/ccsds_turbo.py`). In the channel and with the receiver of
  JPL's own simulation it loses the same share of blocks within 2 percentage points on average and 6 at most. One deep fade is enough to lose a block:
  on 9 January 2026 the 34 m station gets 14 kbit/s at 8.4 GHz, and 15 with an ideal receiver that follows the strength inside a block
  (`ideal_receiver`). Bits mixed within each block, as the standard offers since April 2026 (CCSDS 131.0-B-6, `interleaver="block"`), bring 49 kbit/s,
  and a higher rate at which lost blocks are sent again 265 (`remedies`). These are upper limits for receivers that never lose the phase. Real ones
  lost it closer than about 2.3 degrees: in five conjunctions of NEAR, Cassini and Dawn mostly half of the frames or more within 1.35 degrees, 0 to 24
  % at 2.3 to 2.5 degrees, and never more than 7 % beyond 2.6. `proven` in the result tells on which days experience supports the rate. No link passes
  through the Sun itself (November 2038).
- New: links to the Earth follow the station. `deepspace.Link(site="goldstone")` (eleven stations, or `"any"` of NASA's three) turns with the Earth,
  `weather=0.9` takes the clouds and rain that hold for that share of the time, and `place` says where on the Moon the far end stands. The weather at
  NASA's stations was measured there (DSN handbook, module 105 rev. E, with values of their own at 26 GHz); at the seven stations of other agencies it
  is computed from the ITU's world maps of vapour, clouds and rain (`tools/make_station_weather.py`). With a named code the rate stays below what
  NASA's decoders take: 1 Mbit/s at the code rate 1/6, 1.6 Mbit/s with the other turbo codes. `deepspace.Uplink` is the way from the Earth. Gain,
  noise and power of NASA's 34 m stations follow its newest handbook (module 104 rev. Q). Signals above -85 dBm, as from near the Moon, need a
  receiver mode with more noise, which is counted. `deepspace.BANDS` and `allowed` list the bands for Mars and for the Moon, whose links use 8.475 and
  26.25 GHz. The received levels of three missions agree within 0.3 dB with JPL's own link tables (`tools/check_missions.py`,
  `docs/mars-moon-missions.json`).
- New: the rate of a strong link fits into its band (`bandwidth` of `deepspace.Link` and `Uplink`, by default the whole band). One mission near the Moon
  gets 10 MHz at 8.5 GHz (Recommendation SFCG 5-1R7). A lander with 5 W and a dish of 0.5 m reaches about 40 Mbit/s there, and about 800 at 26 GHz, where
  the band is 1.5 GHz wide.
- New: relays and masts on other worlds. `deepspace.contact` gives the minutes per day and the longest gap of relay satellites
  behind real hills, `stationary_view` the satellites that stand still over Mars, `RelayLink` the data rate between ground and orbit.
  `orbit.Constellation(frozen=True)` holds the lowest point of an orbit in its place, as that of Mars Reconnaissance Orbiter over the south pole.
  `propagon.surface` solves many lines of real terrain and gives the path loss exponent, the spread and the share of places
  that a radio reaches. `planets.dust_cloud` and `mars_zenith_loss_db` compare dust margins and the whole air of Mars.
- New: `RelayLink(radio=deepspace.ELECTRA)` runs at the rates and levels of the relay radio in orbit around Mars, and `per_day` counts the
  data that a place gets through passing satellites, behind its hills. For the lander Phoenix it gives 59 Mbit per pass, as many as were sent.
- New: echoes of the hills (`surface.echoes`). Every piece of ground in sight of both antennas throws a little back. In view of a mast this hardly
  counts. Behind a hill at the south pole of the Moon the echoes are stronger than the wave over the hill at 46 % of the places (2.4 GHz, 10 m mast),
  and arrive over 9 microseconds, longer than the guard interval of 4G. Level, delay spread and a tapped delay line for link simulations. The strength
  of rough ground, from radar and laser echoes of the Moon, is known within about 6 dB.
- New: links on the ground of the Moon after Recommendation ITU-R P.2170-0 of September 2025 (`itu.p2170`, `itu.p2170_area`). One constant of the
  printed text does not fit its own formulas, probably because the radius of the Moon was put in place of a fixed reference radius, and one sign makes
  hills lower the horizon. The defaults are the values that fit (our reading, not confirmed by the ITU); the printed ones can be chosen.
- New: laser links from Mars, the Moon and spacecraft (`propagon.laser`). `LaserLink` counts the photons of the beam, of the sky by day and night, of
  Mars or the Moon behind the sender and of the detector itself, and picks the fastest mode of pulse position modulation that still works. Dust over a
  sender on Mars, clouds over the telescope, the least angle to the Sun and the bits of a whole day are in it. `ppm_capacity` is the exact limit of
  such a code. At the rates that NASA reached with Psyche and the Hale telescope from 0.37 to 2.68 times the distance between the Earth and the Sun
  the link comes out 1.4 to 2.1 dB too weak, and 2.3 dB too strong with a 1 m telescope. By day a design study of JPL for Mars is met within a factor
  of 2.2 up to 2.5 times that distance; beyond it we get 3.6 Mbit/s where the study has 0.95.
- New: the Moon's own satellite navigation (`propagon.lunanet`), with the signal on which NASA, ESA and JAXA agreed (LunaNet, 2492 MHz).
  `satellites()` holds NASA's five planned satellites and, with places of our own on one published orbit each, those of ESA and JAXA. `frozen_orbits`
  builds a system of your own on orbits that keep their shape. `position` gives the satellites in view and the error of place and time, alone, with a
  station nearby, with a height from a map or with transmitters on the ground. Compared with three studies by others: four satellites in view for a
  share of the time that differs by 0.3 points (median of 1,439 cases). No receiver on the Moon has used this signal yet.
- New: `Constellation.dilution`, how well a receiver finds its place from the satellites in view (HDOP, VDOP, PDOP, TDOP, GDOP), on any world, with a
  skyline, ground transmitters or a known height.
- The band of the satellite navigation of the Moon, 2483.5 to 2500 MHz, is in `deepspace.BANDS`.
- New: GPS and Galileo on the Moon. `deepspace.navigation` tells which satellites a receiver there hears past the edge of the Earth, how strong, and how
  badly they fix the distance. The beams follow what NASA's receiver LuGRE measured on the Moon in March 2025. On its last three days, which had
  no part in the fit, it followed 1.7 satellites on average and the function expects 1.8; four or more at a time in 4 % of the time, as expected.
- New: the quiet far side of the Moon. `planets.shielding_db` gives how many dB the Moon takes from the radio noise of the Earth, on the ground and in
  orbit, and `planets.quiet_from` from which angle behind the edge on: at 30 MHz 80 dB are reached after 2 degrees, or 65 km. The zone agrees with
  published simulations within 2 degrees of its width from 100 kHz on, and with the exact solution for a ball. `planets.beyond_edge` and
  `deepspace.allowed(shielded=True)` follow Recommendation ITU-R RA.479-5, which keeps the zone from 23.2 degrees behind the edge free for radio
  astronomy.
- New: the way down to Mars (`deepspace.landing`). The hot gas around a spacecraft that enters the air at 5 to 7 km/s stops the relay radio for about
  a minute. `landing("Perseverance").silence(401.6e6)` gives the seconds after the entry for a receiver behind the spacecraft and to its side, for
  seven real landers or your own numbers. Compared with JPL's measurements, the times at which the signals of Pathfinder, Phoenix, Curiosity and
  Perseverance went and came back are met within 7 seconds, and how long Schiaparelli and InSight were silent within 6 seconds. The formula for the
  electrons is JPL's, good to a factor of ten; nothing was fitted. It does not tell how deep a signal falls.
- New: the Moon and the planets as radio sources. `planets.moon_brightness` follows latitude and time of day, `spaceweather.moon_noise` gives the
  noise in a dish: for a 34 m antenna 188 K at 8.4 GHz when it looks at the middle of the Moon and about 57 K at the pole. JPL measured 189 K; the
  side lobes of the dish were set with the same measurements. `planets.disc_temperature` knows Mars, Venus, Jupiter, Saturn and the Earth. Between 1
  and 100 GHz the Moon is within 3 % of eight measurements and 6 % of a ninth.
- New: rock of the Moon and Mars (`planets.rock`), soil after Part C of Recommendation ITU-R P.2170-0 (`lunar_soil(model="itu")`,
  `itu.p2170.regolith_permittivity`), and soil with the loss that the radiometer of Chang'E-2 found from 3 to 37 GHz (`model="radiometer"`), 2 to 3 times
  that of the Apollo samples. Temperatures of the lunar ground use it above 2 GHz. `planets.rock_roughness` turns the share of ground covered by
  rocks into a roughness.
- New: air of Mars with carbon monoxide (lines at 115, 231 and 346 GHz) and `planets.mars_pressure` by height and season. In `planets.mars_air` the lines of
  water are now 1.6 times wider, as in carbon dioxide.
- New: `planets.mars_clouds`, the loss in clouds of water ice, falling dry ice and dry ice that lies on an antenna. Clouds and snow take less than a
  thousandth of a dB below 40 GHz.
- New: the magnetic rock of Mars. `planets.mars_field` is the published map of Langlais et al. (2019), and `spaceweather.mars_rotation` the turn of a linear
  wave under it: below 0.25 degrees at 400 MHz, up to 48 degrees at 20 MHz (straight up).
- New: `Ionosphere.flicker`, the scintillation of a satellite link in the ionosphere of Mars, from the clouds of electrons that MAVEN found. In a strong
  case an index of 0.07 at 400 MHz straight up and 0.23 at 10 degrees, or 0.09 and 0.30 with many sunspots. Nobody has measured it there yet.
- New: clocks on the Moon and Mars. `deepspace.clock_rate` and `clock_gain` give how much a clock there, or in orbit, gains on one on the Earth: 56 and
  on average 488 microseconds a day. They agree with the clocks of GPS and with JPL's ephemeris DE440.
- New: `activity` (F10.7) of the Sun in `solar_flux`, `mars_ionosphere` and the links. Scintillation below 8.4 GHz follows observations at 327 MHz.

### Under water and at sea
- New: communication under water (`propagon.ocean`) for submarines, ships, underwater vehicles, divers and sensors.
  - Sound: every path between two places over a real seabed (`Sea.paths`), maps of the loss, a wave solver for low frequencies
    (`LowFrequency`), waves that move, ships that move, noise, data rate (`SoundLink`), and a modem that sends text (`HoppingModem`).
    `paths.play` sends your own signal through the moving sea.
  - Light: beams through clear, coastal and harbour water, photon by photon (`LightLink`), and up through the waves into the air.
  - Radio: coils and electrodes in sea, seabed and air (`RadioSea`), very low frequencies from land (`long_wave`), 40 to 300 Hz for
    submarines deeper than 100 m (`deep_wave`), and how deep they are heard against the noise of thunderstorms (`listen_below`).
- New: radio over the sea (`ocean.SeaRadio`): round Earth, rough water, the damp air that carries signals past the horizon, and
  antennas on a rolling ship.
- New: 28 places at sea (`ocean.places`), from the Mariana Trench to the port of Rotterdam, with depths of GEBCO and water of the
  World Ocean Database. `place.ways` compares sound, light, coils and radio at each.
- Not modelled at sea: ice, sound that bends sideways, turbulence in light, ships and cranes in the way. `tools/check_ocean.py` repeats
  the checks against theory, other programs and published measurements, and `tools/release_checks.py` runs it before every release.

### Under the ground
- New: tunnels, mines and lava tubes of any shape (`propagon.underground`). Round, arched and rectangular cross-sections, bends,
  side streets, trains that stand in the tunnel, and uneven walls. The loss has an absolute level at every point, with the delay
  spread and the response of a wideband signal. 2.5 km of a road tunnel in France at 900 MHz: the loss per kilometre is 9.4 dB
  computed and 9.5 dB measured, and the four deepest fades are 1 to 12 m from the measured ones. In curves waves and rays agree
  within 0.8 dB; one that needs more waves than `Line(modes=...)` allows gives a warning. Not covered: waves that come back from
  bends and trains.
- New: what uneven walls of a tunnel scatter (`propagon.underground.scatter`), followed as rays with a power. It lights up side
  tunnels and arrives late: `Field.scattered`, and part of `mean_loss`, `delay_spread` and `reach` for walls whose `Rough` has a
  `length`. The bumps now have an exponential correlation, as in a scanned mine. As much goes from one direction to another as
  back, and between two uneven plates the power agrees with exact solutions within 1.5 dB (rms). Every computer gets the same
  result. Loss around corners in a dam and a coal mine: 5 to 9 dB (rms) from the measured one, with nothing fitted to it; 15 dB in
  a small mine full of cables and rails.
- New: radio through soil and rock (`underground.Earth`): buried sensors, layers, coils and wires at any depth, from audio to
  microwave frequencies, exact for flat layers. Soil after Mironov et al. (2009), checked against 759 laboratory values from 0.3 to
  19 GHz, or after Recommendation ITU-R P.527-6, whose formula fails for sand, loose soil and dry clay below about 1 GHz. Natural
  noise after P.372-15, calls through hundreds of metres of rock (`underground.call`), and cables that leak along a tunnel
  (`underground.Cable`). Radios in four fields in Tasmania: the fall with distance fits within 2 dB; 15 cm more soil cost 12 to
  18 dB, computed 2 to 8. Calls through rock are not compared with measurements yet.
- New: 19 ready-made places under the ground (`underground.places`): metro, rail, road and accelerator tunnels, mines, caves, a
  field, a street, a glacier, three rescue calls, and lava tubes and settlements on the Moon and Mars. Each one says which
  of its sizes are published and which are assumed.

### Cities
- New: the ray tracer against a measured city (`docs/city-measurements.json`, `tools/check_city.py`). In central London, at six frequencies from
  449 MHz to 5.85 GHz and with nothing in the ray tracer adjusted, the error is 15.4 dB (rms) with the city library and the transmitter as
  published. It is 10.2 dB with the town as it stood and the transmitter where `tools/find_city_transmitter.py` finds it without
  tracing rays. The 3GPP urban macro formula gets 11.9 and 10.5 dB. The README says where the errors come from.
- New: links behind many buildings, in three options that are off by default.
  - `RayTracer(scattering_depth=3)`: scattered paths with two and three contacts, reflections and scatterings in any order. They
    are drawn at random, each with the weight that keeps the expected power (`scattering_rays`, `scattering_paths`).
  - `RayTracer(roof_waves=True)`: the wave that bends over two or more roofs. Its strength is the field behind a row of edges (Vogler 1982).
  - `Scene.fetch_tree_map()`: the trees of a town from an open map of their heights, or `Scene.set_tree_map(heights, x, y)` from
    your own. Each path loses power in the leaves that it crosses. `atlas.city_scene(..., trees=True)` adds them to a city.
  - `atlas.TOWN_TRACER` has the settings for a town. At the places in central London that had no part in the choice of these methods the
    error falls from 10.4 to 8.5 dB (3GPP formula: 10.5), and in a drive test of Vienna from 11.1 to 9.8 dB (10.5). The README says what is
    still wrong, and `docs/model.md` how it works.
  - Example: `examples/99_whole_town.py`. Checks: `tools/check_city.py --town`, `tools/check_vienna.py` and `tools/check_roofs.py`.
- New: satellites over real cities (`propagon.atlas.sky`). `atlas.city_sky` traces a place once from directions all over the
  sky, and `atlas.Sky.fly` flies any satellite, constellation or high-altitude platform through it without tracing again: gain,
  line of sight, delay, Doppler shift, delay spread and the full paths of every user over time. Line of sight is exact for
  every direction, from the skyline stored for each user. `tools/build_sky.py` builds a library of such places
  (`atlas.search(satellite=True)`, `propagon atlas search --satellite`). Clear sky, outdoors, without trees and vehicles.
- New: satellite library `sat-1`: 101 places in 53 countries and territories at 2, 20 and 30 GHz, 120 street users each, 42
  million paths, 2.3 GB, DOI 10.5281/zenodo.25839807. Against new traces of satellites in random directions, line of sight differs
  in at most 0.4 % of links. The gain differs by 0.3 to 0.4 dB (median) for users who see the satellite and by about 2 dB for
  blocked ones, but by 3.5 dB between the towers of the Chicago Loop, where one link in ten is off by more than 17 dB. Not
  compared with satellite measurements.
- New: `RayTracer(scattering_box=(x0, y0, x1, y1))` lets only surfaces inside a box scatter, which saves time in scenes that reach
  far beyond their receivers. With `tiles_per_user`, the test for surfaces that lie on another one runs once per scene.

### Studies, channel models of your own, and error bars
- New: ready-made studies (`propagon.studies`, command `propagon study`). A study answers one common question with a
  complete simulation, from a setup file in which every setting is explained to a report with the answer, the charts, what
  it assumes and what it does not tell you. There are eight: where to put base stations (`sites`), which band to use
  (`band`), how far apart base stations can be (`spacing`), how many users a cell can serve (`users`), how many antennas
  are worth it (`antennas`), whether a network outside is enough indoors (`indoor`), how much energy can be saved
  (`night`), and whether a satellite reaches an ordinary phone (`satellite`). `@study` adds one of your own. See
  `docs/studies.md`.
- New: channel models of your own without changing Propagon (`propagon.models`). `@channel_model` turns formulas or measured
  statistics into a scenario with a name: one method is enough, and a standard model fills in the rest. `@path_model` puts
  your own program in the place of the ray tracer. Both work in links, networks, coverage maps, setup files and studies
  (setting `channel_model`). `propagon model new` writes a model to start from, and `propagon model check` finds mistakes
  such as wrong units. See `docs/own-models.md`.
- New: error bars. `propagon.uncertainty` keeps two things apart: the spread between random runs, which more runs reduce, and
  the error of a model against the real world, which they do not. `mean_interval`, `paired_difference`,
  `proportion_interval`, `pooled_interval` and `rare_rate_interval` are for the first, `ModelError` for the second.
- New: `CoverageMap.error_bars` and `RadioMap.error_bars` give a band for the level and the SINR at every point, the
  probability of coverage, and the covered share with its interval. Maps of a 3GPP path loss take the shadow fading of their
  scenario, and draw a random line of sight again. For ray-traced maps, and for links with `Paths.gain_interval`, the error has
  to be given, for example from a comparison with measurements (`ModelError.from_comparison`): the ray tracer claims no
  accuracy of its own. `uncertainty.measured_errors()` lists what was measured so far: two drives over farm land, and one
  transmitter in central London.
- New: `bler_interval`, `throughput_interval` and `ber_interval` of link results. No error in 100 blocks is a rate of 0 to
  3.7 %. `CodedLinkResult.as_dict()` also has `bler_low` and `bler_high`.
- New: `KPIReport.intervals()` gives every network KPI with its interval over the user drops, and `table()` prints the main ones
  when there are two drops or more. The KPIs themselves are the same as before.
- New: `error_bars`, `error_sd_db`, `error_mean_db` and `error_corr_distance_m` in the `[coverage]` section of a setup file.
- `tools/check_error_bars.py` counts how often the 95 % intervals hold the truth: in 92 to 99 % of the cases
  (`docs/error-bars.json`). Its part for maps runs before every release.

### 6G and the documents of the ITU
- New: parts of the first full draft of 3GPP's 6G radio study, TR 38.760-1 V1.0.0 (December 2026). The draft may still
  change, and there is no 6G radio specification yet.
  - The channel between a mast and a drone over a suburb (`scenarios.tr36777.SMaAV`), and drone detection there:
    `ISACSimulation("SMa")`, `SensingConfig(scenario="SMa")`.
  - `system.bs_array_38760`: the base station antennas from 700 MHz to 30 GHz (arrays of one panel).
  - `PowerModel(ref_set=4)` and `category=2.1`: the power of a base station around 7 GHz, and `partial_sleep` for one
    whose transceivers sleep in part.
  - `XRTraffic("gaming")` and `XRTraffic("UL-video")`: immersive games and video sent by the users.
  - Example `examples/94_sixg_study.py`.
- New: phones can sense drones. `ISACSimulation` has the links between a UE on the ground and a UAV of TR 38.901 Clause 7.9;
  they raised `NotImplementedError` before.
- New: `ISACSimulation(background_drop="height")`, the rule of TR 38.901 V19.6.0 for the steep rays of the background. The
  default stays the older rule, and earlier results stay the same.
- New: loss over short links from the newest ITU recommendations. `itu.p1238` (P.1238-13) covers offices, corridors,
  factories and conference rooms from 0.3 to 300 GHz, with `itu.p1238_floor_loss` for the floors in between. `itu.p1411`
  (P.1411-13) covers links up to about 1 km in a town. More functions are for known places: along a street, round a corner, over
  the roofs, and between two devices near the ground or among houses. Example: `examples/95_short_links.py`.
- Checked against the newest documents, with no change to the results: TR 38.901 V19.6.0 (same tables), Recommendations
  ITU-R P.676-13 and P.835-7, and the tables Propagon uses from TS 38.211, 38.212 and 38.214 V20.0.0.

### Faster
- Faster: ray tracing of whole cities, with the same paths: bit for bit in the parts of six library cities compared. With numba
  (`pip install "propagon[fast]"`) on 4 CPU cores, tracing and saving the file, six carriers and all users: Havana 31 s before
  and 9 s now, the City of London 116 s and 21 s, Goulburn 111 s and 45 s. In 1.7 km of dense blocks (4,592 buildings, 2,000
  users, one transmitter) 53 s and 6 s. Drawing the scattering tiles, finding the edges and faces that reach a receiver
  and testing points on faces with many triangles are compiled. The points of reflections and edges are worked out once
  for all carriers of a file, and what depends on the transmitter alone once for all users. No GPU was used or timed.
- Faster: scattering in large scenes. The ray tracer finds surfaces that lie on top of each other from pairs of coplanar
  faces, instead of comparing every tile with every face. In 1.2 km of Vienna with terrain (74,000 triangles, 1.8 million
  tiles) this step takes about 6 seconds for the first transmitter instead of about 5 minutes. The results are the same.
  It works through the tiles in parts, so a 2.2 km piece of London (5.7 million tiles) fits in the memory of a normal computer.
- Faster: with PyTorch on the CPU in double precision, the compiled ray queries are used when numba is installed. The rays
  went through PyTorch before, which took several times longer. Without numba, rays now go through the CPU in smaller groups,
  about 1.4 times faster.
- Faster: `Scenario.save` compresses the arrays on several cores, 1.6 to 1.8 times faster on 4. The arrays in the file are the same.
- Faster: `propagon.system.SystemSimulation` takes about half the time with large antenna panels. It finds the strongest
  direction of a channel without forming a large matrix product, and uses the faster of the two ways to compute the channel
  of a slot. In four networks from 700 MHz to 28 GHz the delivered bits are the same.

### Tools
- `tools/zenodo_library.py new-record` makes the draft of a new Zenodo record from a file of fields (`tools/zenodo/sat-1.json` for the
  satellite library), and `pack --doi` writes the DOI of the draft into the packed index.
- `tools/retrace_library.py` says at the start when numba is missing.
- New: every release comes as a Docker image as well (`ghcr.io/propagon/propagon`), for Intel, AMD and ARM machines.

## 9.3.1 - One city library of all 608 places, and live twin traffic on the streets
City library 3 holds the 608 places of libraries 1 and 2, made again with 9.3.0: building heights from open data
where there are any, and the corrections of 8.0.0 and 9.1.0. A bare name now opens its files, and the earlier
files stay where they were. In the live twin, vehicles keep to the streets and people to the pavements.
- Fixed: vehicles of the live twin drove through buildings. The practice network knew no streets, the twin moved a vehicle
  straight on between two tracks, and the page drew it ahead of its tracks and too large. Practice vehicles now drive on the
  streets of the site with the traffic model of `propagon.multimodal`, and keep a metre away from every wall where the street
  is wide enough. The twin stops a vehicle in front of a wall when its next track is late. The page draws vehicles on the way
  they have really taken, two to three seconds late. In 40 minutes of traffic in a piece of Chicago, no vehicle touched a
  building.
- Fixed: the people of the practice network walked on the road, and vehicles drove through them. They now walk on the
  pavements and over open ground, and cross a street only at its junctions, on the crosswalks. Vehicles and people wait for
  each other there. On that piece of Chicago, 18 % of the phones' reports came from the road before. Now nobody is on it
  beside a crosswalk, and on eleven maps no vehicle touched anybody. The page draws the crosswalks, and shows people and
  vehicles at the same moment.
- Fixed: when a computer could not work out the live twin as fast as asked for, such as 5 × in a browser, everybody on the
  page stood still for seconds and then jumped ahead. The twin now goes on in small pieces, as fast as the computer can. The
  page moves everybody evenly at that speed and shows it.
- Faster: a step of the live twin with the practice network takes 40 % less time, because both traced the same paths.
  `LiveTracer.ask` takes them from the other tracer.
- Fixed: the pedestrians of `multimodal.simulate_traffic` were touched by vehicles that cut a corner where streets do not
  meet at right angles. Buses and trucks now leave the corners to people, and other vehicles wait. Recordings with
  pedestrians on such streets come out differently for the same seed.
- Fixed: a vehicle that came around the block to a junction it had just passed could wait there for ever.
- Fixed: the live twin stopped with an `IndexError` when a vehicle left a small map, of up to about 60 buildings (since 8.0.0).
- New: a site can hold streets (`site.add("street", ...)`), and maps from OpenStreetMap bring theirs. For other maps,
  `multimodal.find_streets` looks for streets between the buildings.
- New: `multimodal.Traffic` runs the traffic step by step. With `scene=`, vehicles stay clear of the buildings, as people did
  before, and `signals=False` leaves out the signals. `StreetNetwork.kerbs` and `.crosswalks` give the lines to draw, and
  `.clip(..., junctions=True)` cuts out a part of a network without changing the shape of its junctions.
- Fixed: a long truck between two close junctions waited there for ever and blocked the street.
- Fixed: `StreetNetwork.clip` kept streets outside the box that run exactly parallel to one of its sides.
- New: city library 3 (`atlas-3`), all 608 places of libraries 1 and 2 made again with 9.3.0 as one library: 74.5 GB,
  1,280 million paths, DOI 10.5281/zenodo.25701175. The corners of 8.0.0 and the scattering of 9.1.0 are corrected in
  it, and building heights come from open data where there are any: 15 % of the 150,497 buildings keep an assumed
  10 m, against 86 % before. `atlas.load(name)` opens its files.
- A newer city library takes the place of an older one that holds a place of the same name: `atlas.load(name)`,
  `atlas.search()` and `propagon atlas download` take the newest. The earlier files stay where they were:
  `atlas.load("atlas-2/havana")`, `atlas.search(library="atlas-2")` (every place of that library),
  `atlas.download(name, library="atlas-1")` and `propagon atlas download NAME --library atlas-1`.
  `library_index()["by_library"]` keeps each library whole. A newer library's files go in a folder of their own in
  the cache, as they keep the names of the earlier ones.
- `tools/zenodo_library.py` puts a city library on Zenodo: `join` makes one library index of the indexes that
  `tools/retrace_library.py` writes, with the credits of the height data sets the places use; `pack` makes zips of
  up to 2.5 GB per continent; `new-version` makes the next version of a record and sets its fields; `upload`
  sends the zips several at a time and resumes, and `status` compares the draft with the folder. Nothing is
  published: that stays a click on Zenodo.
- `tools/remake_summary.py` sums up a library remake from its output folders: size and paths before and after,
  where the building heights come from, the places that keep guessed heights, and where the users without any
  path changed most.
- Fixed: `propagon atlas check` and the check of community uploads could call a right file wrong (since 9.1.0). A
  file is traced in groups of 500 receivers, and a wall that reflects towards one receiver of a group is also tried
  together with the ground for the others. The check traced the picked receivers alone and missed such paths: in
  Recife, one of 50 links of the remade library came out 3.3 dB weaker than the file. The check now traces each
  receiver with the walls of its group, and files say how many receivers were traced together
  (`meta["rx_chunk"]`). It also checks files of every version since 9.3.0, whose ray tracer gives the same paths.
  The ray tracer itself still tries a wall with the ground only for the walls that reflect towards a receiver of
  the same call, so a receiver traced alone can miss such a path that it would get in a group. In groups of 500,
  1,800 links of three places of library 3, traced again with every wall, gave the same paths.

## 9.3.0 - Real building heights, and the tools to make the city libraries again
Buildings that the map gives no height get one from open data, and the ray tracer draws the scattering tiles for each
receiver instead of keeping the 400 strongest of a transmitter. `atlas.remake_scenario` and
`tools/retrace_library.py --remake` make a stored library place again with both. The two city libraries made this way
come in a release of their own.

- New: heights from open data for the buildings that the map gives none.
  `atlas.heights.fill_heights` tries EUBUCCO v0.1 (Europe), PLATEAU (Japan) and Google Open Buildings 2.5D Temporal,
  2023 layer (Africa, South and South-East Asia, Latin America), then the median of the place's known heights; what is
  left keeps 10 m as `"assumed"`. Each building's `height_source` names the data set (`"eubucco-0.1"`,
  `"plateau-2023"`, `"open-buildings-2023"`, `"place-median"`), and `atlas.heights.DATASETS` gives its kind, licence
  and attribution line. `city_scene` and `city_scenario` take `heights=atlas.heights.LIBRARY_HEIGHTS`;
  `atlas.heights.mark_assumed` finds the guessed heights in files made before they were recorded. The GeoTIFF
  reader reads one band of a tiled file that stores its bands one after another (`read_window(..., band=)`).
  `Scene.set_building_heights` changes heights with the walls and roofs that the ray tracer sees (setting
  `Building.height` alone leaves them as they were).
- New: `atlas.remake_scenario` makes a stored library place again: heights from open data for the buildings that the
  map gave none, materials and base stations placed again on the new roofs, every link traced with the library setting
  of this version; footprints, terrain, user grid and carriers stay, and `meta["remade"]` records what changed.
  `tools/retrace_library.py --remake` does it for a whole library, side by side and resuming, with a report per place
  (height sources, users in view and without any path, before and after).
- New extra: `pip install "propagon[cities]"` installs pyarrow and shapely, which reading Overture Maps and filling
  heights need.
- Downloads of map, height and terrain data try again after a dropped connection or a server error (three more
  times, after 1, 2 and 4 s). A data set file whose index could not be read is tried again the next time, instead
  of being left out for good.
- Base stations go on roofs of the same height in the order of the map, so every computer places them alike: before,
  which of several equal roofs got a mast could differ from one processor to another.
- New ray tracer setting: `RayTracer(tiles_per_user=400)` draws 400 scattering tiles at random
  for each receiver among all the tiles the transmitter lights, weighted so that the expected scattered power is that
  of every lit tile. With today's 400 tiles per transmitter, 39 to 90 % of the links out of sight in nine published
  places are more than 1 dB off; with 400 tiles per receiver, 1 to 39 %. A link gets the same tiles at every carrier
  and in every run. `atlas.LIBRARY_TRACER` uses it, and `prune_paths(..., keep_scattered_power=True)` scales the kept
  drawn paths so that pruning to 32 paths keeps their power (recorded in the file's `pruning`).
- `trace_scenario` and `Scenario.retrace` (now also with a list of carriers) trace each base station and group of
  users at all carriers in turn and keep the answers of the geometry queries between them: the same paths, 3 to 5
  times faster at the six library carriers. Visibility tests run in pieces of 40,000 segments.

Known limits, not corrected in this release:
- The published city libraries (atlas-1 and atlas-2) are still those made before: the versions made again come in a
  release of their own.
- Where none of the data sets has the buildings (among others South Korea, China, Taiwan, Iran, Turkey, Morocco, Russia,
  and North America beyond the heights in the map), they get the median of the place's known heights, or keep an
  assumed 10 m when the place knows fewer than 20.
- In places made again from old files, the buildings whose height came from the map have an empty `height_source`:
  the old files do not say whether the map gave a height or a number of floors.

## 9.2.0 - Every module checked, and farm land
The parts of the simulator that the search for errors before 9.1.1 did not reach are now compared with formulas, standards,
other tools or a second calculation of our own. Waves over farm land meet its woods, hedges and houses. From this version on,
a release goes out only after all stored comparisons gave the same results again.

- New: `fullwave.LandWave` computes the wave over hills with trees, hedges and houses on them (`fullwave.Cover`), from the
  antenna over the crowns, through them and down behind them. Over bare ground it agrees with `TerrainWave` within 0.04 dB
  (95 % of the places) and with the exact field over flat metal within 0.07 dB. `terrain.fetch_tree_heights` reads the
  heights of trees anywhere on Earth from the open map of Meta and the World Resources Institute, and
  `fullwave.cover_from_heights` turns them into land cover. Compared with two measured drives, without any fitting: on 10 km
  of road in Denmark (970 MHz) the loss was 9.4 dB too low over bare ground and is 1.5 dB too low with trees, 2.5 dB too high
  with trees and houses. On a farm in North Carolina (915 MHz) it was 8.2 dB too low and is 2.4 and 1.4 dB too low, if the
  receivers stood 10 m high (their height is not published). Single places still differ by 6 to 8 dB. A third drive, in the
  Bekaa valley in Lebanon, could not decide: about 20 dB are missing at every distance, with and without trees, probably in
  the receiver. Example: `examples/88_farm_land.py`.
- Fixed: in large scenes the ray tracer missed a path around a corner now and then, because it looked at an edge in five
  points only. An edge that seems dark is now looked at in 64 points. Of 111,000 links in Chicago and Oakland, 1 in 3,000 had
  missed a path that matters (more than 0.1 dB); now none does. Tracing takes no longer.
- Fixed: `system.mec.uplink_rates` gave users the power for 10 resource blocks but the rate of the whole carrier. The power
  is now spread over the blocks a user gets, users who send tasks at the same time share the blocks, and `n_prb` sets a fixed
  number. Rates and offloading plans change.
- Fixed: `mobility`, `duplex`, `rtnet` and the ns-3 export took the carrier of the first cell for all cells of a network with
  several carriers. They now refuse such a network. The ns-3 export also refuses cells that differ in what its file can't say
  (antenna, tilt, bandwidth, noise figure), and `ns3.compare` uses only the cells that were exported.
- The bundled neural radio map learned from maps of 9.1.1 instead of 2.18. Against today's ray tracer the error out of sight
  falls from 11.2 to 11.0 dB on ten generated cities, and on the Manhattan grid from 9.5 to 8.7 dB. On the benchmark with
  real cities it is mixed: 13.7 dB (13.8 before) on the test cities, 9.5 dB (8.9 before) on the cities in Africa and Oceania.
- `tools/train_radiomap.py` works with several workers (it stopped at once before).
- Checks before a release: `tools/release_checks.py` repeats 40 comparisons and compares the results with the stored ones in
  `docs/`. The release workflow runs them, and the comparison with Sionna, NeoRadium and the MATLAB 5G Toolbox, before it
  uploads to PyPI, and stops if one changed. The same checks run on pull requests that set a new version.
- Checked, without a finding: the ITU recommendations P.452, P.528 and P.1812 against the validation files of the ITU, P.676,
  P.838, Hata, COST 231 and Walfisch-Ikegami; the CDL, TDL and large-scale tables of TR 38.901; convolutional, turbo, LDPC
  and polar decoding and the iterative receivers against Sionna; SCMA detection by trying every combination; cell-free
  networks against closed formulas; scene files in Mitsuba, glTF and scenario format (the same paths after a round trip); the
  ten bundled models.
- Not checked: CuPy, real radios, and the workflow with real ns-3 and OMNeT++ installations.
- Tutorial 24 (`examples/24_measurement_calibration.py`) finds the wall material again (scale 1.74, true 1.8). Since 8.0.0 it
  gave 0.81: the ray tracer finds one more real path, and the comparison of the number of paths moved one receiver 2.5 m
  away. The example no longer compares that number (`w_unmatched=0`).

Known limits, not corrected in this release:
- Many buildings of both city libraries (atlas-1 and atlas-2) have no height in OpenStreetMap and stand there with an assumed
  10 m.
- The ray tracer keeps the 400 strongest scattering tiles of a transmitter (`max_tiles`). In cities, users deep in shadow can
  lack scattered power or have no path. More tiles help and cost time.
- `LandWave` follows one vertical slice. Waves around the side of a wood or a house, or along a street between houses, are
  not in it: with many houses on the line the loss comes out too high.

## 9.1.1 - Corrected errors in models, files and setups
A search for errors in the whole simulator found the ones below. Most gave a wrong result without a warning. Results that
change: beam datasets, the uplink of system simulations, ray tracing with terrain maps or buildings that hang in the air,
coverage maps with the 3GPP formulas on hills, and everything read from or saved to the files named here.

- Fixed in the ray tracer, its maps and its files (none of these gave a warning before):
  - The rim of a terrain map no longer diffracts. It gave users without any path a false one, near -137 dB in the test.
  - Buildings and extruded objects that hang in the air have an underside, with its edges. Before, waves went into them
    from below without loss, and reflected off the inside of the roof.
  - `from_osm` and `from_geojson` say how many buildings have no height in the map data and were given `default_height`.
    `Building.height_source` tells where each height comes from (`"height"`, `"levels"` or `"assumed"`). Scenario files
    keep it, and new city files hold the shares as `height_sources`. A building that
    OpenStreetMap describes both as an outline and as a relation comes in once.
  - Coverage maps with the 3GPP formulas, and hybrid channels, count antenna heights from the ground, not from sea level
    (up to 5 dB at 1 km in the test). Coverage, radio and line-of-sight maps follow `scene.ground_z`.
  - Two materials with the same name and other values stay apart in a scene and in scenario files. Files also keep
    absorbers and the values of the layers of a wall.
  - Hybrid channels keep velocities, Doppler shifts and antenna turns.
  - `radar_echoes` counts the turning of a target in its Doppler shift, and leaves the order of the objects as it was.
  - Leaves in `oak() + rain(10)` no longer fall with the rain. `add_traffic` puts vehicles on the ground of hills.
  - `radio_map(method="sbr")` obeys `los=False`.
  - Warnings where something is left out: trees, weather, pillars, people and patterned walls in `method="sbr"` and in
    scenario files, patterned walls in the differentiable tracer, and `permeability` in the ray tracer.
- Fixed: `ai.beam_dataset` sent its transmit beams with the steering vector instead of its conjugate. The beams were mirrored left to
  right and pointed above the horizon. The best beam gains 4.5 to 6 dB, and beam prediction becomes harder: with 8 of 32
  beams measured, the strongest measured beam is the best one in 22 % of the cases instead of 42 %, and the network finds it in
  67 % instead of 76 %. Datasets made with 2.1.0 to 9.1.0, and edition 1 of the beam benchmarks, have this error.
- AI benchmarks edition v2: new data and leaderboards for `beam-spatial` and `beam-temporal`, with the corrected beams. The other six
  tasks and their results are the same as in edition v1.
- Fixed: in `SystemSimulation` (uplink) and `DuplexSimulation`, a user that repeats a block and sends a new one in the same
  slot shares its maximum power between them, and gets no new block when the repeated one already uses it. Until now each block got
  the full power. In a macro network of 57 cells the uplink throughput stays about the same, and the 5 % user loses 20 %.
- Changed: `SystemSimulation`, `DuplexSimulation` and `NetworkChannel` refuse a network with different carriers or
  bandwidths. They used those of the first cell for all cells without a warning.
- Fixed: `run_ris` with `absolute_delays=False` gives the delay of the surface relative to the direct path.
- Fixed: `CDL.from_3gpp` (V2X) and `TDL.from_3gpp` (EPA, EVA, ETU) ignored a delay spread of exactly 100 ns.
- Fixed: `Constellation.tracks(min_elevation_deg=0.0)` returned satellites below the horizon.
- `SystemSimulation` warns that `csi_delay=0` means one slot. The guide now says that `Simulation` without a seed uses seed 0.
- Fixed, files of other programs: polygons with a notch in OBJ and PLY files (a wall around a door) were filled in; PLY
  files with texture coordinates per face or with other columns before x, y and z were misread; glTF files with
  quantized coordinates came out thousands of metres large, and those with Draco compression as an empty scene (now an
  error says what to do).
- Fixed, saved materials: `save_gltf` keeps layers, permeability, frequency bands and ranges. A Mitsuba file cannot hold
  layers and permeability, and now a warning says so. Two materials of one name stay two. Site files keep own layers, and two
  sites opened in one session no longer share a material because it has the same name.
- Fixed, setup files: a misspelled setting gives a warning, and `propagon check` lists it, with files that are missing.
  `propagon check` then returns 1. Setup files are UTF-8 on every system. `formats = ["csv"]` writes `links.csv` for the 3GPP
  model and `coverage.csv` for coverage maps (before: nothing, and an npz file). `summary.json` has `null` where a
  receiver has no path (before: `-Infinity`, which is not JSON).
- Fixed: the same seed gave other 3GPP channels with NumPy 1 than with NumPy 2. Now NumPy 1 gives those of NumPy 2, which
  do not change. With NumPy 1, `mean_rate` and lists of worn and fixed antennas work again.
- Fixed: the energy-saving study, the TR 38.843 reference results and other data files are read on Windows in Chinese,
  Japanese and Korean. SUMO recordings in which a vehicle and a person have the same id. The SOCKS5 proxy answers programs
  that send greeting and request at once. `Replay(loop=True)` leaves the reports it was given unchanged.
- Faster: `run_config` and `propagon run` computed the results of all receivers again for every receiver. The summary of a
  ray-traced setup now takes time in proportion to the number of receivers, with the same values.
- Security: `python -m propagon.hil bridge zmq` listens on this computer only. `--public` opens it to the network, and with
  `--gnb` on another computer the port that the gNB reads from is open. A broken report no longer stops the UDP receiver of the live twin or
  spoils its levels. Titles and names in 3D view pages are shown as text, never as HTML.

Known limits, not corrected in this release:
- Many buildings of both city libraries (atlas-1 and atlas-2) have no height in OpenStreetMap and stand there with an assumed 10 m.
- The ray tracer keeps the 400 strongest scattering tiles of a transmitter (`max_tiles`). In cities, users deep in shadow can lack
  scattered power or have no path. More tiles help and cost time.
- In large scenes a path around a corner is missed now and then, because an edge is tested for visibility at five points only.
- `system.mec.uplink_rates` takes the transmit power for 10 resource blocks but the rate over the whole carrier, so its
  rates are too high for users whose power is the limit.

## 9.1.0 - Community places and corrected scattering
The scenario library opens to everyone: places that Propagon users trace and publish on their own Zenodo records join
the Atlas after a check. How to add one: [Add your place](https://propagon.github.io/docs/atlas-community/). This release also
corrects the ray tracer: walls scattered too much power, and surfaces that overlap counted twice.

- Community places: the file stays on the uploader's Zenodo record, under their name and licence, and a pull request on
  propagon.github.io adds its entry to `data/atlas/community.json`, which Propagon and the website both read. A check on
  that pull request opens the file and traces 50 of its links again, and nothing is listed before a maintainer merges it.
- `propagon atlas check FILE` runs that check on your computer: the format (only a manifest and NumPy arrays, every
  checksum, nothing pickled), the contents (finite gains and delays, devices and interactions inside the scene) and 50
  random links traced again with the stored settings, which must agree within 0.5 dB and have the same strongest path
  type. A library file of 82 MB takes 8 seconds.
- `propagon atlas submit FILE --zenodo RECORD` checks the file against its published Zenodo record (the same file,
  licence, creator and ORCID) and writes the entry. Places built from OpenStreetMap or Overture buildings stay under the
  ODbL.
- `atlas.search(library="community")` and `atlas.load("community/<name>")`: community places are downloaded from Zenodo
  into the cache and checked against their SHA-256. Loading a withdrawn place names the reason, and a replaced one warns.
- `propagon atlas search` and `propagon atlas download` on the command line.
- `tools/retrace_library.py` traces every place of a library again with this version and can write the index of the new
  files.
- Correction: scattering from walls was too strong. A tile scattered the share `S^2` of the power that arrives; the published
  effective roughness model scatters `S^2` of the power that a smooth wall would reflect, so the factor `|R|^2` was missing.
  `RayTracer` and `DiffRayTracer` now have it, for both polarizations and with the wall model of the tracer. A test compares the
  scattered power with an independent integral over the wall (within 1 %). Scattered power is now the same in both directions of
  a link only for metal, as in the published model.
- Correction: where the outlines of two buildings overlap in one plane, or a triangle is there twice, a reflection, a diffraction
  and a scattering tile count once. They counted for each surface. Meshes that hold every triangle twice keep their diffracting edges.
  The live twin sometimes listed the same double reflection off a moving object twice; it no longer does.
- Effect on nine places of the city libraries (3 base stations, 800 users each) against 9.0.0: scattered paths are about 7 dB weaker (median).
  Links in view change by less than 1 dB. Of the links not in view, 2.5 % (3.5 GHz), 3.7 % (28 GHz) and 4.5 % (140 GHz)
  become weaker by more than 1 dB, by 8 dB at most. The files of atlas-1 and atlas-2 are older than this correction and
  the corner correction of 8.0.0: against them, 11 to 13 % of the links not in view change by more than 1 dB.
- Documentation: what `max_tiles` and `n_rays` cost and miss. With the default 400 tiles, users deep in shadow often lack
  scattered power or have no path. The defaults have not changed.
- New: a Telegram bot (`bot/`, not part of the package): coverage around a location, links between two locations, the
  signal along a walk, a photo over a 5G link, setup files as jobs, path loss inside any chat, quizzes and answers from the docs.
  It has the look of the website: a welcome screen with buttons, and results in its font and colors. Buildings come from the map tiles of OpenFreeMap, with Overpass as the reserve.

## 9.0.0 - The 6G (IMT-2030) evaluation toolkit
Release 9.0 of the roadmap. The new package `propagon.imt2030` evaluates a radio technology by the rules that the ITU-R
published for IMT-2030 (6G) in December 2026: reports M.2576 (requirements), M.2577 (methods, test environments, channel
tables) and M.2578 (forms). No 6G radio specification exists yet, so the technology that comes with it is 5G NR, as a
reference.

- All 19 requirements, which make 51 assessed rows and 4 optional ones, each by the method of M.2577: calculation,
  inspection, system simulation, or system and link simulation. `plan("calculated")` takes seconds, `plan("quick")` about
  20 minutes, `plan("full")` a few hours.
- `Candidate`: your own technology in a JSON or TOML file. Results of other simulators enter with their evidence.
- Uplink multi-user MIMO for whole networks, with a receiver that estimates the interference from the reference signal.
- `report`, link budgets, the acceptance rules of M.2578, and `fill_template`, which fills in its official Word form.
- Repeatable: a saved evaluation holds functions, arguments, seeds, versions and a checksum, and `verify` runs it again
  and compares. An evaluation that was interrupted goes on with `--resume`.
- Command line `propagon imt2030`.
- 5G NR meets 40 of the 51 rows. It misses the downlink peak rate by 3 %, the indoor downlink, the uplink data rate in the
  city, video in both directions and positioning in the city (`docs/imt2030-nr.md`).
- The requirements, test environments and channel tables are read from the official Word files
  (`tools/extract_imt2030_itu.py`). 1,148 of 1,152 channel values are the same as in Propagon's TR 38.901; the guide
  explains the other four.
- `SystemSimulation` frees the channels of a finished drop at once, and no longer copies the channels of large arrays
  while it sorts them. A dense urban network with 128 chains needs 5 GB instead of more than 10, with the same results.
- The live twin keeps up with the network when other programs use all processor cores: 12 times faster there.
- Fixed: large metal bodies (above 6,000 unknowns, such as the car of example 82) are solved by a method that needs SciPy.
  `pip install propagon[fast]` now brings SciPy next to Numba, and without it the error names what is missing.

Limits: the simulations use the coding, reference signals and scheduling of 5G NR, so a technology with another waveform or
code needs its own simulator for those rows. Uplink results are within about 25 % of those of 3GPP's members, so a result
closer than that to its requirement counts as open.

Guide `docs/imt2030.md`, example 90.

## 8.0.0 - Full-wave accuracy
Releases 7.1 to 8.0 of the roadmap in one: Maxwell's equations solved where the assumptions of a ray tracer end, and the
rays joined to the results. Every part is compared with exact solutions or public measurements, and its limits are named.
Older errors are fixed as well: the sign of radar echoes (7.3), echoes from the far side of closed radar targets (7.4), and in
the ray tracer the loss around the corners of buildings and paths that its search missed, mostly inside houses.

Antennas, and objects about as large as the wavelength (7.1):
- New package `propagon.fullwave`: a method of moments with triangles (`Model`, `Body`, `Port`). It solves metal
  sheets, closed metal bodies, wires as narrow strips, closed dielectric bodies with losses, and an infinite metal
  ground plane, all together in one system.
- Antennas: `dipole`, `monopole`, `yagi`, `loop`, `patch`, or any mesh with ports. A solution gives impedance,
  S-parameters, coupling, efficiency, near fields and `pattern_array()`, an antenna for every simulator of Propagon.
- `FullWaveObject` and `trace_with_objects`: an object of a ray-traced scene with its exact scattering, shadow
  included, near and far. `radar_echoes` accepts the same objects.
- Checks (`tools/check_fullwave.py`, results in `docs/fullwave-benchmark.json`): spheres are 0.001 to 0.03 dB from the
  exact series; wire antennas have the gain of NEC-2 within 0.01 dB; a link with an object is 0.4 to 3.7 % from one
  solution of the whole scene; the metal almond of the Austin RCS Benchmark Suite is 0.6 to 1.7 dB from published
  measurements at 3.5 to 10.25 GHz, where the two measurements are 0.6 to 1.4 dB from each other.
- `pip install propagon[fast]` fills the matrix about ten times faster.
- Example `examples/80_full_wave.py`.

Walls that are not solid, windows and antenna panels (7.2):
- `Cell`: one period of a structure that repeats every few centimetres, solved by finite elements (edge elements of any
  order). Boxes, round bars, metal and resistive sheets, feeds. A solution gives reflection and transmission for any
  direction, every extra direction into which a periodic wall sends power, the loss, and the field inside (`field`).
- `wall_material` turns such a cell into a material of the ray tracer (`wall_model="slab"`): reflection, transmission,
  and the extra directions as paths of kind 8. Ready-made: `hollow_blocks`, `stud_wall`, `reinforced_wall`,
  `coated_window` (with or without a pattern of lines in the coating) and `corrugated_sheet`. The cell of a wall repeats
  along the wall, that of a roof or floor along the longest side of its house.
- `Cell.element_pattern`: the pattern of one element inside a large antenna panel, coupling and mismatch included.
- Checks (`tools/check_walls.py`, results in `docs/fullwave-walls-benchmark.json`): plain and layered walls are at most
  0.0016 of the incident field from the exact solution, brick walls at most 0.003 from a second method (Fourier modal
  method), the angle at which a panel goes blind is exact within 0.02 degrees, and a ray-traced metal fence is 4 % from
  one solution of the whole fence on the side of the transmitter and 14 % behind it (13 % and 58 % without the extra
  directions).
- Example `examples/81_walls_with_an_inside.py`.

Antennas on cars, aircraft and towers, edges and round masts (7.3):
- A fast solver for large metal bodies in `Model.solve` (`method="fast"`, chosen by itself above 6,000 unknowns): only
  the close couplings are stored, the rest goes through a regular grid and the FFT (adaptive integral method, combined
  field equation on closed bodies, GMRES). A whole car with its roof antenna at 868 MHz, 97,000 unknowns, takes three
  minutes on two processor cores. `Model.factor` prepares a system for many excitations.
- `Installed`: an antenna on a platform of any size by physical optics with waves from the edges, as an antenna for
  every simulator (`pattern_array()`). Ready-made platforms `car_body` and `aircraft`; `mount` gives a mesh the edge on
  which an antenna can stand in the exact solution.
- `radar.rcs(..., edges=True)` adds the diffraction at the edges of a target (physical theory of diffraction with the
  first-order fringe currents; `propagon.fullwave.edges`).
- `Scene.add_pillar`: round or elliptic masts, columns and trunks of any material. The ray tracer bends blocked paths
  around them as creeping waves (kind 9) and adds their reflection, also after a bounce on the ground; pillars move and
  give Doppler shifts.
- Fixed: `radar.rcs` returned a scattered field with the opposite sign (a large plate reflected with +1 instead of -1).
  The cross section was right; the phase of an echo changes by 180 degrees.
- Checks (`tools/check_platforms.py`, results in `docs/fullwave-platforms-benchmark.json`): the fast
  solver is 0.2 to 0.9 dB from the reference solution of the model aircraft of the Austin RCS Benchmark Suite and 0.4 to
  1.7 dB from its measurements, which are 1.2 to 1.8 dB from each other. For measured metal plates the edges bring
  physical optics from 6.9 to 9.7 dB down to 0.5 to 1.8 dB in vertical and from 5.3 to 8.2 dB to 3.0 to 4.8 dB in
  horizontal polarization. An antenna on a metal roof is 0.2 to 0.6 dB from the exact solution, on a car 0.6 dB, on a
  round hull of one to two wavelengths radius 1.4 to 1.6 dB. Waves around metal cylinders are 0.05 to 0.4 dB from the
  exact series in the shadow.
- Example `examples/82_cars_aircraft_and_masts.py`.

Radar scenes with moving people, wheels and rotors (7.4):
- `propagon.movers`: bodies made of rigid parts that move. `pedestrian` walks and runs with joint angles averaged over 34
  recordings of the Carnegie Mellon motion capture database and the body sizes of the survey ANSUR II; `cyclist`, `car`
  with rolling wheels, `multirotor`; `Part` and `Mover` for your own, `Mover.lines` to draw them. Shapes answer with their exact highlight (round
  bodies, rods of any thickness, meshes) and with scattering from rough surfaces; skin has published properties.
- `propagon.radarscene`: `Radar` sends chirps and records raw samples of every chirp and antenna pair. Every part has its
  own distance at every chirp, parts hide each other, and echoes also come over the ground and walls of a ray-traced
  scene. Moving and bistatic radars, several transmitters in turn, beams, noise and the scene's own echoes.
  `RadarData` gives range-Doppler maps, speed over time (micro-Doppler), range over time, angle, and detections, for
  recordings of real radars too (`from_samples`). `radar_cross_section` gives the cross section of a moving body.
- Fixed: `radar.rcs` and `radar_echoes` let the far side of a closed body or an extruded object reflect as if the wave
  passed through it (up to 12 dB for a round body, 3 dB for a car seen from the front). Closed bodies now reflect from their
  outside only. `rcs` also takes a scene object, which is solid and has a floor.
- Checks (`tools/check_radarscene.py`, results in `docs/fullwave-radar-benchmark.json`): a metal ball follows the radar
  equation within 0.001 dB, its distance is found within 4 cm and its speed within 0.01 m/s; the four echoes over a floor
  agree with `radar_echoes` within 0.2 dB and 1 degree. In nine walks recorded at 60 GHz (Konya Technical University) the
  fastest foot moves 2.32 times as fast as the body, simulated 2.31 times; the spread of the speeds is 0.33 and 0.34 of
  the speed of the body, the steps 1.85 and 1.82 per second. The recorded echo is deeper (0.15 and 0.07 m). For drones and
  people recorded at 77 GHz (Saab) the speeds of motors and propellers agree; the echo of a person is 3 dB weaker than
  recorded, of three drones 1 dB stronger to 8 dB weaker.
- Example `examples/83_radar_sees_people_and_wheels.py`.

Trees, forests, rain, snow, fog and air that waves pass through (7.5):
- `propagon.volumes`: `Scene.add_tree`, `add_forest`, `set_weather` and `add_volume` fill parts of a scene with leaves,
  branches or drops. Every traced path loses power on its way through them, for both polarizations, and the power
  that is not turned into heat comes back as scattered paths (kind 10) with their delays, directions and turned
  polarization: random walks that solve the vector radiative transfer equation, to all orders of scattering.
  `RayTracer(volume_rays=48, volume_walks=4000)` sets the number of paths per receiver and of walks.
- Leaves that sway in the wind and drops that fall give fading (`trace_series`) and Doppler shifts.
- Media: `oak` with the leaves and branches measured in ITU-R P.833-10, `conifer`, `vegetation` for twelve species with
  fitted parameters, `rain`, `snowfall`, `fog`, `air`, or `foliage` with particles of your own. `ret_loss` is the forest
  model of the recommendation.
- `propagon.particles`: how one particle scatters. Drops of any size, round or flat (T-matrix), leaves as thin sheets,
  branches and needles as cylinders of any thickness, with the average over sizes and directions.
  `propagon.dielectrics`: water, ice, snow, leaves and wood.
- Trunks and masts (`Scene.add_pillar`) hide what is behind them from scattered waves, and scenes with hundreds of
  them trace five times faster. The 3D viewer draws trees, forests, rain cells and pillars.
- Checks (`tools/check_volumes.py`, results in `docs/fullwave-volumes-benchmark.json`): round drops agree with the exact
  series, leaves with the method of moments within 0.6 dB up to 45 degrees from the front. Behind an even forest the
  random walks give the loss of the ITU model within 0.6 dB in 19 of 20 cases and within 2.1 dB in the deepest (34 dB).
  Rain agrees with ITU-R P.838-3 within 15 % at 38 GHz, fog with P.840-9 within 1 % up to 100 GHz.
- A year of a 38 GHz link over 1.85 km (Zenodo 4923125): in 34 rain events the loss computed from the counted drops
  follows the measured one with a median correlation of 0.90 and a slope of 0.94. Wet antennas add 1.8 dB, or 1.0 dB
  with rain shields.
- A forest of single conifers at 28 GHz loses 10, 24, 24, 42 and 48 dB after 4, 9, 16, 26 and 37 m of foliage; published
  fits give 10 to 14, 21 to 24, 32 to 33, 35 to 36 and 36 to 38 dB, and stay near 38 dB beyond that, where the simulation goes
  on to rise. Wind of 10 m/s spreads the level behind a tree at 40 GHz by 2.9 dB (ITU-R P.833: 2.5 dB).
- Limits: real trees differ by up to ten times in their loss per metre. The built-in oak and conifer lose a third of the
  measured median below 3 GHz, and the oak in leaf twice the median above 10 GHz: take `vegetation` where the species is known. Echoes
  behind single trees spread over 0.3 to 3.9 ns at 3.5 GHz, measured ones over 2.6 to 8.2 ns.
- Example `examples/84_trees_rain_and_forests.py`.

Ray tracing over a whole band (7.6):
- `RayTracer.trace_band(tx, rx, (57e9, 66e9))` searches the paths once and finds their amplitudes at as many frequencies
  as they need (5 to 257, chosen by itself for 1 % error or `tol`). In between, amplitudes are interpolated after the
  extra delay of every path was taken out. Works with every kind of path: walls with a front and a back, periodic
  walls, edges, scattering, masts, objects, trees and rain.
- `BandPaths`: `a_at` (amplitudes at any frequency of the band), `at` (ordinary `Paths`), `power`, `response` (with antenna arrays,
  each element with its true distance, so beams turn with the frequency), `impulse_response`, `receive` (what arrives when any
  waveform is sent) and `to_channel` for every other part of Propagon: each path becomes as many copies as its changes over
  the band need, or one (`taps=1`).
- `BandAntenna`: an antenna with a pattern of its own at every frequency. `BandAntenna.over(band, pattern)` finds out how many
  solutions of `propagon.fullwave` it takes.
- Checks (`tools/check_band.py`, results in `docs/fullwave-band-benchmark.json`): amplitudes over a band agree with one trace per
  frequency within 0.03 %; pulses from 3.1 to 10.6 GHz around a metal corner agree with the exact solution (Biot and
  Tolstoy) within 0.3 %. Around corners of concrete, brick and glass the loss is 0.8 to 1.2 dB (rms) from an integral
  equation solved for the whole block, before the fix 1.9 to 2.3 dB; around dry wood 3 dB.
- A gypsum board measured from 8 to 12 GHz (Zenodo 15610052): the frequency that it reflects least is found within 0.3 GHz
  at 30, 40, 50 and 60 degrees. The level is 1.5 to 3.9 dB too high (the size of the board is not published).
- Example `examples/85_one_trace_for_a_whole_band.py`.

People and other moving bodies in a link, antennas that people wear and hold (7.7):
- `Scene.add_person` and `add_body`: people, cyclists, cars and drones of `propagon.movers` now block the paths of the ray
  tracer, bend them around their outline and reflect them, while they walk (`trace_series`) and with the Doppler shifts of
  every arm and leg. Paths of kind 9 are the waves around a body. The field behind a body is the diffraction integral along
  its outline with the waves that creep over round skin (Fock); there is no jump at the edge of the shadow.
- `Body.wear` and `Body.hold`: antennas at 26 places on a person, or in a phone in front of the chest or at the ear. They
  stand wherever the ray tracer takes a position, move with the arm or leg that carries them, and `to_channel` turns their
  patterns along. Between two antennas on one body the waves take the shortest ways over the skin, and where they see each
  other, the skin next to them doubles or cancels the field like a mirror (`propagon.onbody`).
- `propagon.bodies.factor`: the field behind a person relative to free space, without a scene.
- `propagon.fullwave.fuse` makes one closed surface around a person at any moment, for the exact solver, and
  `propagon.fullwave.mie.sphere_dipole` gives the exact field of a dipole near a sphere of any material.
- The 3D viewer draws people, cyclists, cars and drones.
- Checks (`tools/check_people.py`, results in `docs/fullwave-people-benchmark.json`): behind a person of metal the field is 1.2 to
  2.4 dB (rms) from the method of moments at 1.2 and 2.45 GHz. A published simulation of a person at 2.49 GHz (Zenodo
  11243471, exact shape not published) differs by 0.8 to 3.3 dB.
- Antennas 1 cm to 1 m from a ball of skin that stand up on it are 0.3 to 0.5 dB (rms) from the exact series between 2.45 and
  60 GHz. On a metal forearm, forearm and shank, chest, trunk and whole person the method of moments differs by 0.3 to 2.4 dB
  where the antennas see each other, by 2.2 to 2.7 dB behind the chest and the trunk, by 2.4 to 7.4 dB behind arms and legs
  and by 5.8 dB behind the whole person at 1.2 GHz.
- People who walk through a link at 73 GHz take 29 to 49 dB at the deepest and stay 3 dB below the free field for 250 to 265 ms;
  published measurements say more than 30 dB and 200 to 300 ms. Between 75 and 215 GHz the deepest level in links of 1.75
  and 2.5 m is on average 3.2 and 1.7 dB above the published fit of measurements, whose spread is 6.2 dB.
- Limits: antennas that lie flat on the skin send much weaker waves over it, and these come out with larger errors: 1.1 to 4.6
  dB in view, 1.9 to 9.4 dB behind a limb or trunk, 15 dB behind the whole person at 1.2 GHz. Waves that bounce between two
  parts of a body are left out. In a link of 1 m a person who walks sideways
  casts a shadow 19 to 37 dB deeper than measured.
- Example `examples/86_people_and_worn_antennas.py`.

Radio on the Moon and Mars, and over hills on Earth (8.0):
- `propagon.fullwave.TerrainWave`: the wave over a height profile, from an integral equation on the ground that is solved in
  one pass from the transmitter outwards. Crests, craters, slopes that reflect, the round world and any ground. Ground far
  behind acts through 5 to 30 sources for every 128 steps. 4 km between 450 MHz and 2.4 GHz take 0.1 to 0.2 s on one core, without
  Numba 0.6 to 3 s, and 100 km of hills at 2.4 GHz about 2 s. A map with 10,000 places on 8 x 8 km takes 12 s on four cores.
- `RayTracer(terrain_waves=True)`: this wave joined to the ray tracer (path kind 11), for links, moving receivers and coverage maps, next
  to the paths over buildings, people and trees. `terrain_waves=dict(average=40)` gives powers averaged over 40 m.
  Transmitters far outside the map, such as satellites, are solved from the receiver.
- `propagon.planets`: `MOON`, `MARS` and `EARTH` with radius, gravity and horizon; `fetch_heights` and `fetch_profile` read
  height maps of the Moon and Mars from the archive of the USGS, only the part that is needed: all of the Moon at 118 m
  (59 m up to 60 degrees north and south), its south pole at 5 m, Haworth crater and the Apollo 17 valley at 1 and 1.5 m,
  all of Mars at 200 and 463 m, Gale and Jezero crater at 1 m; lunar soil after its measured density and its iron and titanium, Martian soil, the air of Mars, dust storms,
  ground temperatures at any hour and depth, and the noise that an antenna picks up from ground and sky.
- `propagon.planets.skyline`: how high the hills around a place stand in every direction. They hide satellites, the Earth
  and the sun. From the floor of Shackleton crater the walls stand 19.8 to 23.5 degrees high.
- `propagon.fullwave.LayeredGround`: ground in layers with sharp or gradual borders: reflection for any angle, and
  the exact field of a wire antenna that lies on it (`wire_field`).
- `propagon.orbit`: orbits around the Moon and Mars (`body=`), and `lunar_relays`, four planned kinds of lunar relay orbits.
- Checks (`tools/check_planets.py`, results in `docs/fullwave-planets-benchmark.json`): flat ground and flat sea water are within
  0.06 dB (rms) of the exact solution and balls of 60 and 200 m within 0.01 to 0.3 dB, 60 dB deep into the shadow. Hills with slopes
  up to 36 degrees are within 0.04 dB of a complete solution of the same ground, hills of 55 degrees 0.2 to 2.2 dB. A link has the
  same loss in both directions: median difference 0.006 dB.
- Height maps with points every 12 m instead of 1.5 m change the loss in the Apollo 17 valley at 2.4 GHz by 0.9 to 1.6 dB
  (rms), points every 48 m by 3.4 to 4.5 dB.
- Against measurements: the levels that Apollo 17 recorded on the Moon from 2 to 16 MHz are met within 2.7 to 3.2 dB (rms).
  Over 10 km of Danish hills at 970 MHz the computed loss follows the measured one with 5.5 dB spread (ITU-R
  P.526: 6.4 dB); it is 9.5 dB lower on average, and the profile shows no trees or houses. The computed Moon
  radiates like a body of 234 K at 1.4 GHz, measured 233 K.
- Against ITU-R P.526 at 2.4 GHz, at hidden places that lose less than 60 dB beyond free space (medians): the formula gives 10 dB
  less loss than the wave at the lunar south pole, 2 dB less in the Apollo 17 valley, and 3 dB more in Gale crater on Mars.
- Limits: over farm land on Earth the loss comes out too low, by 9.5 dB on average in the Danish measurement, probably because
  height maps show no trees, hedges and houses. A wave travels in the vertical slice between two antennas, waves around the
  side of a hill are missing. Losses of more than about 70 dB beyond free space are uncertain by several dB (`detail=0.075`
  helps), and there other ways would win.
- Example `examples/87_moon_and_mars.py`.

The ray tracer, fixed on the way (`tools/check_ray_tracer.py`, results in `docs/ray-tracer-checks.json`):
- Waves around the corner of a building used wrong angles for its two walls. The loss was then different on the way back or for
  a mirrored building: up to 20 dB in horizontal polarization around metal, 0.5 to 2.5 dB around concrete, and up to 15 dB for
  single paths with both ends on the same side of the corner. Now it is the same, also in `propagon.difftrace`. Behind corners
  of concrete, brick and glass the loss is 0.8 to 1.2 dB (rms) from an exact solution, before 1.9 to 2.3 dB. For waves that
  run within 7 degrees along a wall it is 1 to 3 dB too low on average. The channels of the four-tool comparison contain such
  corners, thus `docs/cross-tool.json` was computed again: MATLAB decides the same for all 4,320 blocks, Sionna for all but
  one. Its decoder runs all 20 iterations, where Propagon and MATLAB stop at the first valid codeword; that block is right
  after 17 iterations and has one wrong bit after 20.
- The city libraries were traced before this fix. Three places of `atlas-1`, traced again with the corrected corners: links in
  view stay the same. Of the other links, 2 % in Rome, 4 % in Copenhagen and 26 % in Chicago change by more than 1 dB. Most of
  them get weaker, by up to 14 dB, where a wave runs close along a wall to its corner. `Scenario.retrace(fc)` traces a place again.
- `refraction=True` missed most pairs of reflections behind a wall, because the rays that look for them stopped at the first
  wall. In random towns, half of the links into a house lacked more than 0.1 dB of their power, and 5 to 11 % more than 1 dB.
  The rays now go on behind up to `max_transmissions` walls, and with up to about 60 houses every pair of faces is tried, thus
  nothing is missed. In a town of 250 houses 3 % of these links still lack more than 1 dB, with `n_rays=200_000` none.
- `mixed=True` missed about 0.4 % of the paths over a corner and a wall or roof, mostly those that graze a low roof. With up to
  about 25 houses it now tries every corner with every face. In larger scenes it looks for the faces in sight as before, now
  also by their centres, and misses 1 to 2 % of these paths.
- 1,780 links in random scenes of houses, masts, people and trees now lose the same in both directions within 0.02 dB, and
  the same when the scene is turned, moved or mirrored.
- In scenes of 10 to 60 houses, where all pairs are tried, `trace` takes 1 to 1.9 times as long as before. In towns of 1,000
  houses it takes half the time, and `mixed=True` is 1.7 to 2.5 times faster with up to about 10 houses.

Also fixed: `ai.hub.load_file` opens saved neural radio maps and neural receivers. It knew only the CSI models.

## 7.0.1 - Scenario library, part 2: 508 places in 136 countries
- Propagon Atlas 2: 508 real places in 136 countries on six continents (Asia 212, Europe 93,
  Africa 80, North America 56, South America 56, Oceania 11). 400 are urban cores (33 of them
  dense urban), 60 are suburbs about 10 km from a city centre and 48 are rural towns of about
  20,000 people, chosen from Natural Earth's populated places. Each is ray traced like
  library 1: 3.5, 7, 15, 28, 60 and 140 GHz, three rooftop base stations, a user grid at 1.5 m
  (5 m spacing over a 400 m square), up to two bounces with diffraction and diffuse scattering,
  the 32 strongest paths per link. 2.51 million users and 634 million paths in 35.4 GB,
  published as GitHub release `atlas-2` and on Zenodo (DOI 10.5281/zenodo.25550774) as the
  second version of the library 1 record.
- Every place stands on built-up ground: at least 10 buildings in its square and less than
  95 % of its users in line of sight. 64 points of the list were moved: 16 suburbs and towns
  whose first point fell in the sea or had no buildings (moved inland, to the same city's
  suburbs), 11 places outside Overture's coverage (their buildings come from OpenStreetMap) and
  37 points on a park, a square or open land (each moved less than 3 km).
- Known limit of both libraries: they were traced before 8.0.0, which corrects the loss of
  paths that bend around the corners of buildings. Links in line of sight are not affected
  (within 0.1 dB). In three library 1 cities traced again with 8.0.0, 2 % (Rome), 4 %
  (Copenhagen) and 26 % (Chicago) of the other links changed by more than 1 dB, most of them
  weaker, by up to 14 dB. `Scenario.retrace()` with 8.0.0 or later gives the corrected paths.
- The index ships with the package next to library 1's
  (`propagon/atlas/data/library_atlas-2.json`): `atlas.search(library="atlas-2",
  environment="rural")`, `atlas.load("macau")`. `library_index()` lists each library once,
  also after `refresh=True`.
- City pipeline: OpenStreetMap scenes are built from cached tile files on the cleaned terrain
  (`scene.osm_tile_files`); Overpass requests retry busy servers and fall back to public
  mirrors (`scene.overpass_post`); `atlas.snap_to_buildings` and `tools/snap_places.py` move
  a place onto the nearest built-up square; `city_scene` refuses a square without buildings;
  the population from the place list is kept in the scenario metadata.
- Library 1's index carries the title of its Zenodo record.
- Data: buildings by Overture Maps Foundation and OpenStreetMap contributors (ODbL 1.0, the
  scenario files are shared under the same licence); terrain Copernicus DEM GLO-30.

## 7.0.0 - Hardware in the loop
The new package `propagon.hil` connects Propagon's channels and receivers with radios, lab equipment and the programs of
real base stations and phones. It was tested with software radios, OpenAirInterface and srsRAN, not yet with a real radio.
- `ChannelEmulator`: a stream of samples through any Propagon channel (3GPP delay lines, scenarios, ray tracing,
  measurements). C code that is compiled on first use, NumPy without a compiler; how the stream is cut makes no
  difference. On one processor core, one antenna pair at 30.72 MS/s runs at 2.4 times real time, 2 x 2 antennas at
  7.68 MS/s at 3 times.
- Radios with the same few methods: `LoopbackRadio`, `FileRadio`, `LiveRadio` (loses late samples, as hardware does),
  `ZmqRadio` (srsRAN, OpenAirInterface) and `SoapyRadio` (USRP, bladeRF, LimeSDR and others through SoapySDR).
  `EmulatorBox` is a channel emulator between two of them.
- `RfsimBridge` and `ZmqBridge` put a channel between a real gNB and a real UE. OpenAirInterface's gNB and UE ran over
  both, with several antennas, and srsRAN's gNB with OpenAirInterface's UE.
- `Listener` decodes the data channel of a running stack with Propagon's receivers, and can hand the stack a clean copy
  of every decoded block. `export_c` and `export_onnx` write trained receivers as C code without dependencies and as
  ONNX files; `NativeReceiver` runs them.
- `test_model` and `reference_channel`: the 15 test models of TS 38.141-1 and -2 and the 141 reference channels of
  TS 38.104. `measure` gives EVM, frequency and clock error, and power as a signal analyser does.
- `Chamber`: a phone in a ring of 16 probe antennas, within every limit of TS 38.151 at its nine test frequencies.
- `Sounder` measures a channel through any radio, `PlaybackSource` plays it back; `save_iq` and `load_iq` for SigMF,
  Rohde & Schwarz, Keysight, UHD and GNU Radio files, `save_taps` for channel emulators.
- `python -m propagon.hil` for the command line, extra `propagon[hil]`, guide [docs/hil.md](docs/hil.md), example 75.
- Checks: the emulator differs from Propagon Link's channel by -73 dB; `tools/compare_oai_receivers.py` compares the
  receivers on the signals of a running OpenAirInterface link.
- Propagon Link: `phase_compensation`, the phase of every OFDM symbol after TS 38.211 clause 5.4, which real gNBs apply.
- Fixed: a scenario named on a moving track keeps the tables of its own report. With WINNER II, M.2135, TR 36.873, V2X,
  D2D, Berlin or Dresden as the scenario of the simulation, such a track stopped with "release must be 14 ...". Without a
  message, M.2412 UMa_B and UMi_B got the Release 19 tables on a UMa track, and UMa, UMi and InH got older ones on a
  track of mmMAGIC or M.2412. `Track.set_scenario` also takes a single name.

## 6.0.0 - A live digital twin and a 3D scene editor
Release 6.0 of the roadmap. The new package `propagon.twin` is a model of a real network that keeps up with it.

- `LiveTwin`: vehicles move as their tracks say, paths are brought up to date, and every measurement report makes the
  forecast better. A map, a place or a "what if" question is answered at any time, with Propagon Link's data rates, and
  `simulate` serves users with the schedulers of Propagon System on the twin's channels.
- `LiveTracer`: the paths of a scene in which something moves. Only what a vehicle blocks, frees or reflects is traced
  again, with the same paths as `RayTracer`: 0.17 to 0.24 s instead of 1.7 to 2.6 s in a Chicago scene of 1,571 buildings
  on 4 processor cores. `save` and `load` keep the known paths.
- `Follower`: what the measurements say about the error of the model, by cell, place and time, with an honest standard
  deviation. On the POWDER campus dataset the error falls from 8.3 to 5.9 dB, and from 8.7 to 5.1 dB at receivers that
  were new to the model (`tools/check_live_twin.py`).
- A cell that was turned, tilted, made weaker or silent is noticed, and the twin corrects itself. With 25 phones it found
  83 of 90 hidden changes within 40 s, most with the first reports, without a false alarm in 40 quiet minutes
  (`tools/check_twin_changes.py`).
- Feeds: `Replay` for recordings, `Inbox` for a UDP port or your own program, RRC MeasurementReport messages of TS 38.331 with
  positions after TS 37.355, tables of any network, and `PracticeNetwork`, which stands in for a real one.
- `SiteModel`: buildings, cells and vehicles in one JSON document, changed by operations that can be undone. It keeps the
  credit that the maker of a map asks for, and the page shows it.
- `propagon edit` and `propagon twin`: a 3D scene editor and the live view in the browser, served on your own computer. A
  recording, a UDP port or a practice network can be connected from the command line or in the page.
- `load_scene` recognizes data of OpenStreetMap in `.json` and `.xml` files, such as the answers that `fetch_osm` keeps.
- The ray tracer uses one thread for few rays with numba, up to 15 ms faster per query beside a busy BLAS library.

Limits: the twin has not followed a commercial 5G network yet, it ignores diffuse scattering and phones indoors, and it was
timed on processors only. Example `examples/73_live_twin.py`.

## 5.0.0 - The network stack: together with ns-3, OMNeT++ and other simulators
Release 5.0 of the roadmap, the last of seven parts of the full network stack. Another network simulator runs at the
same time as Propagon, with one clock, and uses its channels and its 5G network.

- New package `propagon.cosim`. `CoSimulation(channel=..., network=...)` starts the other simulator (`run`) or waits for
  one (`serve`). The other simulator leads: Propagon tells it when something can come out of the network next, and is
  asked again at exactly that time. Where a phone goes can therefore depend on what the network does.
- Channels between nodes that move while it runs: `RayTracedChannel`, `StatisticalChannel` (TR 38.901 and every other
  scenario, with spatial consistency) and `FunctionChannel`. They give path gains, or all rays for antenna arrays and
  wide bands.
- 5G networks: `LiveCells`, a `DriveTest` whose phones are where the other simulator moves them, also with
  ray-traced cells (`RayTracedCells`), and `ProtocolBench` and `DriveTest` as they are.
- `propagon cosim ns3 FOLDER` writes a module for ns-3 3.49: loss, delay and wideband models, channel matrices for
  5G-LENA, and phones and a gateway of Propagon's 5G network as network devices.
- `propagon cosim omnetpp FOLDER` writes a project for OMNeT++ 6 and INET 4.8: path loss, fading and delay for its
  radios, and 5G interfaces for its hosts and routers.
- `propagon cosim cpp FOLDER` writes a client in one C++ header. `Client` and `LiveNetwork` are for simulators in
  Python, such as SimPy. `propagon.cosim.wire` describes the messages for every other language.
- Checks against Propagon alone (`tools/check_ns3.py`, `tools/check_omnetpp.py`, on GitHub with every release): signal
  levels within 0.003 dB in ns-3 and 1e-13 dB in INET, the SINR of 5G-LENA within 0.001 dB, 28,439 packets that leave
  the 5G network at the same times to the last digit of the other clock, downloads within 1 %.
- Licences: the files for the other simulators are under the MIT licence, so they may be built together with the
  GPL code of ns-3 and with OMNeT++. No code of ns-3, 5G-LENA, INET or OMNeT++ is in Propagon. OMNeT++ is free for use
  that is not commercial; companies need OMNEST.
- Limits: IPv4 only. A `CoSimulation` is one run. The parts for ns-3 and OMNeT++ were built on Linux; Windows needs WSL.

Guides `docs/cosim.md`, `docs/cosim-ns3.md` and `docs/cosim-omnetpp.md`; example 71.

## 4.6.0 - The network stack: real programs in real time
Release 4.6 of the roadmap, the sixth part of the full network stack. The simulated network runs at the speed of the
clock, and real programs use it.

- `Emulation`: a `ProtocolBench` or `DriveTest` in real time, with packets from outside. A browser, `ping` or a program of
  your own notices what the user of a phone would: the delay, the queue behind a download, the gap of a handover.
  What the radio simulates by itself goes on next to it.
- Ways in: `Proxy` (SOCKS5 and HTTP) for a browser on any system, `NetworkSpace` for whole programs on Linux, and
  `TunPort`, `UdpPort` and `Port` for a network device, another program or functions of your own.
- `PacketFilter` gives a service a bearer of its own (TS 23.501 Clause 5.7.6).
- On the command line: `propagon emulate --proxy 1080 --down 20 --up 5`, or
  `propagon emulate --server "iperf3 -s" --phone "iperf3 -c 10.45.0.1"`.
- `RemoteRic`, `RicServer`: an O-RAN controller in a program of its own, with E2AP over TCP or SCTP. Neither end stops when
  the other one sends something that makes no sense.
- `Outside`: the simulation step by step, with packets from another program or simulator. `propagon.realtime` has the
  clock, the pacing and the record of delays for loops of your own.
- An E2 message that lacks a mandatory element is now an error, and everything that cannot be read is one kind of
  error, `Unreadable`.
- Checks (`tools/check_emulation.py`): 9,223 packets of an `iperf3` run, sent once more through a simulation without a
  clock, come out with the same bytes at the same times. `ping` takes 16.2 ms and 16.3 ms in the simulation. The TCP of
  Linux reaches 4.19, 17.0 and 42.6 Mbit/s in cells with a peak of 5, 20 and 50 Mbit/s, the simulation alone 4.17, 16.9
  and 42.2. Above that, the speed of the computer decides.
- `RemoteRic` over SCTP was tried with Linux 6.8 in a virtual machine: 1,513 messages of up to 200,000 bytes arrive
  unchanged, and the loop of a controller works as over TCP.
- Limits: IPv4 only, and TCP only through the proxy. No controller other than Propagon's has been tried.

Guide `docs/stack-emulation.md`, example 70.

## 4.5.0 - The network stack: two base stations, direct links and servers at the edge
Release 4.5 of the roadmap, the fifth part of the full network stack.

Two base stations at once (4.5):
- `DualConnectivity(master, secondary)`: a phone with two radios, any two of `ProtocolBench` and `DriveTest`, also at
  different frequencies and numerologies. `BearerPath` sends each packet over the faster way (`"split"`), over both
  (`"duplicate"`) or over one of them, in both directions (TS 38.323).
- `XnLink`: the link between the base stations, with delay, rate, jitter and loss. What crosses it are GTP-U packets with
  the frames of TS 38.425: flow control, reports of lost packets, and of a radio link that has failed.
- With `ControlConfig` the network adds, changes and releases the second base station with the messages of TS 38.331.
  When the second link breaks, or lets hardly anything through, the first one carries on.
- Checks: Wireshark reads 75,329 values of the link and 828 of the messages without a difference
  (`tools/check_xn_wireshark.py`). A simulation of TR 36.842 (Figure 8.1.1.11-3), repeated: large files get 13.3 Mbit/s
  over two links with 10 Mbit/s each, 13.2 there (`tools/check_dual_connectivity.py`).

Direct links between devices (4.5):
- `Sidelink`: devices that send to each other without a base station. Each one listens, picks free resources and
  announces them (Mode 2 of TS 38.214), checks again before it sends, gives way to urgent messages and slows down in a
  full channel. `Messages` for everybody, groups and pairs, repeated or confirmed; `HighwayChannel`, the highway
  of TR 37.885, or `DeviceChannel` for devices at any places.
- `Download(user=0, peer=1)`: every application also runs from one device to another, over a connection with the messages
  of TS 38.331 Clause 5.8.9, or over the Internet connection of the other device. 31 Mbit/s in 20 MHz.
- Checks: eight company simulations of the study on V2X (TR 38.885), of which Propagon is on average 0.01 (periodic
  messages) and 0.06 (at random times) below (`tools/check_sidelink_study.py`); 127,000 values in Wireshark without a
  difference (`tools/check_pc5_wireshark.py`).

Servers at the edge (4.5):
- `EdgeNetwork`, `EdgeSite`: servers next to the cells. When a phone drives away, its server stays, is looked up again or
  moves along with what it knows (`follow="stay"`, `"rediscover"`, `"replace"`, TS 23.548), with the messages of
  TS 24.501. `relocate` moves a server by hand.
- `Processor`, `Computer`: computers with workers, a queue and tasks of others. `App.compute` uses them.
- `Offload`: tasks from a phone to a server. `network_splits` has the ways of TR 22.874 to share AlexNet and VGG-16
  between the two, and `use="auto"` finds the fastest one.
- Checks: a drone that sends pictures through a measured private 5G network (arXiv 2403.19729): 12.3 and 25.8 ms to a
  near and a far server, 12.6 and 25.8 measured (`tools/check_edge_testbed.py`); 1.8 million values in Wireshark without
  a difference (`tools/check_edge_wireshark.py`); waiting times as in queueing theory.

Guides `docs/stack-dual.md`, `docs/stack-sidelink.md` and `docs/stack-edge.md`; examples 67 to 69.

## 4.4.0 - The network stack: protocols, connections, applications and O-RAN
Releases 4.1 to 4.4 of the roadmap in one: the first four parts of the full network stack. The new packages
`propagon.stack` and `propagon.oran` run the protocols of 5G NR over Propagon's radio, message by message.

O-RAN: controllers that watch and steer the network (4.4):
- New package `propagon.oran`: base stations with an E2 interface (E2AP v04.00, E2SM-KPM v06.00), a near-real-time
  controller (`Ric`) and control programs on it (`XApp`). Everything between them travels as encoded messages with
  a delay. An xApp of your own is a class with one or two methods.
- `Meter`: 106 performance measurements as 3GPP defines them (TS 28.552, TS 38.314), by cell, phone, slice and 5QI.
- Network slices: `slices={Slice(1, 1): RrmPolicyRatio(minimum, maximum, dedicated)}` (TS 28.541) in
  `ProtocolBench` and `DriveTest`; a bearer or an application names its slice, `qos=(9, Slice(1, 1))`.
- `DriveTest` takes networks on several carriers, cells that sleep, and interference that follows the traffic
  (`mutual=True`).
- Ready-made xApps: `Monitor`, `SliceAssurance`, `LoadBalancer`, `TrafficSteering`, `EnergySaver`; A1 policies of the
  operator (`slice_policy`, `steering_policy`, `load_policy`, `energy_policy`), checked with the schemas of the
  standard. The orders of an xApp use Propagon's own service model, because O-RAN's is not published by ETSI.
- `write_e2_pcap` writes the E2 traffic for Wireshark.
- Checks: 17,000 random values have the same bytes as with pycrate or asn1tools (`tools/check_e2_codec.py`);
  Wireshark 4.6 reads 1,089 messages with 60,279 values, none different (`tools/check_e2_wireshark.py`); policies get
  the same verdict as from `jsonschema` (`tools/check_a1_policies.py`). Two published experiments on OpenAirInterface
  test beds are repeated (`tools/check_oran_experiments.py`): slices that take turns get up to 16 % more blocks than on
  the test beds, and with three promises that do not fit in a cell the same phones lose under each policy.
- `Download(until=...)`: a speed test of fixed length.

Internet and applications (4.3):
- `apps=[WebPage(), Video(), Call(), Game(), Download(), Upload(), Ping()]` puts applications on the phones, in
  `ProtocolBench`, `DriveTest` and `StackSimulation`. Every packet is a real IP packet that crosses the radio, the
  core network and the Internet to a server and back. An application of your own is a class with one method.
- `TcpEndpoint`: a TCP written from the RFCs, with selective acknowledgements, loss detection by time (RACK-TLP),
  pacing, ECN, and CUBIC, BBR, Reno or L4S as congestion control. It exchanges files with the Linux kernel over a
  path that loses and reorders packets, and 12 transfers are at most 3 % faster or slower than between two Linux
  kernels (`tools/check_linux_tcp.py`).
- `QueueConfig` (a limit, CoDel, marks for L4S), `Internet` (distance, jitter, loss, narrow links).
- `call_quality`, `web_quality`, `gaming_quality`: opinion scores after ITU-T G.107, G.1030 and G.1072;
  `JitterBuffer`, the playout buffer of a call, which meets TS 26.114 on its six delay series.

Connection control (4.2):
- `ControlConfig`: phones that start without a connection. Broadcast, paging, random access, set-up, security,
  handover, lost links, release and suspension, with the messages of TS 38.331 V19.5.0 in their real bits
  (`rrc_message`, `read_message`: all 2,820 types; the same bytes as pycrate for 56,360 random values).
- `DriveTest`: phones with running traffic that move through a network, or along a `RadioTrace` of your own.
- `DrxConfig`, `sleep_study`, `PowerModel`: sleep cycles and the battery, after TR 38.840. `RachLoad`: thousands of
  devices on one random access channel, after TR 37.868.
- Set-up times agree with TR 37.910 (284 values, 0.5 to 1.1 % mean difference by slot pattern).
- In Propagon System: `VoIPTraffic`.

Layer 2 (4.1):
- `ProtocolBench` (one cell, seconds) and `StackSimulation` (Propagon System's network with channels, interference,
  MIMO and HARQ) run SDAP, PDCP, RLC and MAC byte for byte: segmentation, retransmissions, reordering, ciphering,
  priorities, buffer status reports and scheduling requests.
- A scheduler that knows deadlines (`scheduler="qos"`), `user_plane_latency` after TR 37.910 (685 values, 0.7 to
  2.9 % mean difference), and `write_pcap` for Wireshark, which decodes the simulated traffic without a difference.
- The tests replay 31 clauses of 3GPP's conformance sequences for phones (TS 38.523-1).
- In Propagon System: `DuplexSimulation(buffers=...)`, the hook for the protocols, and `Packets.named()`. Without the
  hook the results are the same as before.

Guides `docs/stack.md`, `docs/stack-control.md`, `docs/stack-internet.md` and `docs/stack-oran.md`; examples 63 to 66.

## 4.0.0 - Cross-tool validation and the feature checklist
- One ray-traced city scenario runs end to end in Propagon Link, Sionna, NeoRadium and the MATLAB
  5G Toolbox, with the same transport blocks and noise samples (`tools/cross_tool_validation.py`,
  `tools/cross_tool_matlab.m`, results in `docs/cross-tool.json`). It compares coded bits,
  resource grids, waveforms, channels and block errors, and runs on GitHub on every release;
  `tests/test_cross_tool.py` repeats a part of it.
- `docs/generator-checklist.json`: every feature of today's dataset generators with its Propagon
  equivalent. A test checks that each function and test it names exists.
- `interop.load` finds out by itself whether files come from Sionna, Wireless InSite, AODT or the
  MATLAB ray tracer and calls the right import; `interop.detect` only names the tool.
- `atlas.generate` takes arrays by their `kind`, from a QDANT `file` (measured patterns) or as an
  `AntennaArray` object.
- New in `atlas.Dataset`: `look_at` (point arrays at a target), `link_paths` (the paths of one
  user as a table), `path_tracks` (how long each path lives along a route), `late_power` (power
  beyond one OFDM symbol) and `to_csv` (with latitude and longitude for places on the map);
  `gain_map` and `plot_coverage` draw any quantity. New in `atlas.Scenario`: `scene_stats`,
  `set_object_velocities` (new speeds for scene objects without a new trace) and `objects_at`
  (what a path meets). `atlas.search` also filters by transmitters, paths between base stations
  and file size.
- Link 3.5.1: `ldpc_decode` and `sch_decode` take `schedule="flooding"`, the decoder of Sionna and
  the MATLAB 5G Toolbox, also without PyTorch.
- Example `62_inside_datasets_and_links.py`.
- The README and the list of scenarios say that the METIS channel model is missing: its parameter
  tables are no longer published.

## 3.3.0 - Other ray tracers and link simulators
Releases 3.2 and 3.3 of the roadmap in one.

Propagon channels in other link simulators (3.3):
- Sionna PHY: `interop.CIRSource` gives channels of any origin (`Simulation`, ray-traced,
  stored or imported scenarios) as `(a, tau)` impulse responses with Sionna's antenna and time
  axes, for one or several base stations and users; `.dataset(batch_size)` is a Sionna
  `CIRDataset`. `interop.cir_arrays` returns the same as plain NumPy arrays for any other
  Python link simulator.
- NeoRadium: `interop.neoradium_channel` gives an object of NeoRadium's own `ChannelModel`
  class with the gains and delays of a Propagon channel, or of a list of channels along a
  trajectory. NeoRadium is an InterDigital product with its own licence; Propagon does not
  contain or install it.
- MATLAB 5G Toolbox: `interop.save_matlab_channel` writes path gains, delays and sample times
  to a version 7.3 MAT-file (`interop.save_mat73`); `interop.cdl_profile` and `tdl_profile`
  give custom delay profiles for `nrCDLChannel` and `nrTDLChannel` from traced paths, simulated
  channels or TR 38.901 profiles. New MATLAB functions from `interop.matlab_tools`:
  `propagon_nr_channel`, `propagon_apply_channel`, `propagon_channel_grid` and
  `propagon_read_scenario` (reads `.pgs` scenario files).
- Checked with live Sionna 2.2.1 (`tools/compare_link_tools.py`,
  `docs/link-tools-benchmark.json`): Sionna's OFDM channel equals Propagon's to rounding
  error. In NeoRadium 0.5.3 the channel matrix agrees within 0.5 % with its default channel
  filter and 0.009 % with a 64-tap one.
- Checked in MATLAB R2026b with the 5G Toolbox on every change (`tools/matlab_check.py`,
  `.github/workflows/matlab.yml`, `docs/matlab-benchmark.json`): with the same seed, CDL-A,
  CDL-D, TDL-A and TDL-D from Propagon as custom profiles give the same path gains as the
  toolbox's own; a filtered waveform, the channel grid and the scenario reader match Propagon
  (all to 1e-15).

Import and export of ray-tracing results (3.2):
- New package `propagon.interop` (`pip install propagon[interop]` for SciPy, PyArrow and
  OpenUSD): scenes, devices and paths of other ray tracers as a `propagon.atlas.Scenario`,
  and back. Every importer writes what it assumed or left out to `meta["import_report"]`.
  - Sionna RT: `save_sionna` (inside Sionna's environment), `load_sionna`, `to_sionna`
    (arrays named, shaped and coded like Sionna's `Paths`). Full 2x2 field matrices from
    `"VH"` or `"cross"` arrays.
  - Wireless InSite: `load_insite` (`.p2m` paths, `.xml`, `.setup`, `.txrx`),
    `load_insite_scene` (`.city`, `.ter`, `.flp`, `.object`), `save_insite`.
  - NVIDIA Aerial Omniverse Digital Twin: `load_aodt`, `save_aodt` (Parquet result tables),
    with length unit, radiated power, polarizations and wall crossings.
  - MATLAB ray tracing: `load_matlab`, `save_matlab` and two MATLAB functions
    (`matlab_tools`) that turn `comm.Ray` objects into a MAT-file and back; Cartesian and
    geographic sites.
  - OpenUSD scenes: `load_usd`, `save_usd`.
- `interop.compare_paths` pairs two sets of paths by delay and arrival direction;
  `interop.regenerate` traces an imported scene again and compares.
- Checked with live Sionna RT 2.2.1 (`tools/compare_interop.py`, `docs/interop-benchmark.json`):
  all 318 line-of-sight and reflected paths of a city and of Sionna's street canyon found
  again, at most 0.023 dB apart per path. Diffracted paths pair up (2,839 of 2,840) but their
  strengths differ by 3.5 dB (median), as before: the tools use different formulas for lossy
  edges.
- Checked with MATLAB R2026b's own ray tracer in a Propagon city: 95 of 96 line-of-sight and
  reflected paths the same with its SBR method, less than 1e-6 dB apart; the missing one meets
  a wall 3 cm above the ground. Its image method returned 58, none of them with a ground
  reflection. 231 of 247 diffracted and direct paths the same (positions and delays compared).
  In the other direction `comm.Ray` objects made from Propagon's paths keep all 96 paths, and
  MATLAB's `raypl` computes the same loss (0.0001 dB). `save_matlab` stores the material of
  each reflecting surface, which current MATLAB releases require.
- InSite and AODT were checked by round trips of files written by Propagon (1,815 of 1,815
  paths) and their documentation, not with the tools themselves; the InSite path reader also
  read a real result file.
- Fixed: Mitsuba scenes written by `save_scene` could not be opened by Sionna RT when a
  Propagon material had the name of an ITU material (`Found material with name ...`).

## 3.1.0 - Every scenario, every modality
- New package `propagon.multimodal`: traffic, camera, depth, LiDAR and ray-traced channels of
  the same moments, in the same 3D scene.
- Streets (`grid_streets`, `streets_from_osm`, `fetch_streets`): lanes, directions, speeds,
  sidewalks and crosswalks, generated or from OpenStreetMap; `StreetNetwork.to_sumo` writes them
  for SUMO.
- Traffic (`simulate_traffic`): cars, vans, buses and trucks with the intelligent driver model
  (Treiber et al. 2000, Table I), pedestrians with the social force model (Helbing and Molnar
  1995), signals and crosswalks. Against SUMO 1.29 (`tools/compare_sumo.py`,
  `docs/traffic-benchmark.json`): ten cars starting from a queue stay within 0.1 mm of SUMO's
  own IDM over 60 s. `read_sumo_fcd` reads SUMO floating-car data.
- People have a radio material now: `"skin"`, the Cole-Cole model of dry skin (Gabriel et al.
  1996), within 0.06 of the published permittivities at 28, 60 and 73 GHz. Clothing is not modelled.
- Sensors: `CameraSensor` (RGB, depth, semantic and instance labels, 2D and 3D boxes) and
  `Lidar` (rings, range noise, fog, a sweep that moves with its vehicle), fixed or on a road user.
  LiDAR reflectivities are assumed values that you can replace.
- `record` plays the traffic and stores everything in one `Sequence` (`.pgq` file): paths with
  Doppler from any transmitter to any road user, what blocks each link, beam labels
  (`beam_powers`) and a PyTorch dataset. `city_sequence` does it in any scenario file or library city.
- `scenario_catalog` and `make_dataset`: one dataset for every scenario of every channel model;
  new scenario families join the catalog by themselves (97 scenarios). `docs/scenario-coverage.md` lists them.
- `pg.render` takes `object_colors` and `ground_colors`.
- Example `examples/50_multimodal.py`.

## 3.0.0 - Model hub (AI-native complete)
- New `propagon.ai.hub`: every trained model in Propagon (two generative channel models, the
  neural radio map, three CSI compressors, the CSI predictor and three neural receivers) with a
  model card: training data, valid range, accuracy on unseen data next to the classical method or
  the 3GPP companies, limits, size and SHA-256. `models`, `card`, `load` (checks the hash),
  `table`, `ModelCard.markdown`.
- `verify(id)` reruns a short check with fixed seeds and compares it with the card, so anyone can
  confirm a card's value; all ten take about 20 s.
- Your own models: `save_model` packs a model with its card, `load_file` refuses a changed file,
  `register` adds a folder to the hub, `fetch` downloads from an index (by default
  https://propagon.github.io/models/index.json) and checks the SHA-256.
- `tools/build_model_cards.py` writes `propagon/data/model_cards.json`. Example 49.

## 2.24.0 - CSI compression and prediction (AI part 2)
- New `propagon.ai.csi` for the CSI use cases of TR 38.843 Sec. 6.2. `etype2`: the Rel-16
  enhanced Type II codebook (TS 38.214 Sec. 5.2.2.2.5, rank 1, paramCombination 1-8, the
  amplitude tables and 16-PSK, payload from the index ranges). `CSICompressor`: a two-sided
  network that compresses the codebook's coefficients (the bits for its bases include their
  order); bundled models for 80, 129 and 234 bits (2, 4 and 4 beams; 3, 5 and 7 delay bases)
  beat the codebook by 0.055 and 0.016 SGCS at the first two and are 0.013 below it at the third.
- CSI prediction: `prediction_windows`, nearest historical CSI, `fit_wiener` / `predict_wiener`
  and `CSIPredictor` (beam-delay domain, one small network for all taps). 5 ms ahead at 30 km/h:
  SGCS 0.757, 0.879 and 0.927.
- `compare_38843` puts the results next to the company results of the TR 38.843 V19.0.0
  workbooks (`data/ai_csi_38843.json`, `tools/extract_38843_csi.py`); bundled models in
  `data/csi_models.json` (`tools/train_csi.py`, 15 min on 4 cores); example 46.
- Benchmarks: the `csi-compression / network` reference method (`NetworkCodec`, the report as
  real bits) on the leaderboard, trained at the benchmark's 64, 128 and 256 bits (made by the AI
  benchmarks work).

## 2.23.0 - Learned calibration (AI part 2)
- New `propagon.ai.calibration`: model parameters fitted to measurements with their uncertainty.
  `infer_materials` (permittivity, conductivity, thickness, roughness and scattering of a
  ray-traced scene, from path gains or single multipath powers), `infer_reflections` (from
  reflection losses at known angles), `infer_pathloss` (many sites that share what they have in
  common, links below the noise floor, extra predictors, shadowing correlated along the route),
  `infer_table` (delay-spread, angular-spread, K-factor and XPR distributions, starting from a
  3GPP table). Results go back into the scene, a prediction with intervals, or a scenario table.
- New `propagon.ai.bayes`: priors, gradient descent with a Gaussian approximation, and Hamiltonian
  Monte Carlo with convergence checks, in NumPy, for any log-likelihood with a gradient.
- Real glass wall at 234 and 318 GHz (22 reflections from published hall measurements, bundled as
  `data/hall_reflections.json`): permittivity 5.6 with a 90 % interval of 4.5 to 7.2; ITU-R P.2040
  gives 6.6 at 234 GHz and 5.8 at 318 GHz.
- Real campus with 25 receivers (POWDER dataset): from 3 measurements per receiver, 7.4 dB RMS on
  the dataset's test links against 10.9 dB for least squares; with 50, 6.3 against 6.8 dB. 93 to 95 % of
  the test links fall in the 90 % interval.
- `tools/check_calibration.py` (simulated fits with known answers, an independent sampler, both
  real datasets; results in `docs/learned-calibration.json`), `tools/extract_hall_reflections.py`,
  example 46.

## 2.22.0 - Benchmarks for AI channel models (AI part 2)
- New `propagon.benchmarks`: eight tasks with frozen data, fixed train, val, test and shift splits, one
  scoring function and a leaderboard each. Radio maps of 100 real cities, CSI compression and
  prediction, beam prediction in space and time, indoor positioning, material calibration, and
  signal strength measured on a campus. The shift split scores a method under other conditions.
- `bench.load` downloads a split once (63 MB for all 32 files) and checks its SHA-256 checksum.
  `bench.score` computes every metric and a 95 % interval of the main one. `bench.evaluate_codec`
  counts the bits a CSI decoder really gets.
- 31 reference methods (`bench.run_baseline`), from simple rules and 3GPP codebooks to small networks.
- Leaderboards that can be checked: `bench.entry` writes the scores with a checksum of the predictions,
  `bench.verify` recomputes them, `bench.format_table` prints the ranking.
- Command line: `propagon benchmark list | leaderboard | download | run | score | entry | verify`.
- `tools/build_benchmarks.py` makes the data, `tools/run_benchmarks.py` the reference scores; example 48.

## 2.21.0 - Every other channel model (Phase 3)
- **IMT-2020** (`M.2412-InH_A` ... `M.2412-RMa_B`): channel models A and B of Report ITU-R M.2412 with their
  own tables, for the four test environments.
- **COST 2100** (`pg.COST2100Model`): clusters with visibility regions, twin clusters, clusters common to
  several base stations, and the massive-MIMO extension with visibility along the array and a gain
  function per component. Four published parameter sets.
- **ITU-R terrain and site-general models** (`propagon.itu`): P.1812, P.452, P.526, P.528, P.1546, P.2108 clutter and
  P.2109 building entry. ITU's own data files are downloaded from itu.int on first use, not bundled.
- **Longley-Rice** (`pg.longley_rice`, `pg.longley_rice_area`), adapted from NTIA's public code; equal to NTIA's
  program within 0.00001 dB on 6,000 links.
- **Planning formulas** (`propagon.empirical`): Okumura-Hata, COST 231-Hata, extended Hata, Walfisch-Ikegami.
- **Dominant path** (`pg.DominantPathModel`), **tunnels** (`pg.Tunnel`, rays and modes) and the **high-speed train**
  profiles of TS 38.101-4 (`propagon.trains`).
- **Measurement-based model** (`pg.TCSLModel`): `"UMa"`, `"RMa"` (path loss with the base station height) and
  `"InF"`; `TCSLModel.channel` follows a moving user through correlated shadowing, LOS states and
  segments; `building=` adds the loss into a building; `los_model="squared"`.
- Scenarios may define their own indoor distance (`draw_d_in` receives the carrier) and wall loss.
- Example 47 runs all of them in a few seconds.
- **Fixed in the dataset tools (`propagon.atlas`):**
  - `Dataset.with_params` ignored a changed array `orientation` and kept the old one, without an error.
    **Channels made this way with earlier versions are wrong; generate them again.** Datasets whose
    orientation was given to `atlas.generate` are not affected.
  - Time series: `select` and `merge` took the instants for transmitters, `with_velocity` kept the old
    channels, and `with_params` and `filter_paths` returned channels without the time axis.
  - TOML and YAML parameter files were rejected.
  - An array given by its `kind` also received the default rows and columns.
  - `merge` failed when the datasets had different numbers of interactions per path.


## 2.19.0 - QuaDRiGa complete, calibration gaps closed (Phase 3)
- **Fixed:** indoor users of UMa and UMi (38.901 and 36.873) now take the zenith departure spread and offset
  of their outdoor LOS state, as Note 5 of Table 7.5-6 says. **Changed:** channels of indoor
  users with an outdoor LOS state differ from 2.18.
- Calibration: `run_full_calibration` runs the fast-fading campaign of TR 38.901 with both antenna
  configurations, incl. the singular values, against the curves of 15 to 19 companies (`full_reference`).
  `release=14` holds the indoor-office table that campaign used: the arrival spread is now 44 against
  47 degrees (it was 31).
- MATLAB: `save_channels` / `load_channels` read and write `.mat` files without MATLAB or SciPy, whole or in
  part (links, antennas, snapshots, or only the parameters). `matfile.savemat` / `loadmat` do the
  same for any data.
- `propagon.plotting` (`pip install "propagon[plot]"`): antenna patterns, a beam explorer that follows the
  mouse, tracks, layouts, scenes, scatterers, maps, random fields, orbits and ground tracks.
- Several carriers: `Simulation(fc=[...])` and `Layout(fc=[...])` return one channel per carrier.
- Buildings: `o2i_low_loss`, `o2i_corr_dist`, `o2i_shared` and `o2i_max_depth` for the penetration loss.
- Layouts: `set_scenario` with an indoor fraction, `los_states`, `power_map(kind="phase")`, KML files
  with embedded antennas and pairing.
- Analysis: `sphere_test_array`, `estimate_xpr`, `phase_difference`; `estimate_angles` is more exact for
  directional elements; thresholds and bins for the spreads in `metrics`; `SoS.acf_2d`, `SoS.calc_mse`.
- `read_paths_csv` turns the path list of any ray tracer into channels.
- Example 44 replays a drive with a hand-made list of LOS and NLOS stretches.

## 2.18.0 - Neural radio maps (AI part 2)
- New `propagon.ai.radiomap`: `NeuralRadioMap` predicts the path gain and a no-path flag on a
  4 m grid from the building map in about 0.1 s, against 3-6 s for the ray tracer it learned
  from. NumPy inference (`propagon.link.nn` layers), so it runs in the browser.
- Bundled model `data/neural_radiomap.json` (3.5 GHz, 1.5 m receiver), trained on 1,240
  ray-traced generated cities. On 10 unseen cities: LOS RMSE 1.1 dB, NLOS RMSE 10.6 dB
  (median 4.3 dB); 6.9 dB on a Manhattan grid it was not trained on.
- `random_city`, `map_features`, `radio_map_training_data`, `train_network` (PyTorch on the
  CPU), `evaluate_radio_map`; `tools/train_radiomap.py` rebuilds the model; example 45.

## 2.17.0 - Editable builders and spatial consistency at both ends (Phase 3)
- `pg.Builder`: the parameters of every link in stages (large-scale parameters, clusters,
  scatterer positions, channels). Read, change or reuse a stage before generating the next;
  an unedited builder gives the same channels as `Simulation.run`. `copy`, `split`,
  `with_arrays`, `set_values`; `Layout.builders()` makes one per scenario.
- `Builder.add_paths(scenario)` combines the paths of two scenarios on one link, with rules for
  the direct path and the ground reflection. `Builder.add_clusters(...)` places clusters relative
  to the map, a terminal, its heading or the direct line, with power relative to free
  space, the transmit power or the path loss.
- `Simulation(link_consistency="both")`: LOS state, large-scale parameters and (with
  `ssf_consistency`) clusters are functions of both positions, so nearby transmitters see
  similar links. **Changed:** this is now the default when the transmitter moves, so
  dual-mobility channels with the same seed differ from 2.16; `link_consistency="rx"` restores
  them.
- Long tracks: `run(transition="paired")` replaces clusters one at a time with a partner of
  similar power; `merge_segments` does the same for separate channels; `Simulation.stream`
  yields the track piece by piece with two segments in memory.
- `Simulation(k_profile=True)` follows the K-factor along the track; `sf_profile` returns shadow
  fading, K-factor and loss at every snapshot.
- `Simulation(element_delays=True)`: a delay per antenna pair (`Channel.element_delays`), used by
  `frequency_response` and `impulse_response` (beam squint of large arrays).
- `Simulation(spread_matching=True)`: every link meets its drawn delay and angular spreads, for any
  scenario. XPR correlations of parameter tables now take effect (per-link XPR).
- `Track.street(street_length="berlin")`: way from crossing to crossing measured on 7,475 streets of
  the Overture Maps road network (`tools/measure_street_lengths.py`).

## 2.16.0 - The last scenario families (Phase 3)
- WINNER II (D1.1.2 V1.2): `WINNER-A1`, `B1`, `B3`, `B4`, `C1`, `C2`, `C4`, `D1` with their
  own path loss (street grid, walls and floors, outdoor to indoor), LOS probability and
  Tables 4-5/4-6; the generic path-loss models `winner_pathloss`, `winner_los` and
  `winner_nlos` for parameter tables.
- ITU-R M.2135-1 (IMT-Advanced): `M.2135-InH`, `UMi` (hexagonal or Manhattan, O2I), `UMa`,
  `SMa`, `RMa`.
- mmMAGIC D2.2 (final model, 2-100 GHz): `mmMAGIC-UMi` and `mmMAGIC-Indoor`, its building
  penetration loss, and `subpath_method="mmmagic"` for every scenario. Paths are generated so
  that the delay and angular spreads of each link equal the drawn values where the path
  powers allow it.
- Measured cities (Jaeckel, Ph.D. thesis, 2017): `Dresden-UMa` (2.53 GHz) and `Berlin-UMa`
  (2.68 GHz), with the weak direct path that NLOS links keep in the measurements.
- Device-to-device (3GPP TR 36.843): `D2D-Urban`, outdoor and outdoor to indoor.
- Satellites: `Jaeckel2020_NTN_DenseUrban`, `Urban`, `Suburban`, `Rural` (arXiv:2010.01002)
  and `LandMobileSatellite`, the two-state fading model of ITU-R P.681-11 (54 tables, 1.5-5
  and 10-20 GHz) as a series, a `Channel` or a predicted distribution.
- Scenario hooks: `pathloss_xy` (laws that need both street legs), `always_o2i`; the
  scenario's `o2i_loss_db` now also receives `los` and `elevation_deg`.
- Checked: table values against the reports, the WINNER II Table 4-8 output spreads, P.681
  series against its predicted distribution, delay and angular spreads against the tables.
- Not included: MIMOSA (its report is not public; ITU-R P.681 covers land-mobile satellite),
  the Berlin UMi campus and square tables and the 5G-ALLSTAR D3.1 set.

## 2.14.0 - Scenario library, part 1: 100 cities (Phase 2)
- Propagon Atlas 1: 100 real cities on six continents, each ray traced by Propagon at 3.5, 7,
  15, 28, 60 and 140 GHz with reflection (up to two bounces), diffraction and diffuse
  scattering: three rooftop base stations, a user grid at 1.5 m (5 m spacing over a 400 m
  square), base station to user and base station to base station links, polarimetric paths.
  4.8 GB in 100 `.pgs` files, published as GitHub release `atlas-1` and on Zenodo
  (DOI 10.5281/zenodo.25509358), with the setup that made each file.
- The library index ships with the package (`propagon/atlas/data/library_atlas-1.json`):
  `atlas.search(...)` works offline, and `atlas.load("chicago-loop")` downloads once, checks
  the SHA-256 and opens the scenario from the cache.
- Data: buildings by Overture Maps Foundation and OpenStreetMap contributors (ODbL 1.0, the
  scenario files are shared under the same licence); terrain Copernicus DEM GLO-30.

## 2.13.1 - The last Sionna RT gaps
- Perfect absorber: new material `"absorber"` (`Material.absorber=True`). Every path that
  reflects on, diffracts on, scatters from or passes through an absorbing surface is dropped.
  Mitsuba XML (`absorber-radio-material`, as Sionna RT writes it) and glTF read and write it.
  Against Sionna RT 2.2.1 on a city with an absorbing wall and kiosk: 588 of 589 paths the
  same, total gain 0.0001 dB apart (median).
- Shoot-and-bounce radio maps: `radio_map(..., method="sbr", samples=...)` (new module
  `propagon.sbr`). Rays from each site on a Fibonacci sphere carry their field through
  reflections (TE/TM, slab or half-space walls, roughness) and wall crossings, and add their
  power to every cell they cross: the mean gain per cell at a cost that does not grow with
  the number of cells. Planes, flat ground grids and meshes; precoders, codebooks and receive
  antennas as in `method="paths"`. Against Sionna's `RadioMapSolver` on the shared 8 by 8
  grid with 10 million rays: cells 0.02 dB apart (median, isotropic) and 0.03 dB (4 by 4
  precoded); 1.0 s against 0.47 s for Sionna on the same 4-core CPU (31 s for exact paths
  in 2.7).
- Compiled ray queries (new module `propagon.kernels`, `pip install propagon[fast]` for
  numba): the BVH closest-hit and any-hit queries on the NumPy backend and the geometry test
  of mixed reflection-diffraction candidates run in compiled loops on all cores, with the
  same results as the array code (which stays in use for torch, CuPy and the browser; set
  `PROPAGON_NUMBA=0` to turn the kernels off). Path tracing on the 2.4 scenes: 0.09, 0.30 and
  1.9 s against Sionna's 0.74, 2.1 and 3.5 s (5,760 triangles); mixed diffraction 1.8 and
  4.1 s against Sionna's 7.4 and 14.1 s (2.5: 27 and 43 s).
- Ray-traced images (new module `propagon.imaging`): `pg.render(scene, camera, paths=, radio_map=, ...)` and `pg.Camera`
  (with `Camera.overview(scene)`): material colours, sunlight with ray-traced shadows, sky
  light with ambient occlusion, glass and metal reflections, haze, anti-aliasing; radio maps
  on their own surface and paths coloured by kind (as in `pg.show`); PNG output without an
  imaging library (`pg.save_png`).
- `tools/compare_sionna_gaps.py` (steps `export`, `sionna`, `compare`, `compare-radiomap`,
  `compare-speed`) writes `docs/gaps-benchmark.json`. Example `examples/41_sionna_gaps.py`.
- Fix: InF-SH and InF-DH line-of-sight probability used the inverted height ratio
  (h_c - h_UT)/(h_BS - h_UT) instead of (h_BS - h_UT)/(h_c - h_UT) from TR 38.901 Table
  7.4.2-1, so a high base station saw far too little line of sight (P(LOS) at 10 m in InF-SH
  was 0.05, now 0.98). New test `test_inf_high_bs_los_probability`.
- Fix: `atlas.Scenario.retrace` now traces exactly like `trace_scenario` (no base station
  self link, stored pruning settings) and no longer warns about division by zero.
- Docstrings for 30 public functions and classes that had none, and for the base
  `Scenario.los_probability`, `pathloss` and `params` (units: fc in GHz).
- Examples: 36 indoor factory, 37 scenario files, 38 dataset generator, 39 dataset tools,
  40 city pipeline. Example 21 downloads its terrain with `fetch_dem` instead of reading a
  file that is not in the repository. All examples have numbered step headers, used by the
  website's step-by-step release tutorials.

## 2.13.0 - City pipeline (Phase 2, scenario library)
- New `propagon.atlas.city`: `city_scenario(name, lat, lon, ...)` builds a ready scenario for
  any place on Earth: Overture buildings with ITU-R P.2040 materials (glass above 40 m),
  Copernicus GLO-30 terrain cleaned of buildings and trees (`ground_from_dsm`; the DEM is a
  surface model), three rooftop base stations on the roof corner nearest the centre
  (`place_base_stations`), a user grid at 1.5 m (`user_grid`), base station to user and base
  station to base station links at 3.5, 7, 15, 28, 60 and 140 GHz, and optional drone, vehicle
  route, moving traffic and satellite device sets.
- `build_cities(cities, out)` traces a whole list with resume, logs and an `index.json` with
  SHA-256 hashes; `tools/build_atlas.py` runs it from the command line (`--library 1|2`,
  `--backend torch`). City lists: `atlas/data/cities_v1.json` (100 cities, 6 continents) and
  `cities_v2.json` (508 places in 136 countries, incl. suburbs and towns).
- `propagon.atlas.special`: TR 38.901 office and factory scenes with ceiling access points,
  drone grids, vehicle routes, moving traffic and satellites.
- `propagon.atlas.library`: `search(...)`, `download(name)` (resumable, hash-checked, cached)
  and `atlas.load("city-name")`; `make_library_index` for published libraries.
- Backend: torch on Apple MPS now converts float64 inputs to float32, and the BVH miss
  value fits float32.
- Releases whose tag does not start with `v` (data releases) no longer publish to PyPI.

## 2.12.0 - Dataset tools (Phase 2, scenario library)
- New `propagon.atlas.Dataset`: per-link line of sight, path count, gain, delay spread and
  angles; `select`, `sample` (uniform, random, by power or LOS), `grid_select`, `within`,
  `along(route)`, `active`, `coverage`, `filter_paths`, `with_velocity` and `doppler`,
  `time_series`, `stats`, coverage/ray/PDP plots, `save`/`load_dataset` (NPZ), `merge` and
  `to_torch`.

## 2.11.0 - Dataset generator (Phase 2, scenario library)
- New `propagon.atlas.generate(scenario, params)`: one parameter file (TOML, JSON, YAML or
  dict) turns a stored scenario into channels: antenna arrays at both ends (any
  `AntennaArray` or `arrayant` kind) and their orientation, OFDM frequency responses,
  sampled impulse responses or raw paths, path filters (kinds, order, power, field of view).
  Matches `Paths.to_channel` to 1e-15.

## 2.10.0 - Scenario files (Phase 2, scenario library)
- New `propagon.atlas` with the `.pgs` scenario file: a ZIP of a JSON manifest and NumPy
  arrays holding the exact scene (buildings, meshes, terrain, objects, materials), the tracer
  settings, every device set and the traced paths of every link and carrier (polarimetric
  gains, delays, angles, Doppler, interaction points and faces). SHA-256 per array, lazy
  reads, `Scenario.retrace(fc)` repeats the trace exactly, `prune_paths`,
  `trace_scenario(...)` traces receivers in chunks.

## 2.9.0 - Scene files, 3D viewer and radar targets (Phase 1, matching Sionna)
- New `propagon.sceneio` with `load_scene(path)` and `save_scene(scene, path)`:
  - Mitsuba XML, the format of Sionna RT scenes and of Blender's Mitsuba add-on: `ply`, `obj`
    and `stl` shapes, the built-in `rectangle`, `cube`, `disk`, `sphere` and `cylinder`, their
    transforms (translate, rotate, scale, matrix, lookat), `<default>` variables and
    `<include>`. Materials: `itu-radio-material` (any thickness), `radio-material`
    (permittivity, conductivity, thickness; scattering and XPD coefficients are reported), and
    any other bsdf by name (concrete, brick, glass, metal, wood, ground, ...).
  - glTF 2.0 (`.gltf` and `.glb`, from Blender, SketchUp, OSM2World, ...): every node of the
    scene with its transform, Y-up turned to Z-up, materials by name.
  - Writing: Mitsuba XML with binary PLY meshes (Sionna RT reads it), glTF with each material's
    parameters in `extras` (read back exactly), or a single PLY or OBJ.
  - `objects=` turns chosen shapes into movable `SceneObject`s. With `ground="auto"` the flat
    shape under the scene becomes the ground plane; a file without one gets no ground plane
    (new `Scene.ground_plane`). `scene.import_report` lists what was matched or skipped.
  - `Scene.add_mesh(..., name=)` keeps mesh names.
- Diffraction on any mesh: the ray tracer now finds the diffracting edges of triangle meshes
  (shared edges with a convex angle, and free edges of screens), not only of extruded
  buildings. Closed parts that wind inwards are turned the right way.
- New `propagon.viewer` with `show(scene, paths=, radio_map=)`: an interactive 3D view (WebGL,
  no other library, works offline) of the scene, its objects, the paths coloured by type and
  dimmed with power, and radio maps on any surface, with layer switches and a colour bar. It
  appears in Jupyter, JupyterLab, VS Code and Colab cells; `save()` writes a standalone page.
- New `propagon.radar`:
  - `rcs(triangles, fc, incident, scattered)`: physical-optics radar cross section of any mesh
    as a 2 by 2 polarimetric scattering matrix (exact integral over each flat triangle), mono-
    or bistatic, with optional self-shadowing and a Fresnel approximation for non-metals.
    Near-field mode with spherical waves from given source and observer points.
    `monostatic_pattern`, `rcs_dbsm`, `plate_rcs`, `sphere_rcs`.
  - `radar_echoes(rt, tx, rx, target, fc)`: echoes through the ray-traced scene, for a mesh
    object (physical optics, near field when needed), a TR 38.901 Clause 7.9.2 sensing target
    (`isac.SensingTarget`, one or five scattering points) or a `PointTarget` with any RCS.
    Every incoming path is paired with every outgoing one: delay, bistatic range, Doppler
    shift (all moving parts), polarimetric amplitude, `channel(freqs, times)`. `max_depth`
    counts the target's scattering as in Sionna RT; the target's body blocks echoes that
    pass through it.
- Checks:
  - Sionna RT's own example scenes read by Propagon (`tools/compare_sionna_rt.py
    export-scenes` / `sionna-scenes` / `compare-scenes`, `docs/scene-benchmark.json`): in
    Munich (38,934 triangles) 231 of 232 paths are the same with the receivers' total gain
    0.03 dB apart (median); in the street canyon with cars 711 of 716, 0.01 dB. A Propagon
    city written by `save_scene` and read by Sionna: all 753 paths, 0.0004 dB. With edge
    diffraction, found from the meshes by both tools, 97 to 98 % of the paths are the same;
    their gains differ by the different lossy-wedge models already seen in 2.5.
  - Radar echoes against Sionna RT's `RCSSolver` (`sionna-radar` / `compare-radar`,
    `docs/radar-benchmark.json`): a 10 m^2 point target, all 161 echoes, 0.02 dB at most; a
    TR 38.901 vehicle with five scattering points, 767 of 769 echoes, 0.16 dB at most.
  - Physical optics: a flat plate matches the textbook pattern to 0.01 dB, a sphere the exact
    PO integral to 0.05 dB, the triangle integral matches direct sampling, and the near-field
    mode matches a direct spherical-wave integral to 0.1 dB.
- Example 35, `tests/test_sceneio.py`, `tests/test_radar.py`.
- Limits: physical optics leaves out edge diffraction on the target, creeping waves and
  multiple bounces (corner reflectors). The viewer draws in the browser and does not render
  images from Python. Sionna RT is faster on large scenes and has a photo-realistic renderer.

## 2.8.0 - Gradients through the ray tracer (Phase 1, matching Sionna)
- New `propagon.difftrace` with `DiffTracer(rt, fc)`: differentiable ray tracing with
  PyTorch. Every `trace(tx, rx)` runs the full ray tracer first, so the set of paths always
  belongs to the current geometry (unlike the fixed path set of `ai.DiffChannel`, 2.2). Each
  path is then rebuilt in PyTorch from its record, for every path kind: line of sight,
  reflections (half-space or layered slab, roughness), refraction through walls, UTD edge
  diffraction, diffuse scattering (all three patterns, cross polarization) and all mixed paths.
- The interaction points come from one Newton step on the path length (Fermat's principle)
  in the local coordinates of their faces and edges. The value does not change, but its
  derivative is the exact derivative of the stationary points, so gradients include how
  reflection and diffraction points slide.
- Gradients with respect to: transmitter and receiver positions and velocities; the pose,
  velocity and turn rate of every scene object; per material `eps_r`, `sigma`, `thickness`,
  `roughness`, `scattering_coefficient`, the pattern exponents `alpha_r`, `alpha_i`,
  `lambda_`, and `xpd`; antennas through `DiffArray` (orientation, element positions, slants,
  TR 38.901 pattern parameters or any PyTorch pattern) and precoders.
- `DiffPaths`: `a`, `delay`, `dod`, `doa`, `doppler`, `points` as tensors, `gain`,
  `gain_db`, and `channel(freqs, tx_array=, rx_array=, ..., times=)`, the frequency response
  with antennas, carrier phase and Doppler, as `Paths.to_channel`.
- `diff_radio_map`: differentiable radio maps on any `MapSurface` (path gain, received power,
  SINR, best beam with an optional soft maximum), equal to `radio_map` to 1e-14.
- `Paths` records `tiles`, `crossings` and `scatter_phase` (which tile, which walls, which
  random phase), so every path can be rebuilt exactly.
- Checks: the rebuilt paths equal the ray tracer for every kind (largest relative difference
  about 1e-11). Gradients agree with finite differences of the ray tracer to about 1e-7 for
  every parameter above. Against NVIDIA Sionna RT 2.2.1 (`tools/compare_sionna_rt.py
  sionna-gradients` / `compare-gradients`, `docs/gradient-benchmark.json`; 8 by 8 grid,
  receivers where both tools find the same paths): derivatives of each receiver's log gain
  with respect to transmitter and receiver positions and wall permittivity, conductivity and
  thickness agree to 3e-5 (normalised RMS) with reflections up to three bounces and to
  1.4e-4 with refraction, the single precision limit of Sionna. Diffraction gradients are not
  compared, because the two tools' diffraction values differ (2.5).
- Example 34 (tune two sites from 78 % to 94 % coverage, learn a wall material and the
  scattering of the walls from measurements), `tests/test_difftrace.py`.
- Limits: whether a path exists has no gradient (the next trace finds the new set), nor does
  the choice of scattering tiles or their random phases. Layered walls keep their layers
  fixed. Paths of the legacy `penetration=True` model keep their loss fixed.

## 2.7.0 - Radio maps 2.0 (Phase 1, matching Sionna)
- New `propagon.radiomap` with `radio_map(sites, surface, fc, ...)` and `RadioMap`. A map
  can be on any surface, as a `MapSurface`:
  - `plane`: a grid of cells on any plane (horizontal, tilted or vertical);
  - `ground`: a grid that follows the ground or the terrain;
  - `facades`: one row of points per floor, just outside every wall;
  - `roofs`: points above the roofs;
  - `mesh`: one point per triangle of any mesh, with large triangles split;
  - `route`: points along a road or a drive-test route.
  `cell_samples=k` averages `k x k` points per cell (the mean over the cell).
- Precoded maps and beam sweeps: one precoder or a codebook `(B, ports)` per transmitter,
  with the array field of every port and path. The polarization is exact, with no gain
  approximation. `steering_precoder` and `dft_codebook` build them. `RadioMap.best_beam`
  gives the best beam per point. `rx_antenna` takes a receive pattern; `coherent=True`
  keeps the carrier phase (small-scale fading).
- Metrics: path gain, received power and SINR (all other transmitters interfere), the
  serving transmitter (`tx_association`), `cdf`, area-weighted `coverage` and `summary`.
- `RadioMap.sample_positions(n, metric=, min_val=, max_val=, min_dist=, max_dist=)` draws user
  positions over area from the map, jittered within each cell, by the serving transmitter
  or a given one.
- Checks: on the street level the map equals `coverage_map` exactly (isotropic). A steering
  precoder in free space gives the full array gain, 16 times for a 4 by 4 array (to 1e-9).
  Against NVIDIA Sionna RT 2.2.1 (`tools/compare_sionna_rt.py sionna-radiomap` /
  `compare-radiomap`, `docs/radiomap-benchmark.json`): 8 by 8 grid, 400 m map of 4 m cells,
  line of sight and two reflections. The cell means agree to 0.07 dB (median, 90 % within
  0.46 dB) with an isotropic transmitter and 0.09 dB (90 % within 0.54 dB) with a 4 by 4
  TR 38.901 array and a steering precoder. Sionna is much faster for maps: 0.5 s for its 10
  million rays against 30 s for our 90,000 traced points (3 s with one point per cell, CPU).
- Example 33, `tests/test_radiomap.py`.

## 2.6.0 - Moving scenes (Phase 1, matching Sionna)
- Scene objects: new `propagon.objects` with `SceneObject` and the shapes `box`, `car`, `van`,
  `bus`, `truck`, `drone` and `mesh_object`. Each has a `position`, an `orientation` (yaw,
  pitch, roll), a `scale`, a `material`, a `velocity` and an `angular_velocity`.
  `Scene.add_object` places one. Upright boxes and extruded shapes diffract at their corners
  and roof edges like buildings; tilted shapes and meshes reflect, refract and scatter.
- Scene editing: `Scene.remove` (objects or buildings, by name, index or object),
  `Scene.edit(add=, remove=)` and `Scene.set_material`. Setting an object's position,
  orientation, scale or material changes the scene. Ray tracers rebuild their geometry
  automatically at the next trace (`RayTracer.update()` does it at once). `Scene.version`
  counts the changes.
- Doppler: `trace(..., tx_velocity=, rx_velocity=)` and `trace_many` fill `Paths.doppler`
  (Hz) from the velocities of the transmitter, the receivers and every moving object a path
  touches (reflection, diffraction and scattering points; rotation included). The function is
  `propagon.raytrace.path_doppler`. With nothing moving, the Doppler is zero and the paths are
  exactly those of 2.5.
- Time series: `RayTracer.trace_series(tx, rx, fc, times, ...)` re-traces the moving scene at
  each time (`Scene.step` moves the objects; constant turn rates follow circular arcs) and puts
  the objects back. `Paths.to_channel(times=)` turns each path by its Doppler shift for
  snapshots around one trace. Over 3 ms this agrees with re-tracing to 0.07 % (narrowband
  channel) in the tests.
- Checks: the Doppler of each path equals the change of its re-traced delay to a few mHz
  (moving and rotating bus, tilted mesh, mixed paths, scattering). Against NVIDIA Sionna RT
  2.2.1 (`tools/compare_sionna_rt.py export-doppler` / `sionna-doppler` / `compare-doppler`,
  `docs/doppler-benchmark.json`): on the 8 by 8 grid with 24 vehicles, a moving roadside unit and
  400 moving receivers at 28 GHz, 522 paths are found by both and 2 only by Sionna. Their
  Doppler shifts agree to 0.0005 Hz (median), 0.007 Hz at most, out of up to 5.1 kHz,
  including the 24 paths that reflect off moving vehicles.
- Example 32, `tests/test_moving.py`.

## 2.5.0 - Full interaction physics (Phase 1, matching Sionna)
- Refraction: `RayTracer(refraction=True)` lets line-of-sight and reflected paths pass through
  up to `max_transmissions` walls (default 2), each a thin slab of its material (ITU-R P.2040
  slab transmission, TE and TM, direction unchanged). Receivers inside buildings get paths. A
  path through one building equals free space times the slab coefficients exactly.
- Mixed paths: `mixed=True` adds paths that combine one edge diffraction or one diffuse
  scattering with a specular reflection before and/or after it (R-D, D-R, R-D-R, R-S, S-R,
  R-S-R) within `max_depth`, by the image method from the mirrored source or receiver.
  Candidates come from ray fans from the transmitter, three points on every edge and every
  receiver, with a low-elevation band (`mixed_band`) for walls seen at grazing angles. With
  perfectly conducting wedge coefficients the paths are reciprocal (same paths and gains with
  transmitter and receiver swapped).
- Scattering patterns: new `propagon.scattering` with `LambertianPattern` (default, as
  before), `DirectivePattern(alpha_r)` and `BackscatteringPattern(alpha_r, alpha_i, lambda_)`
  of the effective roughness model, normalised numerically so each conserves the scattered
  power (to 0.03 %); `scattering_pattern` takes one pattern or `{material: pattern}`;
  `scattering_xpd` sends a share of the scattered power into the cross polarization.
- `diffraction_lit_region=False` keeps only diffraction into the shadow region.
- `Paths.interactions` (type of each interaction point) and `Paths.transmissions` (walls
  crossed). Defaults are unchanged: with the new options off, paths equal 2.4 exactly.
- Checks against NVIDIA Sionna RT 2.2.1 on the Chicago and 8 by 8 grid scenes
  (`tools/compare_sionna_rt.py sionna-physics` / `compare-physics`,
  `docs/interaction-benchmark.json` and `-metal.json`): refraction finds the same paths with
  per-path gains within 0.005 dB (median). Diffraction: both find the same paths (28,000
  matched; 59 only in Sionna, about 2,500 only in Propagon). On metal, single-diffraction
  paths agree to 0.02 dB (median) unless the incident wave grazes a wall (within 10 degrees);
  there the tools differ by a median of 1 to 28 dB, and Propagon's coefficients equal the
  exact solution of the perfectly conducting wedge (new test, 0.01 dB, grazing included). On
  concrete the tools use different published heuristics for lossy wedges and differ by 1.7
  to 5.6 dB (median) away from grazing.
- The edge, face and tile helpers of the tracer were split out (`_utd_field`,
  `_reflect_at`, `_scatter_field`) so single and mixed paths share one implementation.
- Example 31, `tests/test_interactions.py`.

## 2.4.0 - GPU ray-tracing engine (Phase 1, matching Sionna)
- New `propagon.rtcore.BVH` (also `propagon.BVH`): a bounding volume hierarchy over the scene
  triangles with wavefront traversal, all rays one tree level per step, on the active backend
  (NumPy, PyTorch on CUDA, Apple MPS or CPU, or CuPy). `any_hit` (segment blockage) and
  `closest_hit` (ray casting) give the same hits and distances as the brute-force tests of 2.3
  (single precision: distances within about 5 mm at kilometre range).
- `RayTracer(engine="bvh")` is the new default; `engine="brute"` keeps the 2.3 tests. Every
  ray query of the tracer runs through it: segment blockage, the shoot-and-bounce launch (now
  bounded by the ground hit) and edge and tile visibility.
- The image-method refinement traces all (face sequence, receiver) pairs of one order at once
  (`_trace_sequences`), and diffraction all (edge, receiver) pairs at once, each with one
  blockage query; the UTD transition function is vectorised. Paths are identical to 2.3 (to
  about 1e-19 in the coefficients on the test scenes).
- `RayTracer.trace_many(txs, rx, fc)`: many transmitters in one call, their ray launches in
  one batch of `M * n_rays` rays; one `Paths` per transmitter, equal to separate `trace` calls.
  `coverage_map(method="raytrace")` uses it for all sites.
- Speed (CPU, 4 cores, see `docs/raytrace-benchmark.json`): 1.8-2.0x faster with NumPy and
  3.4-5.6x faster with PyTorch CPU threads on 640-690 triangle scenes; on a 2560-triangle city
  with diffraction 67 s became 25 s (NumPy) and 8 s (PyTorch CPU). No GPU was available for
  these runs, so GPU timings are not yet measured.
- `tools/compare_sionna_rt.py`: the same scenes and task (LOS and specular reflections up to
  depth 2-3, 20 cm ITU concrete slabs, isotropic V antennas) in Propagon and NVIDIA Sionna RT
  2.2.1. Both find the same paths (1,394 matched, 0 only in Propagon, 1 only in Sionna) with
  the same delays (within 0.1 ps); total received power per receiver agrees to a median of
  0.001 dB. Per-path gains differ up to about 1.9 dB on reflections near the Brewster angle,
  where the TM coefficient is close to zero. Timing on the same CPU (Sionna on its LLVM CPU
  variant, 1e5 rays, after the first call): Propagon with PyTorch CPU took 0.41 / 0.99 / 6.3 s
  and Sionna 0.74 / 2.1 / 3.5 s on the three scenes, so Sionna is still faster on the
  5760-triangle scene; closing that gap is part of the next releases.
- Example 30, `tests/test_rtcore.py`.

## 2.3.0 - Generative channel models (3.0, module 3)
- New `propagon.ai.generative` (NumPy only): `ConditionalDiffusion`, a conditional denoising
  diffusion model (DDPM, cosine schedule) with an MLP noise predictor, Adam training, sampling
  and JSON save/load; `ks_distance`.
- Bundled models in `data/genchan_statistics.json` and `data/genchan_link.json`, trained on
  the TR 38.901 generator (`tools/train_generative.py`): `statistics_model` (serving-link
  coupling loss, geometry and five spreads of a Sec. 7.8 calibration drop given scenario and
  carrier) and `link_model` (path loss with shadowing and spreads given scenario, carrier,
  distance, UT height and state). Trained without 6, 30 and 70 GHz; `validate_statistics`
  checks those carriers against the generator (KS 0.02-0.09) and the 3GPP calibration curves.
- `statistics_training_data`, `link_training_data`; example 29; `tests/test_ai_generative.py`.

## 2.2.0 - Differentiable channel (3.0, module 2)
- New `propagon.ai.diff` (exported from `propagon.ai`, needs the `torch` extra): `DiffChannel`
  recomputes the ray tracer's line-of-sight and reflected paths in PyTorch, differentiable with
  respect to positions, permittivity and conductivity per material, array geometry and TR 38.901
  sector bearing and downtilt. Matches the ray tracer to about 1e-16 and passes
  `torch.autograd.gradcheck`.
- `locate`: receiver position from a measured channel (delay-profile loss, grid search, smoothed
  coarse-to-fine descent from several starts; about 16 cm from 6-8 m starts in the test city).
  `calibrate_materials`: eps_r and sigma from measured channels. Helpers `fresnel`,
  `permittivity`, `element_3gpp`, `delay_profile`.
- Example 28.
- Fix: `Paths.to_channel` (ray tracer, hybrid model) left out the carrier phase exp(-j 2 pi fc
  tau) of each path, so paths in the same delay tap added without interfering and narrowband
  fading of ray-traced channels was missing. The coefficients now carry it; their narrowband
  sum equals `Paths.gain_db(coherent=True)`. Path powers, delay spreads and coverage maps (power
  sums) are unchanged.
- Tracks: `Track.random_walk` (random-direction mobility in legs of `leg_time` seconds, turn
  angle uniform in `[-max_turn, max_turn]`, speed fixed or drawn per leg, optional rectangular
  area with reflection at the edges) and `Track.random_waypoint` (straight legs to uniformly drawn
  waypoints with a speed per leg and optional pauses). Both take `rng` for reproducible walks.
  Tests in `tests/test_tracks_layouts.py`.

## 2.1.1 - Calibration angle spreads per TR 25.996, release version check
- `run_calibration` computes ASD/ASA/ZSD/ZSA with the TR 25.996 Annex A angle spread, as
  TR 38.901 Table 7.8-2 (metric 3) specifies for the full calibration, via the new
  `metrics.angle_spread_25996` (exact minimum over wrap points, bounded at about 104 deg). The
  Annex A.1 circular standard deviation used before is unbounded and put the 95th-percentile ASA
  about 10 deg above the 3GPP curves (UMa 7 GHz: 97 to 86 deg, 3GPP 89; SMa: 91 to 82 deg,
  3GPP 81). Channel generation is unchanged.
- The publish workflow stops when the release tag, `pyproject.toml` and `propagon.__version__`
  differ. The v2.0.0 GitHub release pointed at a 1.13.0 commit, so 2.0.0 never reached PyPI
  (the upload was 1.13.0).

## 2.1.0 - AI/ML datasets (3.0, module 1)
- New `propagon.ai`: dataset generators for the three use cases of 3GPP TR 38.843 V19.0.0 with
  its evaluation assumptions. `csi_dataset` (Table 6.2.1-1: UMa ISD 200 m, 2 GHz, 32/16 gNB ports,
  4/2 UE antennas; compression with 80 % indoor UEs, prediction with CSI every 5 ms; channel per
  PRB, subband eigenvectors), `beam_dataset` (Table 6.3.1-1: 30 GHz, (4, 8, 2) gNB with 32/64 DFT
  beams, two-panel UE with 4/8 beams per panel; L1-RSRP of every beam pair, spatial or temporal
  with the Clause 6.3.1 trajectory options) and `positioning_dataset` (Table 6.4.1-1 and TR 38.857
  Table 6-1: InF-DH, 18 TRPs, CIRs with absolute time of arrival, FR1 or FR2).
- `Dataset` container (`save`/`load_dataset` as `.npz` with metadata, `split`, `subset`,
  `to_torch`), `trajectory` (options 1-3), `dft_beams`, `inf_trp_positions`.
- Metrics: `sgcs` and `beam_metrics` (Top-1, Top-K/1, average L1-RSRP difference).
- Command line: `propagon dataset csi|csi-prediction|beam|beam-temporal|positioning -n N --out F`.
- Example 27 (datasets and non-AI baselines), `tests/test_ai_datasets.py`.

## 2.0.1 - Statistical model: delay-spread calibration and FR3 indoor angles
- `TCSLModel(ds_calibration=True)` (new default): delays of each time-cluster parameter set are
  scaled so the median omnidirectional delay spread equals the one its paper reports for its own
  simulator. Closes the 2.0.0 gaps: InH 28 GHz LOS 7.0 to 10.2 ns (published 10.8), 140 GHz NLOS
  4.3 to 6.0 ns (6.7), UMi 73 GHz NLOS 33.2 to 39.2 ns (39). Powers and angles are unchanged;
  `ds_calibration=False` gives the 2.0.0 behaviour. New `tcsl.ds_calibration_factor`, data file
  `data/tcsl_ds_factor.json` and `tools/fit_tcsl_ds.py`.
- Indoor (InH) below 28 GHz: subpath angular offsets use the lobe RMS angular spreads measured at
  6.75 and 16.95 GHz (arXiv:2409.03013 Table I), interpolated in log-frequency.

## 2.0.0 - Tools and integrations (2.0, module 8): version 2.0 complete
- All eight 2.0 modules are done: 3D site maps, ray tracer, materials and terrain, coverage and
  site planning, hybrid channels, measurement calibration, measurement-based statistical model,
  and tools. No breaking changes: every 1.x name keeps its signature and meaning; the major
  number marks the completion of the 2.0 roadmap.
- New `propagon.config`: one-file setups in TOML, JSON or YAML (`load_config`, `validate`,
  `save_config`, `to_toml`, `run_config`) for the 3GPP, ray-tracing, hybrid, statistical (TCSL)
  and coverage models, with scenes from a city grid, GeoJSON, OSM or meshes, receiver lists or
  grids, and outputs (`json`, `csv`, `npz`, `ns3-qd`). Same file and seed, same results.
- New `propagon` command (also `python -m propagon`): `run setup.toml [--out DIR] [--format F]`,
  `check`, `example`, `version`.
- New `propagon.export`: `export_ns3_qd` writes the quasi-deterministic trace layout read by the
  ns-3 `QdChannelModel` (paraCfgCurrent.txt, NodesPosition.csv, TxiRxj.txt with delays, path
  gains, phases and departure/arrival angles per time step, both directions) from ray-traced,
  hybrid or statistical `Paths` (one or several time steps) or from 3GPP `Channel` drops;
  `read_ns3_qd` reads it back; `export_paths_csv` writes one row per path.
- Dependencies: `tomli` on Python 3.10 only (TOML is in the standard library from 3.11);
  optional `pyyaml` (`pip install propagon[yaml]`).
- Checks (`tests/test_tools.py`): TOML round trip, validation messages, reproducible runs, Q-D
  round trip against the path gains and swapped reverse angles, the Q-D sum of paths equals the
  3GPP channel coefficient, the command line, and a coverage setup.
- Example 26 (setup file, command line, ns-3 export).

## 1.15.0 - Measurement-based statistical model, blockage, rain and foliage (2.0, module 7)
- New `propagon.tcsl`: `TCSLModel("UMi"|"InH")`, a time-cluster / spatial-lobe statistical
  channel model built from published measurement campaigns. Outdoor street: step procedure and
  28/73 GHz parameters of arXiv:1510.03081 (uniform cluster and subpath counts, Poisson lobe
  counts, bandwidth-dependent intra-cluster delays, exponential cluster/subpath power decay,
  Laplacian AOA offsets). Indoor office: procedure and 28/140 GHz parameters of arXiv:2103.17127
  (Poisson clusters, composite subpath counts, exponential/lognormal inter-cluster delays,
  6 ns minimum cluster gap). Parameters with citations in `data/tcsl_params.json`.
- `ci_path_loss`: omnidirectional close-in (1 m) path loss with PLE and shadow fading measured at
  6.75, 16.95, 28, 73 and 142 GHz (UMi: arXiv:2410.17539 Table III; InH: arXiv:2405.01358 Table
  III), interpolated in log-frequency, held outside, `ExtrapolationWarning` below 6.75 GHz.
- 0.5-150 GHz: temporal/spatial parameters from the nearest measured band; `delay_scaling=
  "measured"` (default, Propagon extension) scales all delays so the omnidirectional delay spread
  follows the measured 6.75-142 GHz means; `"none"` reproduces the published sets. Optional P.676
  absorption (`atmosphere=True`), bandwidth up to 1 GHz.
- `TCSLChannel`: omni PDP, delay and angular spreads, power azimuth spectrum, directional PDPs with
  Gaussian-beam horns (`directional`, `directional_delay_spread`). `TCSLModel.paths()` returns a
  `Paths` object (kind 6 "statistical", exact LOS direction, optional XPR), so antenna arrays,
  MIMO channels, blockage and coverage tools apply.
- New `propagon.environment`: TR 38.901 Clause 7.6.4 blockage model A (`blockage_model_a`,
  self-blocking portrait/landscape regions and K non-self-blocking regions, Tables 7.6.4.1-1/-2/-3)
  and model B (`screen_loss`, `blockage_model_b` on any `Paths`, Table 7.6.4.2-5 human, vehicle,
  AGV, robot screens); ITU-R P.838-3 rain (`rain_coefficients`, `rain_loss`, 1-1000 GHz, any
  polarization and elevation); ITU-R P.833-10 foliage (`woodland_loss` eq. (1)-(2),
  `foliage_path_loss` eq. (3)-(4), `single_tree_loss` eq. (7), `tree_attenuation_60ghz` Table 11).
- Checks (`tests/test_tcsl.py`): simulated median omni delay spreads within 20 % of the values the
  parameter papers report for their own simulator (UMi 28 LOS/NLOS, 73 NLOS; InH 28 NLOS within
  10 %, 140 LOS within 25 %); CI path loss and interpolation; cluster voids; P.838-3 Table 5
  coefficients at 10, 28, 60 and 150 GHz; P.833 formulas; blockage ordering and geometry.
- Known gaps: InH 28 GHz LOS (7 vs 10.8 ns) and 140 GHz NLOS (4.3 vs 6.7 ns) median delay spreads
  are lower than published; Model A blockers are redrawn per call (no Step d consistency).
- Example 25 (statistical channels 6.75-140 GHz, blockage, rain, foliage).

## 1.14.0 - Measurement calibration (2.0, module 6)
- New `propagon.measurement`: `Measurement` (logged TX/RX positions, omnidirectional PDP as
  multipath components, path gain), `measurement_from_paths` (synthetic measurements with power
  noise and position errors), `pdp_loss` (delay alignment by strongest peak or cross-correlation,
  then peak matching with early paths weighted more, a peak-count term and a PDP-shape term).
- `calibrate_location(tracer, meas, which="rx"|"tx"|"both", d_max=)`: corrects GPS position
  errors by aligning simulated and measured PDPs with a coarse grid, a fine grid and a bounded
  Powell search, alternating TX and RX (after Ying et al. 2025, multi-stage location
  optimisation through PDP alignment).
- `calibrate_materials(tracer, measurements, materials, fit="eps"|"sigma"|"both")`: scales the
  permittivity and/or conductivity fits of scene materials (all frequency bands) to minimise the
  path-gain RMSE (optionally plus the PDP loss) over all measurements; bounded Powell in log space.
- `measurement.powell`: bounded Powell conjugate-direction search with golden-section line
  searches (no SciPy needed).
- Checks (`tests/test_measurement.py`): PDP loss zero for identical and time-shifted PDPs; Powell
  finds a quadratic's minimum and stops on the boundary; a 3.6 m receiver position error is
  corrected to below 0.3 m; a 2.5x concrete permittivity is recovered within 5 %.
- Example 24 (GPS errors and concrete permittivity on the Chicago block: errors of 1.7-4.5 m
  corrected to 0-0.7 m, permittivity scale 1.75 for a true 1.8).

## 1.13.0 - Hybrid channels (2.0, module 5)
- New `propagon.hybrid`: `HybridModel(scenario, n_random=, p0=, threshold_db=, no_path=)` and
  `hybrid_paths`, the map-based hybrid model of TR 38.901 V19.5.0 Clause 8.4. Ray-traced paths are
  the deterministic clusters (Step 3, paths within 25 dB of the strongest); the model adds Step 4
  (cross-correlated large-scale parameters of Table 7.5-6, LOS state from the ray tracer),
  Step 5 (random cluster delays with the deterministic-aware mean, eq. 8.4-1 to 8.4-3, removal of
  random clusters closer than tau_th to any deterministic one), Step 6 (virtual powers of random and
  deterministic clusters, eq. 8.4-4 to 8.4-9, scaled to the ray-traced power), Step 7 (random
  cluster angles around the power-weighted centre of the deterministic paths, eq. 8.4-10 to
  8.4-18), Step 8 (merge, 25 dB removal), Steps 9-12 (Table 7.5-3 ray offsets with the
  intra-cluster spreads for every cluster, XPR around the ray-traced XPR for deterministic
  clusters, random phases). The LOS path keeps its ray-traced field. The output is a `Paths`
  object (kind 5 = random-cluster ray), so `to_channel`, antenna arrays and coverage maps work.
- `no_path="3gpp"` (Propagon extension; Clause 8 sets such links to zero) fills links without a
  ray-traced path with a Clause 7.5 NLOS channel of the scenario, which removes the empty
  shadow regions of ray-traced maps.
- `coverage_map(method="hybrid", scenario=, hybrid=)`.
- Checks (`tests/test_hybrid.py`): with one NLOS ray-traced path the hybrid channel has the
  3GPP UMi median delay spread and azimuth arrival spread within 20 % (8 % and 6 % measured);
  ray-traced power of deterministic clusters kept and the LOS field exact; random delays keep
  the minimum gap tau_th; the Clause 7.5 fill has the scenario's median path loss.
- Example 23 (hybrid channels and coverage on the Chicago block).

## 1.12.0 - Coverage and site planning (2.0, module 4)
- New `propagon.coverage`: `Site` (position, power, sector antenna with TR 38.901 bearing and
  downtilt; `Site.tri_sector` with the Table 7.3-1 element), `coverage_map(sites, x, y, fc=,
  scene=, method=)` and `CoverageMap`: path gain with the transmit antenna, received power,
  best server, SINR (thermal noise -174 dBm/Hz + 10 log10 B + NF, every other site a full-load
  interferer), attenuated-Shannon spectral efficiency, LOS, delay spread and azimuth angular
  spread of arrival per site and of the serving site, coverage share for power and SINR
  targets, `summary()`.
- Two engines: `method="raytrace"` (the ray tracer; sectors at one position share a trace and
  each path is weighted with the antenna gain towards its departure direction) and
  `method="3gpp"` (TR 38.901 or any scenario's path-loss formulas, with LOS from the map by ray
  casting, or drawn from the LOS probability without a map). Site heights can follow the terrain
  (`heights="terrain"`).
- Site planning: `plan_sites(candidates, x, y, n_sites=, objective=)` greedy placement for
  coverage (submodular, within 1 - 1/e of the optimum), SINR coverage or mean spectral
  efficiency, with existing sites kept on; candidates from `roof_candidates(scene)` or
  `grid_candidates`.
- Fix: the ray tracer works on a scene without any triangles (free space).
- Checks (`tests/test_coverage.py`): free-space map equals Friis; the 3GPP engine equals the
  scenario formula plus the antenna pattern; two equal sites give 0 dB SINR at the midpoint;
  sector best server follows the azimuth; buildings masked and map LOS used; greedy plan
  monotone and picks the central site first.
- Example 22 (coverage and rooftop planning around 1130 S Michigan Ave).

## 1.11.0 - Material library and terrain (2.0, module 3)
- ITU-R P.2040-4 (09/2025) Table 3 material library: all 38 rows (19 classes, several frequency
  bands each, 1 MHz to 450 GHz) extracted from the ITU document by
  `tools/extract_p2040_materials.py` into `data/p2040_materials.json`; names `itu-concrete`,
  `itu-brick`, `itu-glass`, `itu-wood`, `itu-metal`, `itu-plasterboard`, grounds and more
  (`pg.itu_materials()`). The band that contains the frequency is used; outside every band the
  nearest one with a warning. The TR 38.901 Table 7.6.8-1 classes keep their names.
- Slabs and layered walls: `pg.slab_coefficients(layers, fc, cos_i)` gives TE/TM reflection and
  transmission of any stack of layers with the characteristic (ABCD) matrix of P.2040 Sec. 2.2.2
  (multiple internal reflections, oblique incidence); `pg.layered_material(name, layers)` defines
  e.g. double glazing. `Material.transmission_loss_db` uses it (TE/TM averaged off normal).
  Default thicknesses for the P.2040 classes (glass 10 mm, plasterboard 12.5 mm, brick and
  concrete 0.2 m, ...) are Propagon's typical values; P.2040 gives none.
- `RayTracer(wall_model="slab")`: wall reflections from the finite slab (thin glass and boards
  reflect with the thickness resonance) instead of a half-space.
- New `propagon.terrain`: `fetch_dem(south, west, north, east)` reads the Copernicus DEM GLO-30
  or GLO-90 for any place on Earth from AWS Open Data (cloud-optimized GeoTIFF, only the blocks
  needed, cached; built-in GeoTIFF reader, no GDAL); `remove_objects_m=` strips buildings and
  trees from the surface model; `Terrain` (height, profile, mesh, `add_to(scene)`),
  `read_geotiff` for local DEM files. Buildings from `from_osm`/`from_geojson(terrain=)` stand on
  the terrain, `Scene.los_map` and `RayTracer.coverage` follow it, and the ray tracer reflects
  and blocks on the terrain mesh instead of the flat ground.
- `terrain.bullington_loss_db` and `terrain_loss_map`: terrain diffraction of ITU-R P.526-16
  Sec. 4.5.1 (Bullington, eqs. 49-57, effective Earth radius).
- Checks: P.2040 half-space limit equals the Fresnel coefficients; one slab equals the
  closed-form formula; a lossless slab conserves energy; GeoTIFF reader identical to tifffile
  on a Copernicus tile; Bullington single edge equals the knife edge.
- Example 21 (materials, double glazing, Twin Peaks terrain in San Francisco).

## 1.10.0 - Ray tracer (2.0, module 2)
- New `propagon.raytrace`: `RayTracer(scene, max_depth=, diffraction=, scattering=,
  penetration=, roughness=)` and `Paths`. Deterministic paths of TR 38.901 Clause 8
  (map-based hybrid model, Steps 2-3): line of sight; specular reflections on walls, roofs,
  meshes and the ground up to 3 bounces (exact image method; candidate sequences from all
  faces for one bounce, a shoot-and-bounce launch plus every wall-ground pair for more);
  single edge diffraction on building corners and roof edges with the UTD of Kouyoumjian and
  Pathak, lossy wedges after Luebbers; diffuse scattering from wall tiles (Lambertian
  effective-roughness model of Degli-Esposti et al. 2007, specular power reduced by 1 - S^2);
  penetration through walls (ITU-R P.2040 slabs); Rayleigh roughness factor for specular
  reflections.
- Full-polarimetric 2 x 2 transfer matrices in the (theta, phi) bases of TR 38.901 (LOS gives
  diag(1, -1)); `Paths.to_channel` applies any `AntennaArray` (patterns, array phases, port
  weights) and returns `Channel` objects for frequency and impulse responses.
- `RayTracer.coverage` path-gain, LOS, path-count and delay-spread maps; `Paths.gain_db`
  (incoherent or coherent), `delay_spread`, `los`, `summary`.
- Blockage tests run on the selected backend (NumPy, PyTorch CUDA/MPS/CPU, CuPy).
- Checks (`tests/test_raytrace.py`): free space exact; two-ray ground within 0.5 dB of the
  Fresnel formula; wall reflection equal to the TE Fresnel coefficient; UTD half-plane equal to
  the Fresnel-Kirchhoff knife edge within 0.001 dB for nu from -0.6 to 3 and half the field on
  the shadow boundary; scattering reciprocal; PyTorch and NumPy blockage identical.
- Example 20 (ray tracing around 1130 S Michigan Ave, Chicago).

## 1.9.0 - Satellites, meshes, analysis and calibrations (QuaDRiGa parity, milestone 7 of 7)
- New `propagon.orbit`: `Constellation` of Keplerian orbits around a rotating spherical
  Earth with first-order J2 secular drift (node, perigee, mean anomaly; Vallado Sec. 9.6,
  as in ITU-R S.1503) or station keeping; constructors `custom`, `gso` (equally spaced
  geostationary), `walker_delta` (i: T/P/F) and `from_tle` (two-line elements, mean elements);
  UTC epochs and times (GMST, IAU 1982); `eci`, `ecef` (with velocities), `ground_track`,
  `ue_perspective` (ENU positions, elevation, azimuth, range, radial velocity, visibility),
  `serving`, `tracks` (one `Track` per satellite in the user's local frame for
  `Transmitter(track=)`, Earth-fixed or nadir pointing), `orbit_period`, `satellite_from_ue`.
  Reproduces the Vallado SGP4 test satellite 00005 at epoch to 6 km.
- New `propagon.ntn_calibration`: TR 38.821 Sec. 6.1.1 single-satellite DL calibration (19-beam
  UV-plane layout with 2 or 4 wrap-around tiers, Bessel aperture beams of satellite parameter
  sets 1/2, VSAT and handheld terminals, frequency reuse 1/3 and 2+polarization, gaseous
  absorption). All 30 cases of Table 6.1.1.1-9; medians of coupling loss, SIR and SINR within
  0.3 dB of Table 6.1.1.2-1 (set-up and results extracted from V16.2.0 by
  `tools/extract_38821_calibration.py`).
- New `propagon.calibration_36873`: TR 36.873 Sec. 8.2 phase-1 (coupling loss, geometry, LOS ZOD;
  K=M=1 and K=M=10) and phase-2 calibration (wideband SINR from port-0 RSRP with fast fading,
  ZSD, ZSA, largest/smallest eigenvalue per PRB and their ratio, coupling loss; 2x2 co-polarized
  and 10-element X-pol arrays) against the R1-143469 company curves
  (`tools/extract_36873_calibration.py`). Phase 1 matches within about 1 dB; in phase 2 the
  X-pol (K=M=10) eigenvalues and coupling loss are about 3 dB below the 3GPP median.
- New `propagon.mesh`: `intersect` (all crossings, first/last points, triangles, fractions),
  `penetration_loss` (material slabs per crossing or dB per metre inside objects),
  `diffraction_loss` (Fresnel-zone ray bundle with Huygens-Fresnel weights: reproduces the
  ITU-R P.526 knife edge, any screen shape; optional transmission), `knife_edge_loss_db`,
  `icosphere`, `subdivide`, `reduce_to_rays`, `weld`, `split_objects`, `shift`, `read_stl`;
  `from_mesh` reads STL.
- Materials: `thickness`, `permeability` and `transmission_loss_db` (ITU-R P.2040 slab).
- New `propagon.analysis`: `acdf`, `log2dfit`, `regression` (mean and sigma models),
  `calc_xpr` (linear/circular XPR, CPR), `angular_spreads_sphere` (with bank angle),
  `pack_sphere`, `estimate_angles` (path angles from coefficients by beam scanning, mirror
  ambiguity of planar arrays resolved by element gain), `phase_center`, `slerp`,
  `xcorrcoeff`, `check_los`, `los_channels`.
- `SoS.save` / `SoS.load`, `SoS.remove_bias`, `SoS.reinit_phases`.
- Example 19, tests (`tests/test_p7_satellites_meshes.py`), parity checklist: 217 present,
  42 partial, 20 missing (85.3 %).

## 1.8.0 - Link-level models and scenario library (QuaDRiGa parity, milestone 6 of 7)
- New `propagon.cdl`: TR 38.901 Clause 7.7 CDL-A..E and TDL-A..E (tables extracted from
  V19.5.0 by `tools/extract_38901_cdl_tables.py`), delay scaling (7.7.3, Table 7.7.3-1
  names and the Table 7.7.3-2 scenario values), K-factor change with DS re-normalisation
  (7.7.6), angle translation and scaling (7.7.5.1 with the Annex A.3-A.5 spread, mean and
  scale factor; reproduces Table 7.7.5.1-1; LOS-preserving eq. 7.7-6), brick-wall delay
  windows, ray generation with random coupling and XPR, MIMO coefficients for any
  `AntennaArray`/`PatternArray` with Doppler, dual mobility and moving scatterers
  (7.6.10), and spatial filtering of a CDL into a directional TDL (7.7.4; isotropic,
  rectangular, sector or any callable filter).
- `TDL.channel`: Jakes fading per tap and antenna pair, Ricean first tap of TDL-D/E with
  a specular component at 0.7 f_D, Kronecker antenna correlation; the LTE EPA/EVA/ETU
  profiles of TS 36.104 Annex B.2 and its B.5 correlation matrices
  (`correlation_36104`, `lte_correlation("low" | "medium" | "high")`).
- V2X CDLs of TR 37.885 Sec. 6.2.3.1 (`CDL.from_3gpp("V2X-Urban-LOS")` and four more).
- Scenarios: TR 36.873 `3D-UMa` / `3D-UMi` (LOS/NLOS/O2I, ITU macro NLOS path loss with
  street width and building height, 36.873 ZSD/ZOD-offset and C_phi/C_theta tables, O2I
  20 dB + 0.5 d_in with d_in ~ U(0, 25 m)); TR 37.885 `V2X-Urban` / `V2X-Highway`
  (LOS / NLOS / NLOSv with the vehicle blockage loss, dual mobility); measured industrial
  halls `Jaeckel2019_Industrial` (2-6 GHz, Jaeckel et al. VTC2019-Fall, arXiv:1906.12145).
  Tables are extracted from the 3GPP Word files and the paper by
  `tools/extract_v2x_3d_tables.py` and `tools/build_industrial_tables.py`.
- Simulation hooks used by these scenarios: per-link LOS sub-states with their own
  table and extra loss (`los_substate`), scenario-specific O2I loss and indoor distance.
- Antennas: `arrayant.generate("vehicular", option=1 | 2, location=...)`, the vehicle
  antennas of TR 37.885 Sec. 6.1.4 (option 1 parametric patterns; option 2 bumper and
  rooftop patterns with self-blockage from Tables 6.1.4-10/11, combined with the summing
  method).
- Example 18, tests (`tests/test_cdl.py`, `tests/test_scenarios_36873_37885.py`).

## 1.7.0 - Tracks, layouts and channel tools (QuaDRiGa parity, milestone 5 of 7)
- Tracks: `Track.circular` (closed tracks, arcs), `Track.street` (street grid with turns
  and curve radius), `set_speed`, `set_movement_profile` (variable speed and stops),
  `at_times`, `at_distances`, `calc_orientation` (heading and slope plus roll/pitch/yaw
  offsets), `copy`, `checksum`, `par`.
- Track segments with scenario changes: `add_segment(at, scenario, state)`,
  `set_scenario` (random scenario sequence), `split_segments`, `correct_overlap`,
  `get_subtrack`. `Simulation.run` honours them: each segment uses its own scenario
  (own random fields) and LOS/NLOS state, cross-faded over `overlap` of the next segment;
  `Channel.segments` lists the scenario of every segment.
- Channel tools: `interpolate` (positions or times, linear or cubic phase; times are mapped
  to distances so stops hold the channel), `quantize_delays` (two-tap fractional delays,
  merged taps, `max_taps`), `split_rx`, `split_tx`, `split_snapshots`, `swap_tx_rx`,
  `combine_channels`, `copy`, `Channel.load` (partial), `frequency_response(carriers=)`,
  `Channel.version` and `Channel.name`.
- New `propagon.network.Layout`: hexagonal/regular/regular6/indoor/random generators with
  sectors, `randomize_rx`, per-link scenarios, `set_pairing("all" | "power")`,
  `power_map` (quick, sf, detailed), `get_channels`, WGS84 reference coordinate, KML
  import/export (`to_kml`, `from_kml`: transmitters, receiver tracks, segment
  placemarks with scenarios).
- Example 17, tests (`tests/test_tracks_layouts.py`), parity checklist: 155 present,
  49 partial, 75 missing (64.3 %).

## 1.6.0 - Antenna toolbox (QuaDRiGa parity, milestone 4 of 7)
- New `propagon.arrayant` with `PatternArray`: complex theta/phi field patterns on an
  elevation x azimuth grid (shared or per element), element positions anywhere in 3-D,
  a complex element-to-port coupling matrix, linear or SLERP interpolation. Works as
  `Transmitter(array=)` / `Receiver(array=)` like the analytic `AntennaArray`
  (sampled analytic arrays give the same channel to 1e-5).
- 19 generators (`arrayant.generate`): omni, short and half-wave dipoles, patch, custom
  (half-power widths and rear gain), parametric, multi (stacked elements with electrical
  tilt), 3gpp-macro (TR 36.814 Table A.2.1.1-2), 3gpp-3d (TR 36.873 with the six
  polarization/K options), 3gpp-mmw (TR 38.901 multi-panel), parabolic (circular aperture,
  V/H/LHCP/RHCP/dual), xpol, LHCP/RHCP/dual circular crossed dipoles, ula2/4/8.
- Operations: `rotate` (pattern and polarization, pattern only, polarization only),
  `combine` (virtual port patterns), `append`, `sub_array`, `copy_element`, `set_grid`,
  `normalize_gain`, `gain_dbi`, `directivity_dbi`, `beamwidth`, `import_pattern` for
  measured patterns, `from_array` for analytic arrays.
- QDANT XML antenna files: `read_qdant` / `write_qdant` (several arrays per file, layout,
  coupling, namespaces with or without prefix).
- Example 16, tests (`tests/test_arrayant.py`), parity checklist: 118 present, 57 partial,
  104 missing (52.5 %).

## 1.5.0 - Polarization, ground reflection and multi-frequency (QuaDRiGa parity, milestone 3 of 7)
- Explicit ground reflection, TR 38.901 Sec. 7.6.8 (`Simulation(ground_reflection=)`): an
  extra path from the mirror image of the receiver in flat ground, with the Fresnel
  coefficients for parallel and perpendicular polarization (eqs. 7.6-38/39), the complex
  permittivity of eq. 7.6-40 from a material name (ITU-R P.2040 very-dry, medium-dry or wet
  ground), a `Material` or a complex number, and `"random"` for a spatially consistent
  choice of ground type. Its power is part of the LOS share (scaled by d3D/dGR) and its
  index, angles and permittivity are in `path_info`. Tables can switch it on
  (`GR_enabled`, `GR_epsilon`).
- New utility scenario `TwoRayGR` (free-space LOS path plus the ground reflection).
- Geometric polarization (`polarization="geometric"`, after Jaeckel et al., IEEE TAP 2012):
  every ray gets a complete, power-preserving Jones matrix: a rotation by
  arccot(sqrt(XPR)) for the linear cross-polarization, a per-cluster elliptic phase
  arccot(sqrt(XPR_cluster)) and one random phase, with XPRs drawn around a per-link value
  from the table's mu/sigma_XPR. Exposed as `ClusterSet.jones`. The 3GPP random-phase model
  stays the default.
- Multi-frequency simulations with the alternative channel generation method of TR 38.901
  Sec. 7.6.5.1 (`run_multifrequency(..., method="alternative", anchor_fc=)` or
  `Simulation(anchor_fc=)`): nominal delays and angles from the spreads at the anchor
  frequency (Steps 5'-7'), identical at every carrier; cluster powers follow the spreads at
  each frequency (eqs. 7.6.30a-m); per-cluster shadowing, ray coupling, XPR and phases are
  drawn per frequency. Equations read from the 3GPP Word file (V19.5.0).
- Example 15, tests (`tests/test_polarization_gr.py`), parity checklist: 92 present,
  65 partial, 122 missing (44.6 %).

## 1.4.0 - Spatial consistency and path generation (QuaDRiGa parity, milestone 2 of 7)
- New `propagon.sos`: sum-of-sinusoids generators `SoS` with exponential, Gaussian and
  combined Gaussian/exponential ACFs (or any user ACF) in 1, 2 or 3 dimensions, selectable
  number of sinusoids, stratified spectral sampling (one realisation follows the target ACF
  within a few percent), normal, uniform and integer variates, `map`, `acf_approx`,
  `acf_estimate`; `DualSoS` for reciprocal two-position (device-to-device) fields;
  `rand`, `randn`, `randi`.
- `Simulation(autocorrelation=, n_sinusoids=, sos_dims=)` selects the generator for all
  spatially consistent variables (default unchanged: exponential, 512 sinusoids, 2-D).
- Small-scale spatial consistency, TR 38.901 Sec. 7.6.3.1 (`ssf_consistency=True`): cluster
  delays, shadowing, angle offsets and signs, ray coupling, XPR and initial phases are drawn
  from spatially consistent fields with the correlation distances of Table 7.6.3.1-2 (or
  the table's `SC_lambda`); each variable stays with its cluster when delays are sorted.
- Absolute time of arrival, TR 38.901 Sec. 7.6.9 (`absolute_toa=True`), Table 7.6.9-1,
  spatially consistent, bounded by the hall size in InF. Tables extracted from the 3GPP Word
  file (`tools/extract_38901_sc_tables.py`, `data/tr38901_sc.json`).
- Sub-path methods (`subpath_method=` or the table's `SubpathMethod`): `legacy`,
  `laplacian` (widened offsets with centre-weighted ray powers) and `wideband` (TR 38.901
  Sec. 7.6.2.2: per-ray offsets and delays, unequal ray powers, ray count of eq. 7.6-8 from
  `bandwidth` and the BS array size). Any `NumSubPaths`, not only 20.
- Multi-bounce drifting (`drifting="multi"`): first- and last-bounce scatterers that keep
  both departure and arrival directions, shortest connecting segment, single-bounce
  fallback; `scatterer_min_distance`.
- New `propagon.builder`: `add_paths` (combine the paths of several channels of one link),
  `scatterer_channel` (channels from given scatterer positions, single or double bounce,
  with drifting: semi-deterministic clusters), `channel_lsps` (LSPs from paths) and
  `lsp_map` (large-scale parameter maps). `large_scale(..., force_state=)`.
- Fix: 3GPP baseline mode with `absolute_delays=False` keeps the delays fixed (they
  drifted with the LOS distance).

## 1.3.0 - Parameter tables (QuaDRiGa parity, milestone 1 of 7)
- New `propagon.params`: `ScenarioParameters`, a flat parameter table for one propagation
  condition with the generic LSP model (median and spread of DS, KF, SF, ASD, ASA, ZSD, ZSA,
  XPR depending on frequency, 2-D distance, BS height and elevation; ZSD distance law and
  floor), 8 decorrelation distances, 28 cross-correlations, cluster parameters and feature
  switches. Read/write the `key = value % comment` text format (`read_conf`, `parse_conf`,
  `write_conf`, so existing QuaDRiGa-style `.conf` files load) and JSON (`to_json`,
  `from_json`, `load`).
- New `propagon.pathloss`: generic path-loss families `logdist`, `logdist_simple`,
  `constant`, `dual_slope`, `triple_slope` (per-region SF), `nlos` (covers the 38.901 /
  36.873 NLOS formulas) and `satellite` (elevation term + ITU-R P.676 zenith absorption).
- New `GenericScenario`: runs the full pipeline from LOS/NLOS/O2I tables with a chosen LOS
  probability law. `get_scenario` / `Simulation` accept tables, `.json`/`.conf` paths and
  bundled names. Bundled tables: TR 38.901 UMa, UMi, Indoor office (LOS/NLOS/O2I, Rel-18
  values; `tools/build_generic_tables.py`) and the utility sets `Freespace`, `LOSonly`,
  `Null`. The bundled 38.901 tables reproduce the built-in calibration statistics
  (`run_calibration(..., scenario_object=)`).
- New `Simulation` settings: `use_3gpp_baseline` (fixed angles/delays/LSPs per segment,
  Doppler phase rotation only, plane waves), `absolute_delays=False` (LOS delay at 0 s),
  `random_initial_phase=False`, `sample_density` with `samples_per_meter` and
  `set_speed(speed_kmh, sampling_rate_s)`, `checksum()`, `run_many(progress=True)`.
- `Track.distances`, `Track.length`, `Track.resample(samples_per_meter)`.
- LOS-only links (K = inf) are handled exactly.
- `docs/quadriga-parity.md`: item-by-item QuaDRiGa v2.8.1 parity checklist.

## 1.2.0 - Whole-Earth site maps
- `fetch_osm_bbox(south, west, north, east)`: OpenStreetMap buildings for any lat/lon box,
  cut into tiles on a fixed global grid (`osm_tiles`) that are downloaded once and cached
  on disk (`~/.cache/propagon/osm`), so large or overlapping areas load offline later.
- `fetch_overture(...)`: Overture Maps buildings (worldwide, lidar heights where available)
  read straight from the public GeoParquet release with HTTP range requests; a cached
  row-group index makes later boxes download only what they need (needs `pyarrow`,
  `shapely`).
- `from_geojson`: scenes from GeoJSON footprints (Overture exports and city open data:
  `height`, `num_floors`, `min_height`, `min_floor`, facade material, MultiPolygons),
  with `center=` / `radius_m=` cropping.
- `from_osm` accepts a list of files or tiles and drops duplicates.
- `ATTRIBUTION`: the credit lines to show with OpenStreetMap and Overture data.
- Test data: Overture buildings around 1130 S Michigan Ave, Chicago.

## 1.1.0 - 3D site maps (first module of 2.0)
- New `propagon.scene`: `Scene` of triangles grouped in blocks with bounding boxes;
  `Building` (extruded footprint, ear-clipped roof); `from_osm` (OSM XML or Overpass JSON,
  `.bz2`/`.gz`, height/levels/min_height tags, building parts, multipolygons, materials),
  `fetch_osm` (Overpass download with cache), `from_mesh` (OBJ, ASCII/binary PLY, Y-up
  conversion), `city_grid`, `to_obj`, local ENU projection.
- Vectorised ray casting (`cast`: bounding-box pre-filter + Moller-Trumbore), `is_los`,
  `los_map`, `inside`, `depth_inside`.
- New `propagon.materials`: TR 38.901 Table 7.6.8-1 materials with frequency-range warnings,
  `register_material`.
- `Simulation(scene=)`: outdoor links take the LOS state from the map; receivers inside a
  mapped building become O2I users with the indoor distance to the nearest wall.

## 1.0.0 - GPU backends and PyPI packaging
- New `propagon.backend`: `set_backend("numpy" | "torch" | "cupy", device=, precision=)`,
  `use_backend()` context manager, `get_backend()`, `available_backends()`. The
  frequency-domain stages (`Channel.frequency_response`, `Channel.impulse_response`,
  `ISACChannel.frequency_response` and `range_doppler`) run on the selected backend;
  `as_numpy=False` keeps results on the device.
- The frequency-response contraction is now a chunked batched matrix product: about 6x
  faster on NumPy (CPU) than the previous `einsum`, with bounded memory (`max_elements`).
- `batch_frequency_response(channels, ...)` computes many links in one call.
- Single precision (`precision="single"`) forms phases in double precision, keeping the
  result within 1e-6 of double precision.
- Packaging for PyPI: SPDX license metadata, extras `torch`, `cupy`, `test`, `dev`,
  `py.typed`, project URLs; GitHub Actions for tests (Linux, macOS, Windows, Python
  3.10-3.13, PyTorch backend, build check) and trusted publishing on release.
- Public API declared stable under semantic versioning (see README).

## 0.9.0 - Integrated sensing and communication (TR 38.901 Clause 7.9)
- New `propagon.isac`: `ISACSimulation`, `SensingNode` (TRP or UE), `SensingTarget` (human,
  child, UAV, vehicle and AGV with RCS models 1 and 2, one or five scattering points),
  `Wall` (type-2 environment object) and `ISACChannel` (target and background paths with
  absolute delay and Doppler, `range_doppler()`).
- Target channels per Sec. 7.9.4.1 (ray coupling options 1 and 2, RCS, target XPR, reciprocal
  monostatic channels), background channels per Sec. 7.9.4.2 (bistatic reference link or three
  monostatic reference points), TR 38.858 Annex A.3 TRP-TRP and UE-UE links, wall reflections
  and LOS blocking, mobile scatterers.
- Tables extracted from the spec docx (`tools/extract_isac_tables.py`); ISAC calibration
  against R1-2509126 (`propagon.isac_calibration`, `tools/extract_isac_calibration.py`).
- UMa/UMi path loss: optional `h_bp` (UT height used in the breakpoint distance only).
- InF-SH/DH LOS probability: a "BS" below the clutter height uses the low-BS formula.

## 0.8.0 - Non-terrestrial networks (TR 38.811)
- New scenarios `NTN-DenseUrban`, `NTN-Urban`, `NTN-Suburban`, `NTN-Rural` and `NTN-HAPS-*`
  (`propagon.NTN`): elevation-dependent LOS probability, clutter loss, shadow fading and
  fast-fading tables for the S and Ka bands, extracted from the 3GPP Word file by
  `tools/extract_38811_tables.py`.
- Slant-path gaseous absorption (`zenith_attenuation_db`, P.676 Annex 1 through the P.835
  reference atmosphere), ionospheric and tropospheric scintillation, P.2109 building entry loss.
- `propagon.ntn`: Bessel satellite antenna, `satellite_position`, `satellite_transmitter`,
  `satellite_pass` (circular orbits with geometric Doppler), Faraday rotation
  (`Simulation(faraday_rotation=)`), NTN-TDL and NTN-CDL link-level models.
- C_phi / C_theta now include all entries of TR 38.901 V19 Tables 7.5-2 and 7.5-4 (6, 7, 14 and
  16 clusters) and the 2-4 cluster values of TR 38.811.
- Segment cross-fades keep the LOS path coherent, removing a power bump of up to 3 dB at the
  overlaps of two LOS segments.

## 0.7.0 - TR 38.901 Release 19 (FR3, 7-24 GHz)
- Tables from TR 38.901 V19.5.0. UMa and UMi-Street Canyon use the Rel-19 LSP tables by
  default (`release=18` keeps the previous ones); IRR-glass loss updated.
- New scenario `SMa` (suburban macro) with vegetation-dependent LOS probability, low-loss A
  O2I model, residential/commercial indoor distances and car penetration loss
  (`Receiver(o2i_model=, building=, in_car=)`).
- New: number-of-clusters variability (`n_clusters="random"`), polarization power
  variability (`polarization_variability=True`), 3GPP near-field scatterer distances
  (`near_field="3gpp"`), stochastic SNS at the BS (`StochasticSNS`), hand-grip SNS at the UT
  (`grip_attenuation_db`, `Receiver(element_loss_db=)`), handheld element pattern.
- Frequency-range warnings for RMa (LSPs to 7 GHz, path loss to 30 GHz) and SMa (24 / 37 GHz).
- Calibration against the Rel-19 campaign (R1-2506406): `run_calibration(..., release=19)`,
  SMa layouts, bundled reference curves and `tools/extract_r19_calibration.py`.

## 0.6.0
- `spherical_waves=True` now also uses exact distances from every TX element to the
  first-bounce scatterer of each ray (before: plane waves at the TX for scattered rays), so
  large BS arrays are modelled correctly in the near field.
- New: `propagon.Visibility(fraction, corr_length, transition)` for spatial
  non-stationarity: every cluster is seen by a smooth, contiguous part of the TX array.
  Opt-in via `Simulation(..., visibility=...)`; parameters are user inputs.
- New: `rayleigh_distance(array_or_ris, fc)` and `xlmimo.array_power_profile`.

## 0.5.0
- New: reconfigurable intelligent surfaces, `propagon.RIS`. Element-wise cascaded channel with
  exact spherical distances (near and far field), unit-cell model of Tang et al. (IEEE TWC
  2021), cos^q cell pattern, reflection amplitude, phase profiles `focus` (near-field
  focusing), `steer` (far-field anomalous reflection), `specular`, and phase quantisation.
- New: `Simulation.run_ris(tx, rx, ris)` adds one path per surface to the direct channel,
  with the TX/RX antenna patterns, polarisation and array phases, and gaseous absorption.
- `ris_power_far_field` gives the closed-form far-field beamforming gain for checks.

## 0.4.0
- New: gaseous absorption from Recommendation ITU-R P.676-12 Annex 1 (line-by-line oxygen and
  water vapour, 1-1000 GHz), in `propagon.absorption` and exported as
  `specific_attenuation` and `gaseous_loss_db`. Matches an independent implementation to 1e-6.
- New: `Simulation(..., atmosphere="standard")` absorbs every path over its own length, so
  long echoes lose more than the direct path. Pass a dict for other weather or `None` to
  switch it off.
- Carriers up to 1 THz. Above 100 GHz the spread tables are held at 100 GHz, path loss keeps
  its frequency term and an `ExtrapolationWarning` is raised.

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
