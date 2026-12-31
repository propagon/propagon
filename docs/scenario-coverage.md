# Scenario coverage

A dataset for every scenario of every channel model in Propagon: `propagon.multimodal.make_dataset(id)`.
98 scenarios. Written by `python tools/build_coverage.py`; run it after adding a model.

METIS is missing: its parameter tables (deliverable D1.4) are no longer published.

| Scenario | What | Source | Kind | Carrier | Data |
|---|---|---|---|---|---|
| `38.901/UMa` | Urban macro | 3GPP TR 38.901 V19 | stochastic | 3.5 GHz | channels |
| `38.901/UMi` | Urban micro, street canyon | 3GPP TR 38.901 V19 | stochastic | 28 GHz | channels |
| `38.901/RMa` | Rural macro | 3GPP TR 38.901 V19 | stochastic | 0.7 GHz | channels |
| `38.901/SMa` | Suburban macro | 3GPP TR 38.901 V19 | stochastic | 7 GHz | channels |
| `38.901/InH-Office-Mixed` | Indoor office, mixed | 3GPP TR 38.901 V19 | stochastic | 28 GHz | channels |
| `38.901/InH-Office-Open` | Indoor office, open | 3GPP TR 38.901 V19 | stochastic | 28 GHz | channels |
| `38.901/InF-SL` | Factory, sparse clutter, low BS | 3GPP TR 38.901 V19 | stochastic | 3.5 GHz | channels |
| `38.901/InF-DL` | Factory, dense clutter, low BS | 3GPP TR 38.901 V19 | stochastic | 3.5 GHz | channels |
| `38.901/InF-SH` | Factory, sparse clutter, high BS | 3GPP TR 38.901 V19 | stochastic | 3.5 GHz | channels |
| `38.901/InF-DH` | Factory, dense clutter, high BS | 3GPP TR 38.901 V19 | stochastic | 3.5 GHz | channels |
| `38.901/InF-HH` | Factory, both ends high | 3GPP TR 38.901 V19 | stochastic | 3.5 GHz | channels |
| `38.901/SMa-SparseVegetation` | Suburban macro, sparse vegetation | 3GPP TR 38.901 V19 | stochastic | 7 GHz | channels |
| `38.901/SMa-DenseVegetation` | Suburban macro, dense vegetation | 3GPP TR 38.901 V19 | stochastic | 7 GHz | channels |
| `38.901/UMa-near-field` | Urban macro with spherical waves (Rel-19 near field) | 3GPP TR 38.901 V19 | stochastic | 7 GHz | channels |
| `38.901/CDL-A` | Clustered delay line A | 3GPP TR 38.901 V19 | link-level | 3.5 GHz | channels |
| `38.901/TDL-A` | Tapped delay line A | 3GPP TR 38.901 V19 | link-level | 3.5 GHz | channels |
| `38.901/CDL-B` | Clustered delay line B | 3GPP TR 38.901 V19 | link-level | 3.5 GHz | channels |
| `38.901/TDL-B` | Tapped delay line B | 3GPP TR 38.901 V19 | link-level | 3.5 GHz | channels |
| `38.901/CDL-C` | Clustered delay line C | 3GPP TR 38.901 V19 | link-level | 3.5 GHz | channels |
| `38.901/TDL-C` | Tapped delay line C | 3GPP TR 38.901 V19 | link-level | 3.5 GHz | channels |
| `38.901/CDL-D` | Clustered delay line D | 3GPP TR 38.901 V19 | link-level | 3.5 GHz | channels |
| `38.901/TDL-D` | Tapped delay line D | 3GPP TR 38.901 V19 | link-level | 3.5 GHz | channels |
| `38.901/CDL-E` | Clustered delay line E | 3GPP TR 38.901 V19 | link-level | 3.5 GHz | channels |
| `38.901/TDL-E` | Tapped delay line E | 3GPP TR 38.901 V19 | link-level | 3.5 GHz | channels |
| `38.901-isac/UMa-uav-small-monostatic` | Sensing a uav-small in UMa, monostatic TRP | 3GPP TR 38.901 V19 Clause 7.9 | sensing | 6 GHz | channels |
| `38.901-isac/UMi-human-monostatic` | Sensing a human in UMi, monostatic TRP | 3GPP TR 38.901 V19 Clause 7.9 | sensing | 30 GHz | channels |
| `38.901-isac/UMi-vehicle-bistatic` | Sensing a vehicle in UMi, bistatic TRP | 3GPP TR 38.901 V19 Clause 7.9 | sensing | 30 GHz | channels |
| `38.901-isac/InF-DH-agv-monostatic` | Sensing a agv in InF-DH, monostatic TRP | 3GPP TR 38.901 V19 Clause 7.9 | sensing | 6 GHz | channels |
| `36.777/UMa-AV` | Drones above UMa | 3GPP TR 36.777 | stochastic | 2 GHz | channels |
| `36.777/UMi-AV` | Drones above UMi | 3GPP TR 36.777 | stochastic | 2 GHz | channels |
| `36.777/RMa-AV` | Drones above RMa | 3GPP TR 36.777 | stochastic | 2 GHz | channels |
| `38.760/SMa-AV` | Drones above SMa (6G radio study) | 3GPP TR 38.760-1 V1.0.0 (draft) | stochastic | 4 GHz | channels |
| `36.873/3D-UMa` | 3D urban macro | 3GPP TR 36.873 | stochastic | 2 GHz | channels |
| `36.873/3D-UMi` | 3D urban micro | 3GPP TR 36.873 | stochastic | 2 GHz | channels |
| `37.885/V2X-Urban` | Urban sidelink between vehicles | 3GPP TR 37.885 | stochastic | 5.9 GHz | channels |
| `37.885/V2X-Highway` | Highway sidelink between vehicles | 3GPP TR 37.885 | stochastic | 5.9 GHz | channels |
| `37.885/CDL-Urban-LOS` | Sidelink CDL, Urban-LOS | 3GPP TR 37.885 | link-level | 5.9 GHz | channels |
| `37.885/CDL-Urban-NLOS` | Sidelink CDL, Urban-NLOS | 3GPP TR 37.885 | link-level | 5.9 GHz | channels |
| `37.885/CDL-Urban-NLOSv` | Sidelink CDL, Urban-NLOSv | 3GPP TR 37.885 | link-level | 5.9 GHz | channels |
| `37.885/CDL-Highway-LOS` | Sidelink CDL, Highway-LOS | 3GPP TR 37.885 | link-level | 5.9 GHz | channels |
| `37.885/CDL-Highway-NLOSv` | Sidelink CDL, Highway-NLOSv | 3GPP TR 37.885 | link-level | 5.9 GHz | channels |
| `36.104/EPA` | Extended pedestrian A delay profile | 3GPP TS 36.104 | link-level | 2 GHz | channels |
| `36.104/EVA` | Extended vehicular A delay profile | 3GPP TS 36.104 | link-level | 2 GHz | channels |
| `36.104/ETU` | Extended typical urban delay profile | 3GPP TS 36.104 | link-level | 2 GHz | channels |
| `38.811/DenseUrban` | LEO satellite to denseurban users | 3GPP TR 38.811 | stochastic | 2 GHz | channels |
| `38.811/Urban` | LEO satellite to urban users | 3GPP TR 38.811 | stochastic | 2 GHz | channels |
| `38.811/Suburban` | LEO satellite to suburban users | 3GPP TR 38.811 | stochastic | 2 GHz | channels |
| `38.811/Rural` | LEO satellite to rural users | 3GPP TR 38.811 | stochastic | 2 GHz | channels |
| `38.811/HAPS-DenseUrban` | High-altitude platform to denseurban users | 3GPP TR 38.811 | stochastic | 2 GHz | channels |
| `38.811/HAPS-Urban` | High-altitude platform to urban users | 3GPP TR 38.811 | stochastic | 2 GHz | channels |
| `38.811/HAPS-Suburban` | High-altitude platform to suburban users | 3GPP TR 38.811 | stochastic | 2 GHz | channels |
| `38.811/HAPS-Rural` | High-altitude platform to rural users | 3GPP TR 38.811 | stochastic | 2 GHz | channels |
| `tcsl/UMi` | Time clusters and spatial lobes, street | Published 0.5 to 150 GHz measurements (see the statistical model page) | measurement-based | 28 GHz | channels |
| `tcsl/InH` | Time clusters and spatial lobes, office | Published 0.5 to 150 GHz measurements (see the statistical model page) | measurement-based | 142 GHz | channels |
| `tcsl/UMa` | Time clusters and spatial lobes, urban macro | Published 0.5 to 150 GHz measurements (see the statistical model page) | measurement-based | 28 GHz | channels |
| `tcsl/RMa` | Time clusters and spatial lobes, rural macro | Published 0.5 to 150 GHz measurements (see the statistical model page) | measurement-based | 28 GHz | channels |
| `tcsl/InF` | Time clusters and spatial lobes, factory | Published 0.5 to 150 GHz measurements (see the statistical model page) | measurement-based | 142 GHz | channels |
| `COST2100/indoor-los` | Indoor hall, line of sight | COST 2100, arXiv:1905.04931 Table II | stochastic | 2.6 GHz | channels |
| `COST2100/outdoor-los` | Outdoor, line of sight | COST 2100, MAMMOET D1.2 Table 7.1 | stochastic | 2.6 GHz | channels |
| `COST2100/outdoor-nlos` | Outdoor, no line of sight | COST 2100, MAMMOET D1.2 Table 7.1 | stochastic | 2.6 GHz | channels |
| `COST2100/outdoor-large-array-nlos` | Outdoor, no line of sight, for physically large arrays | COST 2100, arXiv:1905.04931 Table II | stochastic | 2.6 GHz | channels |
| `ray-traced/office` | Ray-traced office with walls, 120 by 50 m | Propagon ray tracer, TR 38.901 InH layout, ITU-R P.2040 materials | ray-traced | 28 GHz | channels |
| `ray-traced/factory` | Ray-traced factory hall, 120 by 60 m | Propagon ray tracer, TR 38.901 InF layout, ITU-R P.2040 materials | ray-traced | 3.5 GHz | channels |
| `vision/crossing` | Roadside unit, camera and LiDAR at a signalled junction | Propagon ray tracer with traffic, camera and LiDAR | ray-traced | 28 GHz | channels, camera, depth, labels, lidar, traffic |
| `vision/drive` | Car with camera and LiDAR driving past two roadside units | Propagon ray tracer with traffic, camera and LiDAR | ray-traced | 28 GHz | channels, camera, depth, labels, lidar, traffic |
| `vision/platoon` | Vehicle to vehicle, camera and LiDAR on the car that transmits | Propagon ray tracer with traffic, camera and LiDAR | ray-traced | 28 GHz | channels, camera, depth, labels, lidar, traffic |
| `vision/drone` | Base station and camera hovering 50 m above a junction | Propagon ray tracer with traffic, camera and LiDAR | ray-traced | 28 GHz | channels, camera, depth, labels, traffic |
| `WINNER/A1` | Indoor office | WINNER II D1.1.2 | stochastic | 3.5 GHz | channels |
| `WINNER/B1` | Urban microcell, street grid | WINNER II D1.1.2 | stochastic | 3.5 GHz | channels |
| `WINNER/B3` | Large indoor hall | WINNER II D1.1.2 | stochastic | 3.5 GHz | channels |
| `WINNER/B4` | Urban microcell to indoor | WINNER II D1.1.2 | stochastic | 3.5 GHz | channels |
| `WINNER/C1` | Suburban macrocell | WINNER II D1.1.2 | stochastic | 3.5 GHz | channels |
| `WINNER/C2` | Urban macrocell | WINNER II D1.1.2 | stochastic | 3.5 GHz | channels |
| `WINNER/C4` | Urban macrocell to indoor | WINNER II D1.1.2 | stochastic | 3.5 GHz | channels |
| `WINNER/D1` | Rural macrocell | WINNER II D1.1.2 | stochastic | 3.5 GHz | channels |
| `M.2135/InH` | Indoor hotspot | Report ITU-R M.2135-1 | stochastic | 3.4 GHz | channels |
| `M.2135/UMi` | Urban micro | Report ITU-R M.2135-1 | stochastic | 2.5 GHz | channels |
| `M.2135/UMa` | Urban macro | Report ITU-R M.2135-1 | stochastic | 2 GHz | channels |
| `M.2135/SMa` | Suburban macro | Report ITU-R M.2135-1 | stochastic | 2 GHz | channels |
| `M.2135/RMa` | Rural macro | Report ITU-R M.2135-1 | stochastic | 0.8 GHz | channels |
| `M.2412/InH_A` | Indoor hotspot, model A | Report ITU-R M.2412-0 | stochastic | 4 GHz | channels |
| `M.2412/InH_B` | Indoor hotspot, model B | Report ITU-R M.2412-0 | stochastic | 4 GHz | channels |
| `M.2412/UMa_A` | Dense urban and urban macro, model A | Report ITU-R M.2412-0 | stochastic | 4 GHz | channels |
| `M.2412/UMa_B` | Dense urban and urban macro, model B | Report ITU-R M.2412-0 | stochastic | 4 GHz | channels |
| `M.2412/UMi_A` | Urban micro, model A | Report ITU-R M.2412-0 | stochastic | 4 GHz | channels |
| `M.2412/UMi_B` | Urban micro, model B | Report ITU-R M.2412-0 | stochastic | 4 GHz | channels |
| `M.2412/RMa_A` | Rural macro, model A | Report ITU-R M.2412-0 | stochastic | 0.7 GHz | channels |
| `M.2412/RMa_B` | Rural macro, model B | Report ITU-R M.2412-0 | stochastic | 0.7 GHz | channels |
| `mmMAGIC/UMi` | Street canyon and open square | mmMAGIC D2.2 | stochastic | 28 GHz | channels |
| `mmMAGIC/Indoor` | Office and airport | mmMAGIC D2.2 | stochastic | 28 GHz | channels |
| `Dresden/UMa` | Urban macro measured in Dresden | Jaeckel, Ph.D. thesis, 2017 | measurement-based | 2.53 GHz | channels |
| `Berlin/UMa` | Urban macro measured in Berlin | Jaeckel, Ph.D. thesis, 2017 | measurement-based | 2.68 GHz | channels |
| `D2D/Urban` | Two devices in the street | 3GPP TR 36.843 | stochastic | 2 GHz | channels |
| `tables/Jaeckel2019_Industrial` | Jaeckel2019 Industrial | bundled parameter table | measurement-based | 5.4 GHz | channels |
| `tables/Jaeckel2020_NTN_DenseUrban` | LEO satellite to dense urban users | arXiv:2010.01002 | stochastic | 2 GHz | channels |
| `tables/Jaeckel2020_NTN_Rural` | LEO satellite to rural users | arXiv:2010.01002 | stochastic | 2 GHz | channels |
| `tables/Jaeckel2020_NTN_Suburban` | LEO satellite to suburban users | arXiv:2010.01002 | stochastic | 2 GHz | channels |
| `tables/Jaeckel2020_NTN_Urban` | LEO satellite to urban users | arXiv:2010.01002 | stochastic | 2 GHz | channels |
