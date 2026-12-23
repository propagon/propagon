# IMT-2030 evaluation: 5G NR (3GPP Release 19), reference

Evaluator: Propagon reference run

3GPP NR, the technology of IMT-2020, evaluated with the IMT-2030 methods as a reference. It is not a 6G proposal.

Of 51 assessed requirement rows, 40 are met (5 of them by a statement or a reported value) and 11 are not met. The methods are those of Report ITU-R M.2577-0, the requirements those of M.2576-0.

This is an evaluation made with Propagon. It is not a decision of the ITU-R, which takes that decision itself.

## Compliance

| Requirement | Where | Unit | Required | Result | Met |
|---|---|---|---|---|---|
| Theoretical peak data rate | IC, DL | Gbit/s | >= 36 | 35.06 | no |
| Theoretical peak data rate | IC, UL | Gbit/s | >= 18 | 30 | yes |
| 5th percentile user data rate | Dense Urban-IC, DL | Mbit/s | >= 300 | 567.4 | yes |
| 5th percentile user data rate | Dense Urban-IC, UL | Mbit/s | >= 50 | 7.689 | no |
| Peak spectral efficiency | IC, DL | bit/s/Hz | >= 60 | 58.43 | no |
| Peak spectral efficiency | IC, UL | bit/s/Hz | >= 30 | 50 | yes |
| Average spectral efficiency | Indoor Hotspot-IC, DL | bit/s/Hz/TRxP | >= 27 | 19.32 | no |
| Average spectral efficiency | Indoor Hotspot-IC, UL | bit/s/Hz/TRxP | >= 20.25 | 22.83 | yes |
| Average spectral efficiency | Dense Urban-IC, DL | bit/s/Hz/TRxP | >= 23.4 | 24.17 | yes (interval crosses the limit) |
| Average spectral efficiency | Dense Urban-IC, UL | bit/s/Hz/TRxP | >= 16.2 | 29.46 | yes |
| Average spectral efficiency | Rural-IC, DL | bit/s/Hz/TRxP | >= 9.9 | 19.21 | yes |
| Average spectral efficiency | Rural-IC, configuration D (optional), DL | bit/s/Hz/TRxP | >= 7 | 5.845 | no |
| Average spectral efficiency | Rural-IC, UL | bit/s/Hz/TRxP | >= 4.8 | 24.18 | yes |
| Average spectral efficiency | Rural-IC, configuration D (optional), UL | bit/s/Hz/TRxP | >= 4 | 4.629 | yes |
| 5th percentile user spectral efficiency | Indoor Hotspot-IC, DL | bit/s/Hz | >= 0.9 | 0.7486 | no |
| 5th percentile user spectral efficiency | Indoor Hotspot-IC, UL | bit/s/Hz | >= 0.63 | 0.8201 | yes |
| 5th percentile user spectral efficiency | Dense Urban-IC, DL | bit/s/Hz | >= 0.675 | 0.9456 | yes |
| 5th percentile user spectral efficiency | Dense Urban-IC, UL | bit/s/Hz | >= 0.45 | 1.012 | yes |
| 5th percentile user spectral efficiency | Rural-IC, DL | bit/s/Hz | >= 0.36 | 0.5428 | yes |
| 5th percentile user spectral efficiency | Rural-IC, configuration D (optional), DL | bit/s/Hz | >= 0.2 | 0.1245 | no |
| 5th percentile user spectral efficiency | Rural-IC, UL | bit/s/Hz | >= 0.135 | 0.2902 | yes |
| 5th percentile user spectral efficiency | Rural-IC, configuration D (optional), UL | bit/s/Hz | >= 0.11 | 0.08903 | no |
| Area traffic capacity | Indoor Hotspot-IC, DL | Mbit/s/m2 | >= 40 | 23.18 | no |
| Connection density | Urban Macro-MC, UL | devices/km2 | >= 1,000,000 | 3,987,000,000 | yes |
| Mobility traffic channel link data rates | Indoor Hotspot-IC, UL, 10 km/h | bit/s/Hz | >= 2.25 | 6.979 | yes |
| Mobility traffic channel link data rates | Dense Urban-IC, UL, 30 km/h | bit/s/Hz | >= 1.68 | 6.585 | yes |
| Mobility traffic channel link data rates | Rural-IC, UL, 120 km/h | bit/s/Hz | >= 1.2 | 2.767 | yes |
| Mobility traffic channel link data rates | Rural-IC, UL, 500 km/h | bit/s/Hz | >= 0.675 | 1.871 | yes |
| Mobility interruption time | IC and HRLLC | ms | <= 0 | 0 | yes |
| User plane latency | IC | ms | <= 4 | 0.5387 | yes |
| User plane latency | HRLLC | ms | <= 1 | 0.5387 | yes |
| Control plane latency | IC | ms | <= 20 | 12.79 | yes |
| Control plane latency | HRLLC | ms | <= 20 | 12.79 | yes |
| Reliability | Indoor Factory-HRLLC |  | >= 1 - 1e-05 | 1 - 1.0e-09 | yes |
| Composite requirement | Dense Urban-IC, rate | Mbit/s | >= DL 30, UL 10 | DL 29.5, UL 10 | no |
| Composite requirement | Dense Urban-IC, latency | ms | <= DL 10, UL 30, total 40 | DL 10.28, UL 14.01 | no |
| Composite requirement | Dense Urban-IC, frames in time |  | >= 0.99 | 0.9667 | no |
| Composite requirement | Dense Urban-IC, users | per TRxP | >= 6 | 4 | no |
| Positioning accuracy | Indoor Factory-ISAC | m | <= 0.75 | 0.1625 | yes |
| Positioning accuracy | Urban Macro-ISAC | m | <= 6 | 7.12 | no |
| Bandwidth | all, largest | MHz | >= 400 | 600 | yes |
| Bandwidth | all, scalable |  | supported | supported | stated |
| Sensing-related requirements | Indoor Factory-ISAC, detection |  | >= 0.95 | 1 | yes |
| Sensing-related requirements | Urban Macro-ISAC, detection |  | >= 0.95 | 0.995 | yes |
| Sensing-related requirements | Indoor Factory-ISAC, false alarms |  | <= 0.05 | 0 | yes |
| Sensing-related requirements | Urban Macro-ISAC, false alarms |  | <= 0.05 | 0 | yes |
| Sensing-related requirements | Indoor Factory-ISAC, horizontal error | m | <= 2 | 0.1617 | yes |
| Sensing-related requirements | Urban Macro-ISAC, horizontal error | m | <= 5 | 0.6021 | yes |
| Sensing-related requirements | Urban Macro-ISAC, vertical error | m | <= 8 | 0.2825 | yes |
| Sensing-related requirements | Indoor Factory-ISAC, speed error | m/s | <= 2 | 0.4145 | yes |
| Sensing-related requirements | Urban Macro-ISAC, speed error | m/s | <= 4 | 0.6545 | yes |
| AI-related requirement | AIAC |  | supported | supported | stated |
| Energy efficiency for sustainability | IC, unloaded |  | reported | network 0.161, device 0.00552 | stated |
| Energy efficiency for sustainability | Dense Urban-IC, loaded |  | reported | network 0.2073, device 0.132 | stated |
| Resilience and extended connectivity | UC |  | supported | supported | stated |

## Acceptance (M.2578-0 clause 4.2)

| Test environment or step | Status |
|---|---|
| Indoor Hotspot-IC | not met |
| Dense Urban-IC | not met |
| Rural-IC | not met |
| Urban Macro-MC | met |
| Indoor Factory-HRLLC | met |
| Indoor Factory-ISAC | met |
| Urban Macro-ISAC | not met |
| Ubiquitous connectivity | met |
| AI and communication | met |
| Submission of one technology (step 2) | not met |
| Component of a set of technologies (step 2) | not met |
| Final evaluation (steps 6 and 7) | not met |

## How each result was made

| Requirement | Result | 95 % interval | Source | Method | Inputs |
|---|---|---|---|---|---|
| Theoretical peak data rate: IC, DL | 35.06 |  | run 1 | TS 38.306 clause 4.1.2 formula with its control and reference signal overhead, summed over the carriers | layers: 8; bits per symbol: 10; code rate max: 0.9258; overhead: 0.14; carriers: 6; bandwidth MHz: 600 |
| Theoretical peak data rate: IC, UL | 30 |  | run 1 | TS 38.306 clause 4.1.2 formula with its control and reference signal overhead, summed over the carriers | layers: 8; bits per symbol: 8; code rate max: 0.9258; overhead: 0.08; carriers: 6; bandwidth MHz: 600 |
| 5th percentile user data rate: Dense Urban-IC, DL | 567.4 |  | run 15 | Bandwidth times 5th percentile spectral efficiency | 5th percentile spectral efficiency: 0.9456; bandwidth MHz: 600; TDD Mbit/s: 421.5 |
| 5th percentile user data rate: Dense Urban-IC, UL | 7.689 | 6.936 to 9.283 | run 23 | System simulation, uplink multi-user MIMO, over all slots of the frame | configuration: DU-IC/A; bandwidth MHz: 100; frame: DDDSU; uplink share: 0.2; median Mbit/s: 87.76; users: 1710; drops: 3; seed: 0 |
| Peak spectral efficiency: IC, DL | 58.43 |  | run 1 | TS 38.306 clause 4.1.2 formula with its control and reference signal overhead | layers: 8; bits per symbol: 10; code rate max: 0.9258; overhead: 0.14; carriers: 6; bandwidth MHz: 600 |
| Peak spectral efficiency: IC, UL | 50 |  | run 1 | TS 38.306 clause 4.1.2 formula with its control and reference signal overhead | layers: 8; bits per symbol: 8; code rate max: 0.9258; overhead: 0.08; carriers: 6; bandwidth MHz: 600 |
| Average spectral efficiency: Indoor Hotspot-IC, DL | 19.32 | 19.06 to 19.62 | run 13 | System simulation, downlink multi-user MIMO with channel sounding | overhead: 0.3808; mean layers: 13.76; initial block error rate: 0.0935; sounding interference: none; configuration: InH-IC/A; carrier GHz: 4; receive chains: 64; drops: 3; users: 360; seconds: 246.9; seed: 0 |
| Average spectral efficiency: Indoor Hotspot-IC, UL | 22.83 | 21.34 to 24.39 | run 14 | System simulation, uplink multi-user MIMO with power control and interference rejection | overhead: 0.3365; mean layers: 11.5; initial block error rate: 0.1209; interference over noise dB: 33.2; configuration: InH-IC/A; carrier GHz: 4; receive chains: 64; drops: 3; users: 360; seconds: 88.7; seed: 0 |
| Average spectral efficiency: Dense Urban-IC, DL | 24.17 | 23.23 to 24.68 | run 15 | System simulation, downlink multi-user MIMO with channel sounding | overhead: 0.3812; mean layers: 14.64; initial block error rate: 0.0903; sounding interference: none; configuration: DU-IC/A; carrier GHz: 4; receive chains: 128; drops: 3; users: 1710; seconds: 1,851; seed: 0 |
| Average spectral efficiency: Dense Urban-IC, UL | 29.46 | 28.2 to 30.2 | run 16 | System simulation, uplink multi-user MIMO with power control and interference rejection | overhead: 0.3365; mean layers: 11.56; initial block error rate: 0.1065; interference over noise dB: 22.08; configuration: DU-IC/A; carrier GHz: 4; receive chains: 128; drops: 3; users: 1710; seconds: 1,404; seed: 0 |
| Average spectral efficiency: Rural-IC, DL | 19.21 | 18.63 to 19.5 | run 19 | System simulation, downlink multi-user MIMO with channel sounding | overhead: 0.3814; mean layers: 12.91; initial block error rate: 0.0925; sounding interference: none; configuration: RU-IC/B; carrier GHz: 4; receive chains: 64; drops: 3; users: 1710; seconds: 925.9; seed: 0 |
| Average spectral efficiency: Rural-IC, configuration D (optional), DL | 5.845 | 5.643 to 6.054 | run 21 | System simulation, downlink multi-user MIMO with channel sounding | overhead: 0.2881; mean layers: 5.33; initial block error rate: 0.1042; sounding interference: none; configuration: RU-IC/D; carrier GHz: 0.7; receive chains: 8; drops: 3; users: 1710; seconds: 541.1; seed: 0 |
| Average spectral efficiency: Rural-IC, UL | 24.18 | 23.7 to 24.57 | run 20 | System simulation, uplink multi-user MIMO with power control and interference rejection | overhead: 0.3365; mean layers: 11.42; initial block error rate: 0.1047; interference over noise dB: 13.12; configuration: RU-IC/B; carrier GHz: 4; receive chains: 64; drops: 3; users: 1710; seconds: 448.2; seed: 0 |
| Average spectral efficiency: Rural-IC, configuration D (optional), UL | 4.629 | 4.505 to 4.714 | run 22 | System simulation, uplink multi-user MIMO with power control and interference rejection | overhead: 0.2812; mean layers: 3.85; initial block error rate: 0.09964; interference over noise dB: 13.5; configuration: RU-IC/D; carrier GHz: 0.7; receive chains: 8; drops: 3; users: 1710; seconds: 97.2; seed: 0 |
| 5th percentile user spectral efficiency: Indoor Hotspot-IC, DL | 0.7486 | 0.694 to 0.8761 | run 13 | System simulation, downlink multi-user MIMO with channel sounding | overhead: 0.3808; mean layers: 13.76; initial block error rate: 0.0935; sounding interference: none; configuration: InH-IC/A; carrier GHz: 4; receive chains: 64; drops: 3; users: 360; seconds: 246.9; seed: 0 |
| 5th percentile user spectral efficiency: Indoor Hotspot-IC, UL | 0.8201 | 0.7428 to 0.9703 | run 14 | System simulation, uplink multi-user MIMO with power control and interference rejection | overhead: 0.3365; mean layers: 11.5; initial block error rate: 0.1209; interference over noise dB: 33.2; configuration: InH-IC/A; carrier GHz: 4; receive chains: 64; drops: 3; users: 360; seconds: 88.7; seed: 0 |
| 5th percentile user spectral efficiency: Dense Urban-IC, DL | 0.9456 | 0.9043 to 0.9972 | run 15 | System simulation, downlink multi-user MIMO with channel sounding | overhead: 0.3812; mean layers: 14.64; initial block error rate: 0.0903; sounding interference: none; configuration: DU-IC/A; carrier GHz: 4; receive chains: 128; drops: 3; users: 1710; seconds: 1,851; seed: 0 |
| 5th percentile user spectral efficiency: Dense Urban-IC, UL | 1.012 | 0.8117 to 1.153 | run 16 | System simulation, uplink multi-user MIMO with power control and interference rejection | overhead: 0.3365; mean layers: 11.56; initial block error rate: 0.1065; interference over noise dB: 22.08; configuration: DU-IC/A; carrier GHz: 4; receive chains: 128; drops: 3; users: 1710; seconds: 1,404; seed: 0 |
| 5th percentile user spectral efficiency: Rural-IC, DL | 0.5428 | 0.5112 to 0.5896 | run 19 | System simulation, downlink multi-user MIMO with channel sounding | overhead: 0.3814; mean layers: 12.91; initial block error rate: 0.0925; sounding interference: none; configuration: RU-IC/B; carrier GHz: 4; receive chains: 64; drops: 3; users: 1710; seconds: 925.9; seed: 0 |
| 5th percentile user spectral efficiency: Rural-IC, configuration D (optional), DL | 0.1245 | 0.1148 to 0.131 | run 21 | System simulation, downlink multi-user MIMO with channel sounding | overhead: 0.2881; mean layers: 5.33; initial block error rate: 0.1042; sounding interference: none; configuration: RU-IC/D; carrier GHz: 0.7; receive chains: 8; drops: 3; users: 1710; seconds: 541.1; seed: 0 |
| 5th percentile user spectral efficiency: Rural-IC, UL | 0.2902 | 0.256 to 0.3339 | run 20 | System simulation, uplink multi-user MIMO with power control and interference rejection | overhead: 0.3365; mean layers: 11.42; initial block error rate: 0.1047; interference over noise dB: 13.12; configuration: RU-IC/B; carrier GHz: 4; receive chains: 64; drops: 3; users: 1710; seconds: 448.2; seed: 0 |
| 5th percentile user spectral efficiency: Rural-IC, configuration D (optional), UL | 0.08903 | 0.07834 to 0.09772 | run 22 | System simulation, uplink multi-user MIMO with power control and interference rejection | overhead: 0.2812; mean layers: 3.85; initial block error rate: 0.09964; interference over noise dB: 13.5; configuration: RU-IC/D; carrier GHz: 0.7; receive chains: 8; drops: 3; users: 1710; seconds: 97.2; seed: 0 |
| Area traffic capacity: Indoor Hotspot-IC, DL | 23.18 |  | run 13 | TRxP density times bandwidth times average spectral efficiency | average spectral efficiency: 19.32; TRxPs: 12; area m2: 6000; bandwidth MHz: 600 |
| Connection density: Urban Macro-MC, UL | 3,987,000,000 |  | run 11 | Full-buffer uplink simulation, then the link rate per SINR percentile | configuration: UMa-MC/A; interarrival s: 7200; bandwidth MHz: 10; overhead: 0.2; user bandwidth kHz: 180; median SINR dB: 4.837; 1st percentile SINR dB: -2.87; TRxP area km2: 0.07217; delay 99th percentile s: 0.002; connections per Hz: 28.77 |
| Mobility traffic channel link data rates: Indoor Hotspot-IC, UL, 10 km/h | 6.979 | 6.417 to 7.479 | run 6 | Uplink system simulation, then the coded link at the median SINR | configuration: InH-IC/A; speed km/h: 10; median SINR dB: 5.138; residual error: 0; packets: 157; rate over 10 MHz: 6.979; line of sight: no; doppler Hz: 37.06; layers: 2; receive chains: 64; delay spread ns: 38.94 |
| Mobility traffic channel link data rates: Dense Urban-IC, UL, 30 km/h | 6.585 | 6.39 to 6.932 | run 7 | Uplink system simulation, then the coded link at the median SINR | configuration: DU-IC/A; speed km/h: 30; median SINR dB: 4.199; residual error: 0; packets: 144; rate over 10 MHz: 6.585; line of sight: no; doppler Hz: 111.2; layers: 2; receive chains: 128; delay spread ns: 266.5 |
| Mobility traffic channel link data rates: Rural-IC, UL, 120 km/h | 2.767 | 2.611 to 3.062 | run 8 | Uplink system simulation, then the coded link at the median SINR | configuration: RU-IC/A; speed km/h: 120; median SINR dB: 4.724; residual error: 0; packets: 150; rate over 10 MHz: 2.767; line of sight: no; doppler Hz: 77.83; layers: 2; receive chains: 8; delay spread ns: 37.15 |
| Mobility traffic channel link data rates: Rural-IC, UL, 500 km/h | 1.871 | 1.769 to 1.974 | run 9 | Uplink system simulation, then the coded link at the median SINR | configuration: RU-IC/A; speed km/h: 500; median SINR dB: 4.77; residual error: 0; packets: 137; rate over 10 MHz: 1.871; line of sight: no; doppler Hz: 324.3; layers: 2; receive chains: 8; delay spread ns: 37.15 |
| Mobility interruption time: IC and HRLLC | 0 |  | run 3 | Beam mobility inside a cell and dual active protocol stack handover: the phone keeps sending and receiving (3GPP TR 37.910) |  |
| User plane latency: IC | 0.5387 |  | run 2 | Processing, waiting for the slot, transmission and retransmission, with the steps of 3GPP TR 37.910 | DL ms: 0.4342; UL ms: 0.5387; pattern: FDD; subcarrier spacing kHz: 30; capability: 2; mapping: B; symbols: 4; error rate of the first transmission: 0.1 |
| User plane latency: HRLLC | 0.5387 |  | run 2 | Processing, waiting for the slot, transmission and retransmission, with the steps of 3GPP TR 37.910 | DL ms: 0.4342; UL ms: 0.5387; pattern: FDD; subcarrier spacing kHz: 30; capability: 2; mapping: B; symbols: 4; error rate of the first transmission: 0.1 |
| Control plane latency: IC | 12.79 |  | run 2 | Random access and resume from the inactive state, 3GPP TR 37.910 | pattern: DDDSU; subcarrier spacing kHz: 30; capability: 2; mapping: B; symbols: 7 |
| Control plane latency: HRLLC | 12.79 |  | run 2 | Random access and resume from the inactive state, 3GPP TR 37.910 | pattern: DDDSU; subcarrier spacing kHz: 30; capability: 2; mapping: B; symbols: 7 |
| Reliability: Indoor Factory-HRLLC | 1 - 1.0e-09 |  | run 10 | Uplink system simulation, then the packet error rate at the 5th percentile SINR (1e-9 stands for anything below) | configuration: InF-HRLLC/A; SINR 5th percentile dB: 0.1212; packet bytes: 32; resource blocks: 38; transmissions: 1; worst latency ms: 0.5864; MCS: 22; error probability: 1e-09; fading states: 1000; line of sight: no; receive chains: 32 |
| Composite requirement: Dense Urban-IC, rate | DL 29.5, UL 10 |  | run 24 | Packet simulation of 60 frames per second video in both directions | configuration: DU-IC/A; satisfied share: 0.8099 at 6, 0.9211 at 4; frame: DDDSU; scheduler: pf; bandwidth MHz: 100; frames per user: 60; described load: 6; seed: 0 |
| Composite requirement: Dense Urban-IC, latency | DL 10.28, UL 14.01 |  | run 24 | Packet simulation of 60 frames per second video in both directions | configuration: DU-IC/A; satisfied share: 0.8099 at 6, 0.9211 at 4; frame: DDDSU; scheduler: pf; bandwidth MHz: 100; frames per user: 60; described load: 6; seed: 0 |
| Composite requirement: Dense Urban-IC, frames in time | 0.9667 |  | run 24 | Packet simulation of 60 frames per second video in both directions | configuration: DU-IC/A; satisfied share: 0.8099 at 6, 0.9211 at 4; frame: DDDSU; scheduler: pf; bandwidth MHz: 100; frames per user: 60; described load: 6; seed: 0 |
| Composite requirement: Dense Urban-IC, users | 4 |  | run 24 | Packet simulation of 60 frames per second video in both directions | configuration: DU-IC/A; satisfied share: 0.8099 at 6, 0.9211 at 4; frame: DDDSU; scheduler: pf; bandwidth MHz: 100; frames per user: 60; described load: 6; seed: 0 |
| Positioning accuracy: Indoor Factory-ISAC | 0.1625 | 0.1283 to 0.2024 | run 12 | Round-trip times of the first path, most likely position with the delay statistics of Table A-18 | configuration: InF-ISAC/A; bandwidth MHz: 200; users: 200; anchors: 12; median error m: 0.04463; line of sight share: 0.8875; seed: 0 |
| Positioning accuracy: Urban Macro-ISAC | 7.12 | 6.463 to 7.612 | run 26 | Round-trip times of the first path, most likely position with the delay statistics of Table A-18 | configuration: UMa-ISAC/B; bandwidth MHz: 400; users: 500; anchors: 18; median error m: 2.742; line of sight share: 0.02733; seed: 0 |
| Bandwidth: all, largest | 600 |  | run 4 | Aggregated carriers of the candidate | carriers: 6 |
| Bandwidth: all, scalable | supported |  | run 4 | Channel bandwidths of the candidate | bandwidths MHz: 5, 10, 20, 40, 50, 100, 200, 400, 800, 1600, 2000 |
| Sensing-related requirements: Indoor Factory-ISAC, detection | 1 | 0.963 to 1 | run 28 | Sensing simulation with 18 cooperating ceiling stations | configuration: InF-ISAC/A; mode: base station monostatic; target: agv; speed m/s: 1, 3; bandwidth MHz: 100; seed: 0; targets: 100; empty drops: 80; false alarm type 2: 0; velocity: horizontal |
| Sensing-related requirements: Urban Macro-ISAC, detection | 0.995 | 0.9854 to 0.9983 | run 27 | Drone sensing simulation with 9 cooperating sectors | configuration: UMa-ISAC/A; mode: base station monostatic; target: small drone; bandwidth MHz: 100; seed: 0; targets: 600; empty drops: 80; false alarm type 2: 0.001667; velocity: 3D |
| Sensing-related requirements: Indoor Factory-ISAC, false alarms | 0 | 0 to 0.04582 | run 28 | Sensing simulation with 18 cooperating ceiling stations | configuration: InF-ISAC/A; mode: base station monostatic; target: agv; speed m/s: 1, 3; bandwidth MHz: 100; seed: 0; targets: 100; empty drops: 80; false alarm type 2: 0; velocity: horizontal |
| Sensing-related requirements: Urban Macro-ISAC, false alarms | 0 | 0 to 0.04582 | run 27 | Drone sensing simulation with 9 cooperating sectors | configuration: UMa-ISAC/A; mode: base station monostatic; target: small drone; bandwidth MHz: 100; seed: 0; targets: 600; empty drops: 80; false alarm type 2: 0.001667; velocity: 3D |
| Sensing-related requirements: Indoor Factory-ISAC, horizontal error | 0.1617 | 0.127 to 0.2053 | run 28 | Sensing simulation with 18 cooperating ceiling stations | configuration: InF-ISAC/A; mode: base station monostatic; target: agv; speed m/s: 1, 3; bandwidth MHz: 100; seed: 0; targets: 100; empty drops: 80; false alarm type 2: 0; velocity: horizontal |
| Sensing-related requirements: Urban Macro-ISAC, horizontal error | 0.6021 | 0.5198 to 0.7244 | run 27 | Drone sensing simulation with 9 cooperating sectors | configuration: UMa-ISAC/A; mode: base station monostatic; target: small drone; bandwidth MHz: 100; seed: 0; targets: 600; empty drops: 80; false alarm type 2: 0.001667; velocity: 3D |
| Sensing-related requirements: Urban Macro-ISAC, vertical error | 0.2825 | 0.2339 to 0.3354 | run 27 | Drone sensing simulation with 9 cooperating sectors | configuration: UMa-ISAC/A; mode: base station monostatic; target: small drone; bandwidth MHz: 100; seed: 0; targets: 600; empty drops: 80; false alarm type 2: 0.001667; velocity: 3D |
| Sensing-related requirements: Indoor Factory-ISAC, speed error | 0.4145 | 0.2371 to 0.6872 | run 28 | Sensing simulation with 18 cooperating ceiling stations | configuration: InF-ISAC/A; mode: base station monostatic; target: agv; speed m/s: 1, 3; bandwidth MHz: 100; seed: 0; targets: 100; empty drops: 80; false alarm type 2: 0; velocity: horizontal |
| Sensing-related requirements: Urban Macro-ISAC, speed error | 0.6545 | 0.5239 to 0.8597 | run 27 | Drone sensing simulation with 9 cooperating sectors | configuration: UMa-ISAC/A; mode: base station monostatic; target: small drone; bandwidth MHz: 100; seed: 0; targets: 600; empty drops: 80; false alarm type 2: 0.001667; velocity: 3D |
| AI-related requirement: AIAC | supported |  | run 4 | Data collection and model inference for beam management, positioning and CSI (3GPP TR 38.843) |  |
| Energy efficiency for sustainability: IC, unloaded | network 0.161, device 0.00552 |  | run 5 | Base station: 3GPP TR 38.864 power model; device: 3GPP TR 38.840 power model | synchronization block period ms: 20 |
| Energy efficiency for sustainability: Dense Urban-IC, loaded | network 0.2073, device 0.132 |  | run 25 | Packet simulation, power models of 3GPP TR 38.864 and TR 38.840 | configuration: DU-IC/A; load: 0.0388; users per TRxP: 2; mean file delay ms: 6.051; slots: 2000; seed: 0 |
| Resilience and extended connectivity: UC | supported |  | run 4 | Integrated access and backhaul nodes (relays), 3GPP TS 38.174; Network-controlled repeaters, 3GPP TS 38.106; Sidelink relays through other phones |  |

## Runs

| Run | Function | Arguments | Seconds | Propagon |
|---|---|---|---|---|
| 1 | peak |  | 0 | 4.4.0 |
| 2 | latency |  | 0 | 4.4.0 |
| 3 | interruption |  | 0 | 4.4.0 |
| 4 | inspection |  | 0 | 4.4.0 |
| 5 | energy_unloaded |  | 0 | 4.4.0 |
| 6 | mobility | environment=InH-IC, speed_kmh=10.0 | 95 | 4.4.0 |
| 7 | mobility | environment=DU-IC, speed_kmh=30.0 | 432 | 4.4.0 |
| 8 | mobility | environment=RU-IC, speed_kmh=120.0 | 106 | 4.4.0 |
| 9 | mobility | environment=RU-IC, speed_kmh=500.0 | 97 | 4.4.0 |
| 10 | reliability |  | 21 | 4.4.0 |
| 11 | connection_density |  | 32 | 4.4.0 |
| 12 | positioning | environment=InF-ISAC | 33 | 4.4.0 |
| 13 | spectral_efficiency | environment=InH-IC, direction=DL, drops=3 | 247 | 4.4.0 |
| 14 | spectral_efficiency | environment=InH-IC, direction=UL, drops=3 | 89 | 4.4.0 |
| 15 | spectral_efficiency | environment=DU-IC, direction=DL, drops=3 | 1851 | 4.4.0 |
| 16 | spectral_efficiency | environment=DU-IC, direction=UL, drops=3 | 1404 | 4.4.0 |
| 17 | spectral_efficiency | environment=RU-IC, direction=DL, drops=3 | 238 | 4.4.0 |
| 18 | spectral_efficiency | environment=RU-IC, direction=UL, drops=3 | 73 | 4.4.0 |
| 19 | spectral_efficiency | environment=RU-IC, direction=DL, drops=3, config=B | 926 | 4.4.0 |
| 20 | spectral_efficiency | environment=RU-IC, direction=UL, drops=3, config=B | 448 | 4.4.0 |
| 21 | spectral_efficiency | environment=RU-IC, direction=DL, drops=3, config=D | 541 | 4.4.0 |
| 22 | spectral_efficiency | environment=RU-IC, direction=UL, drops=3, config=D | 97 | 4.4.0 |
| 23 | uplink_user_rate | drops=3 | 2362 | 4.4.0 |
| 24 | composite |  | 1052 | 4.4.0 |
| 25 | energy_loaded |  | 51 | 4.4.0 |
| 26 | positioning | environment=UMa-ISAC, config=B, users=500, anchors=18 | 247 | 4.4.0 |
| 27 | sensing_uma |  | 484 | 4.4.0 |
| 28 | sensing_factory |  | 192 | 4.4.0 |

## Documents

| Document | Status on 22 December 2026 | Used for | Address |
|---|---|---|---|
| Report ITU-R M.2576-0 | published | requirements | https://www.itu.int/pub/R-REP-M.2576 |
| Report ITU-R M.2577-0 | published | methods, test environments, channel tables | https://www.itu.int/pub/R-REP-M.2577 |
| Report ITU-R M.2578-0 | published | templates and acceptance rules | https://www.itu.int/pub/R-REP-M.2578 |
| 3GPP TR 38.914 V20.1.0 | published | 3GPP's own 6G requirements (propagon.system.imt2030) | https://www.3gpp.org/ftp/Specs/archive/38_series/38.914/ |
| 3GPP TR 38.901 V19.6.0 | published | channel model (the tables of V19.5.0, which are the same), checked against the M.2577 tables | https://www.3gpp.org/ftp/Specs/archive/38_series/38.901/ |
| 3GPP TR 38.760-1 to -4 | draft | nothing: the drafts still change | https://www.3gpp.org/ftp/Specs/archive/38_series/ |
| 3GPP 6G radio specifications | waiting | nothing: not written yet, the bundled candidate is 5G NR |  |
