# The network stack: connection control

v4.2 of the [network stack](stack.md): a phone no longer starts with a connection. It reads what a
cell broadcasts, sleeps, gets paged, asks for a connection on the random access channel, sets it up
with the real messages of TS 38.331, moves to other cells, loses its link and finds back. All of this
happens on the simulated radio, bit by bit, next to the user data.

| Part | Specification | What it does here |
|---|---|---|
| RRC messages | TS 38.331 V19.5.0 | every message and information element (2,820 types) in the bits of the air interface (UPER) |
| Connections | TS 38.331 Clause 5.3 | set-up, security, configuration, release, suspension, resumption, handover, re-establishment |
| Broadcast and paging | TS 38.331, TS 38.304 | MIB and SIB1, paging frames and occasions, access barring |
| Random access | TS 38.321 Clause 5.1, TS 38.211, TS 38.213 | preambles, occasions and beams, responses, contention resolution, backoff, power ramping |
| Sleep | TS 38.321 Clause 5.7 | DRX with long and short cycles, also cycles of one video frame (Rel-18) |
| Battery | TR 38.840 | the relative power of a phone in every slot |
| Keys | TS 33.501 | a new key for every cell, resumption and re-establishment |

## Quick start

```python
import math
import numpy as np
from propagon.stack import ControlConfig, DriveTest, DrxConfig, NrCell, ProtocolBench, RadioTrace
from propagon.system import Packets, PeriodicTraffic

# four phones, a message now and then; control=... makes them start without a connection
traffic = PeriodicTraffic(5000, 1000).arrivals(4, 60.0, seed=1).named("chat")
r = ProtocolBench(traffic, {"chat": 9}, n_users=4, duration=60.0,
                  control=ControlConfig(inactivity=5.0, drx=DrxConfig())).run()
r.messages(0)                          # every RRC message of phone 0: time, direction, name, bytes
r.connections(0)                       # when it asked, how many preambles, when it was connected
r.states(0)                            # idle, connected, inactive, ...
r.power(0).power, r.power(0).share     # mean power (deep sleep = 1) and the time in every state

# a phone that moves from cell to cell: signal levels from a measurement, a ray tracer or a script
t = np.arange(1000) / 100              # one value every 10 ms
levels = np.stack([-80 - 3 * t, -110 + 3 * t], 1)
cells = [NrCell(pci=10, identity=0x100), NrCell(pci=20, identity=0x200)]
call = PeriodicTraffic(20, 160).arrivals(1, 10.0, seed=1).named("call")
r = DriveTest(cells, call, {"call": 1}, duration=10.0, traces=[RadioTrace(levels)],
              control=ControlConfig(inactivity=math.inf)).run()
r.moves()                              # handovers and re-establishments, with their interruption
```

`DriveTest` also takes a `propagon.system.Network` instead of cells and traces. The phones then drive
through it on the channels of `MobilitySimulation`, with the same seed on the same ways.

A message by itself:

```python
from propagon.stack import read_message, rrc_describe, rrc_message
data = rrc_message("UL-CCCH", "rrcSetupRequest", {"ue-Identity": {"randomValue": "0" * 39},
                                                  "establishmentCause": "mo-Data", "spare": "0"})
data.hex(), read_message("UL-CCCH", data)
print(rrc_describe("RRCSetupRequest-IEs"))             # the definition from the specification
```

## What happens when a packet arrives

1. **Paging.** A downlink packet for a phone without a connection waits for the paging occasion of that
   phone, which follows from its 5G-S-TMSI and its paging cycle. The phone wakes up for one SS/PBCH
   block and the occasion, and goes back to sleep when nobody calls.
2. **Random access.** The phone picks a preamble and sends it in the next occasion of its beam. The base
   station answers in the response window. If two phones chose the same preamble, both send Msg3, and
   contention resolution tells them who was meant. The others wait for a random backoff and try again
   with more power.
3. **Set-up.** `RRCSetupRequest`, `RRCSetup`, `RRCSetupComplete` with a service request for the core
   network, `SecurityModeCommand`, `RRCReconfiguration` with the radio bearers. Each end configures
   itself only with what it decodes from the other one.
4. **Data.** The packet goes out, and the phone follows its DRX cycles between packets.
5. **Release.** After `inactivity` seconds without data the base station suspends the connection
   (`RRC_INACTIVE`) or releases it. A suspended phone comes back with one message in each direction and
   new keys.

In a drive test the phone filters the levels of its cells (layer 3 filter), and event A3 with its
offset, hysteresis and time to trigger sends a measurement report. The base station prepares the
target cell, sends the handover command and forwards the data that the phone did not get. When the link
breaks first (T310, random access failure, too many RLC retransmissions) or the target cell does not
answer in time (T304), the phone looks for the best cell and re-establishes its connection there.

`ControlConfig` has the settings, `NrCell` what the cell broadcasts, `RaConfig`, `PagingConfig` and
`DrxConfig` the details. Processing times are those that TS 38.331 allows a phone (10 ms for most
messages); `ControlConfig(phone=0.5)` is a phone that needs half of them.

## Checks

- **The messages.** `tools/check_rrc_codec.py` encodes 56,360 random values of 2,818 types with
  pycrate, an independent ASN.1 compiler that reads the specification itself: no difference
  ([stack-rrc-codec.json](stack-rrc-codec.json)).
- **Wireshark.** `tools/check_wireshark.py` runs two phones through set-up, sleep, paging, resumption, two
  handovers and two lost links. Wireshark reads the same 1,478 values in the 59 messages and broadcasts
  as Propagon. In the radio blocks it finds all 44 messages that arrived, confirms the integrity
  code of every message under all 8 sets of keys, deciphers messages and data with the keys of the run
  and shows all 216 IP packets ([stack-wireshark.json](stack-wireshark.json)). Two messages carry no
  valid code, as they must: `RRCSetupComplete` is sent before security starts.
- **Conformance sequences.** `tests/test_stack_conformance.py` replays 19 test cases of TS 38.523-1
  V19.7.0: random access (7.1.1.1.1, 7.1.1.1.2, 7.1.1.1.6), DRX (7.1.1.5.1 to 7.1.1.5.5), data
  inactivity (7.1.1.10.1), paging (8.1.1.1.1), T300 (8.1.1.2.1), resumption (8.1.1.4.2), event A3
  (8.1.3.1.2), handover (8.1.4.1.2, 8.1.4.1.5, 8.1.4.1.6), radio link failure (8.1.5.6.1, 8.1.5.6.3)
  and processing delays (8.1.5.8.1).
- **Keys.** The key derivation of TS 33.501 against the published vectors of free5GC, and both ends hold
  the same keys after every handover, resumption and re-establishment in the tests.

`write_rrc_pcap(path, result.driver)` writes the RRC messages of a run and the broadcast of its cells for
Wireshark; the file opens without settings. `write_pcap` writes the radio blocks (run with
`stack=dict(record=True, sdap=False)`), and `wireshark_options(result.driver)` then holds the keys. Wireshark
deciphers only what follows a security handshake that it has seen under the same number, and a phone
gets a new number with every new key. `ControlConfig(nea=0)` leaves the data in the clear.

## 3GPP's own numbers

All values of this section come from `examples/64_connection_control.py` (about one minute), saved in
[stack-control.json](stack-control.json).

**Set-up time.** `control_plane_latency` follows the evaluation of TR 37.910 V19.0.0 Clause 5.7.2.1, from
the inactive state to the first uplink data. All 284 NR values of the report:

| Pattern | Values | Mean difference | Largest |
|---|---|---|---|
| FDD | 94 | 0.7 % | 5.9 % |
| DDDSU | 30 | 1.1 % | 11.9 % |
| DSUUD | 80 | 0.8 % | 8.9 % |
| DUDU | 80 | 0.5 % | 2.7 % |

The values of the report lie between 11.3 and 18.5 ms, below the 20 ms that IMT-2020 asks for. They assume a
preamble occasion in every uplink slot. A resumption in the simulation takes 27.7 ms on DDDSU: the
default cell has an occasion every 5 ms, and the phone has 10 ms for `RRCResume`, not 7.

**Many phones at once.** `RachLoad` simulates one random access channel with thousands of devices. With
the LTE cell of TR 37.868 it gives the results of that study (FDD, 3GPP / Propagon):

| Devices | Arrivals | Collisions | Success | Mean delay |
|---|---|---|---|---|
| 5,000 | spread over 60 s | 0.01 / 0.01 % | 100 / 100 % | 25.6 / 25.7 ms |
| 30,000 | spread over 60 s | 0.22 / 0.23 % | 100 / 100 % | 27.4 / 27.1 ms |
| 5,000 | burst of 10 s | 0.45 / 0.38 % | 100 / 100 % | 29.1 / 28.2 ms |
| 10,000 | burst of 10 s | 1.98 / 1.80 % | 100 / 100 % | 34.7 / 32.8 ms |
| 30,000 | burst of 10 s | 47.8 / 46.1 % | 29.5 / 31.3 % | 76.8 / 68.2 ms |

The TDD tables of the report agree as well, except one: with 10,000 devices in 10 s the study gives 83 %
success and Propagon 98 %. That cell works at the edge of collapse. In Propagon the special subframe
carries random access responses; without it the success falls to 73 %. The report does not say what it
assumed.

An NR cell (`RachLoad.nr()`, one occasion with 64 preambles every 5 ms) serves 10,000 devices in 10 s
without a loss and 61 % of 30,000. Access barring that sends half of the devices away for 4 s, again and
again, brings all 30,000 through, at the price of a mean wait of 4 s. When nine of ten have to wait, the
mean wait grows to 36 s, and the delay after the first preamble falls from 42 to 22 ms.

**Battery.** The calibration of TR 38.840 V16.0.0 Clause 8.2: share of the time in which a phone with sleep
cycles only watches the control channel, and in which it is in deep sleep. All 20 values of the table
lie inside the range of the 14 companies:

| Traffic | State | Companies, median | Range | Propagon |
|---|---|---|---|---|
| Files, DRX 160 ms | control channel only | 34.98 % | 32.85 to 38.20 % | 35.27 % |
| Files, DRX 160 ms | deep sleep | 64.63 % | 61.60 to 66.80 % | 64.31 % |
| Voice, DRX 40 ms | control channel only | 20.36 % | 14.43 to 32.40 % | 21.64 % |
| Voice, DRX 40 ms | deep sleep | 77.54 % | 39.60 to 85.16 % | 76.63 % |

**Handovers.** Phones with the whole stack drive through the networks of TR 36.839, on the same ways and
channels as in the calibrated `MobilitySimulation`:

| Network | Phone time | Handovers, real messages | Handovers, mobility model | Lost links, real messages | Failures, mobility model |
|---|---|---|---|---|---|
| Macro cells, 30 km/h, parameter set 3 | 1,280 s | 132 | 133 | 0 | 0 |
| Macro and small cells, 60 km/h, set 1 | 400 s | 39 | 32 | 5 | 14 |
| Macro and small cells, 60 km/h, set 3 | 400 s | 69 | 67 | 0 | 8 |

The rate with macro cells is 0.103 handovers per phone and second; the average of the companies in TR
36.839 is 0.088. The failure rule of TR 36.839 counts a handover as failed as soon as the wideband SINR
stays below a threshold. The real messages are repeated by HARQ and RLC, and more of them get through.

## What it shows

**A video with 60 frames per second** (30 Mbit/s, 15 ms for every frame, arrival times vary by up to 4 ms):

| Sleep cycle | Frames in time | Median delay | Relative power |
|---|---|---|---|
| none | 100 % | 5.3 ms | 137 |
| 40 ms | 54.8 % | 9.0 ms | 87 |
| 10 ms | 96.8 % | 6.4 ms | 123 |
| one frame (1/60 s), wakes up with the frame | 100 % | 5.3 ms | 126 |
| one frame (1/60 s), wakes up too late | 75.3 % | 9.7 ms | 117 |

Cycles of whole milliseconds drift against the frames. The cycle of one frame keeps every frame in time, if it
starts right. It saves only 8 %, because the phone has to be awake for the 8 ms in which a frame may
arrive, and receiving the video costs most of the power.

**A message every 8 seconds.** How long should the phone stay connected after the last one?

| Connected for | Sleep cycles | Mean delay | RRC messages in 4 minutes of phone time | Relative power |
|---|---|---|---|---|
| 0.5 s | yes | 512 ms | 178 | 4.8 |
| 5 s | yes | 235 ms | 85 | 6.8 |
| 20 s | yes | 155 ms | 42 | 8.9 |
| 5 s | no | 187 ms | 86 | 44.2 |

**A call at 90 km/h** past two sites that stand 500 m apart:

| Case | What happens | Interruption | Voice packets lost of 980 |
|---|---|---|---|
| handover with a preamble of its own | handover | 45 ms | 0 |
| handover with shared preambles | handover | 51 ms | 0 |
| no handover in time | link lost, re-establishment | 294 ms | 33 |

TS 38.133 Clause 6.1.1.2.2 allows 62 ms from the old cell to the first preamble in the new one: 20 ms of
processing, 20 ms for the synchronisation signals, up to 20 ms until a preamble occasion and 2 ms of margin.

## Limits

- Connection control works on `ProtocolBench` and `DriveTest`, not yet on `StackSimulation`: there users stay
  connected to their cell, as before.
- `DriveTest` has one SINR for the whole band and one value every 10 ms, no beams and one layer. Other cells
  transmit a constant share of the time, or as much as their phones need with `mutual=True`. Scheduling
  requests and HARQ feedback always arrive.
- The core network is a delay (`core`). It sends the service accept and new keys, nothing else. Registration
  and session management are not simulated.
- Broadcast, random access responses, Msg3 and paging do not take resources away from the data.
- Not implemented: rejection and redirection, conditional and layer 1/2 triggered handover, DAPS, dual
  connectivity, small data transmission in the inactive state, two-step random access, UE capability
  exchange, measurement gaps, wake-up signals, broadcast beyond SIB1, 128-NEA1 and 128-NEA3.
- Every reconfiguration, resumption and re-establishment uses the processing time that the standard
  allows as a maximum. Real phones are often faster.

## Sources

TS 38.331 V19.5.0, TS 38.304 V19.3.0, TS 38.321 V19.5.0, TS 38.211 V19.6.0, TS 38.213 V19.6.0, TS 38.214 V19.5.0,
TS 38.133 V19.6.0, TS 38.104 V19.6.0, TS 33.501 V19.7.0, TS 24.501 V19.9.0, TS 23.501 V19.9.0, TR 38.840 V16.0.0,
TR 37.868 V11.0.0, TR 36.912, TR 37.910 V19.0.0, TR 36.839 V11.1.0, TS 38.523-1 V19.7.0. `tools/extract_rrc_asn1.py` and
`tools/extract_l3_tables.py` build the tables in `propagon/stack/data` from the documents.
