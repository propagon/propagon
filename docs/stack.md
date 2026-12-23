# The network stack

`propagon.stack` puts the protocols of 5G NR on top of Propagon's radio, byte for byte: real IP
packets go in at one end, real transport blocks cross the simulated channel, and the packets come
out at the other end with the delay and the losses that the protocols cause.

This is Phase 6 of the roadmap (v4.1 to v5.0). v4.1 brings layer 2 of the user plane:

| Layer | Specification | What it does here |
|---|---|---|
| SDAP | TS 37.324 V19.0.0 | maps QoS flows to radio bearers, one-byte headers, reflective mapping, end markers |
| PDCP | TS 38.323 V19.1.0 | numbering (12 or 18 bits), ciphering (128-NEA2) and integrity (128-NIA2), discard timer, reordering, duplicate detection, status report, data recovery |
| RLC | TS 38.322 V19.3.0 | TM, UM (6 or 12 bits) and AM (12 or 18 bits): segmentation, reassembly, ARQ with polling, status reports with byte ranges, re-segmentation |
| MAC | TS 38.321 V19.5.0 | transport blocks with subheaders, control elements and padding, logical channel prioritization with token buckets, all four buffer status report formats, scheduling requests |

v4.2 adds [connection control](stack-control.md): the messages of RRC, random access, paging, sleep cycles,
handover and lost links. v4.3 adds the [Internet and applications](stack-internet.md): web pages, videos,
calls, games and downloads over TCP and UDP, with the way to their servers. v4.4 adds
[O-RAN](stack-oran.md): network slices, measurements, and controllers that steer the network over the E2
interface. v4.5 adds [two base stations at once](stack-dual.md), [direct links](stack-sidelink.md) between devices
and [servers at the edge](stack-edge.md). v4.6 runs [in real time](stack-emulation.md) and carries the packets of real
programs. v5.0 runs [together with ns-3 and OMNeT++](cosim.md).

## Quick start

```python
import numpy as np
from propagon.stack import ProtocolBench, StackSimulation, user_plane_latency, write_pcap
from propagon.system import FTPModel3, Packets, PeriodicTraffic, XRTraffic
from propagon.system.duplex_sim import FrameConfig, sbfd_scenario

# ten headsets with video and head pose, next to file downloads; flow name -> 5QI
traffic = Packets.concat([XRTraffic("VR", rate_mbps=15).arrivals(10, 2.0, seed=1).named("video"),
                          PeriodicTraffic.pose_ul().arrivals(10, 2.0, seed=2).named("pose"),
                          FTPModel3(5.0, 1e6).arrivals(10, 2.0, seed=4).named("files")])
flows = dict(video=80, pose=3, files=9)

# one cell with a scripted radio: no channel, runs in seconds, has known answers
r = ProtocolBench(traffic, flows, n_users=10, duration=2.0, pattern="DDDSU", bler=0.1,
                  dl_bits=np.linspace(12000, 40000, 10), scheduler="qos").run()
r.flows()["video"]                     # packets, delivered, in_time, mean/p50/p95/p99 latency, goodput
r.overhead(), r.summary()

# a network with channels, interference, link adaptation, MIMO and HARQ timing
radio = sbfd_scenario("UMa-FR1", per_cell=3)
lb = radio.pop("lb")                   # 21 cells, 63 users
traffic = Packets.concat([XRTraffic("VR").arrivals(63, 0.45, seed=1).named("video"),
                          PeriodicTraffic.pose_ul().arrivals(63, 0.45, seed=2).named("pose")])
r = StackSimulation(lb, traffic, dict(video=80, pose=3), n_slots=1000, frame=FrameConfig.tdd(), radio=radio).run()
r.flows(warmup=0.2)
r.radio                                # the DuplexResult below the stack

user_plane_latency("UL", "DDDSU", scs_khz=30, capability=1, symbols=14, p=0.1)   # analysis, seconds
```

A `flows` entry is a 5QI, a `FiveQI` or a `BearerConfig`. Flows with the same value share a radio
bearer. Everything a run needs is the traffic table of Propagon System
(`propagon.system.Packets`), so all its traffic models (FTP 1 to 3, XR, periodic) work here.

## What happens to a packet

1. A packet of the traffic model is cut into IP packets of at most `mtu` bytes with IPv4 and UDP
   headers (`ip_packets`). The last four bytes carry a tag, so the statistics follow each packet by
   its content, not by bookkeeping beside the protocols.
2. SDAP adds its header; PDCP keeps the packet until RLC asks for it, so a packet that expires
   (`discardTimer`) leaves no gap in the numbering.
3. When the scheduler gives a user a transport block, the MAC multiplexer fills it: first every
   logical channel up to its prioritised bit rate, then by priority. RLC cuts packets to fit.
4. The transport block crosses the radio with its HARQ retransmissions. Blocks arrive out of order,
   and some are lost after the last retransmission.
5. At the other end RLC puts segments together and, in acknowledged mode, asks for what is missing.
   Its status reports travel on the opposite link, as MAC SDUs like any other. PDCP restores the
   order, waits at most `t-Reordering` for a gap and hands the packets up.
6. In the uplink the network knows nothing about the user's buffers. New data trigger a buffer
   status report; without a grant to carry it, the user waits for its next scheduling request
   occasion, gets a small grant, and reports what it has. The scheduler works with
   those reports (`UplinkView`), never with the true buffer.

Every step can be used alone: `RlcAM`, `RlcUM`, `PdcpEntity`, `SdapEntity`, `encode_mac_pdu`,
`decode_mac_pdu`, `prioritize`, `encode_bsr`, `UeMac`. `UserStack` holds both ends of all bearers of
one user:

```python
from propagon.stack import UserStack, bearer_for, ip_packets, decode_mac_pdu
user = UserStack([bearer_for(9)], deliver=lambda direction, packet, now: print(direction, len(packet)))
user.send("UL", 0, ip_packets(300, tag=1, uplink=True)[0], now=0.0)
user.tick(0.0)
user.ue_mac.scheduling_request(0.0)    # True: the user asks for resources
pdu, used = user.build("UL", 400, now=0.001)
decode_mac_pdu(pdu, uplink=True)       # SDUs, control elements, padding bytes
user.receive("UL", pdu, now=0.002)     # prints: UL 300
```

## Radio bearers

3GPP leaves the mapping from 5QI to bearer settings to the network. `bearer_for(5qi)` uses
Propagon's own rules; pass a `BearerConfig` to use others.

| Rule | Setting |
|---|---|
| Packet error rate of 1e-6 or less and a delay budget of at least 50 ms (5QI 4, 5, 6, 8, 9, 10, 69, 70, 71, 73, 74) | RLC AM, 18-bit numbers, a poll every 64 PDUs or 125 kB |
| Every other 5QI (voice, video, gaming, XR, automation) | RLC UM, 12-bit numbers, PDCP discards packets at the delay budget |
| Timers, from the longest time HARQ takes (`harq_s`, 10 ms) | t-Reassembly 2x, t-StatusProhibit 1x, t-PollRetransmit 4x, t-Reordering 2x (UM) or 30x (AM) |
| Prioritised bit rate | no limit for GBR flows, 8 kB/s for the others |
| Priority and logical channel group | in the order of the default priority levels of the 5QIs |

t-Reordering has to outlast the RLC retransmissions of an AM bearer. When it does not, PDCP moves on
and throws away the packet that RLC delivers later.

## Schedulers

`scheduler="qos"` is a proportional fair scheduler that knows deadlines (the M-LWDF rule): the
metric of a user is `rate / average rate x w` with
`w = 1 + gain x max over its UM bearers of -log10(PER) x waiting time / delay budget`. The waiting
time is that of the oldest packet in the downlink; in the uplink it is the time since the user first
reported data. `"pf"`, `"rr"` and `"max-rate"` are the schedulers of Propagon System.

## The two radios

`ProtocolBench` is one cell with slots, a TDD pattern, resource block groups, a scheduler and HARQ,
and no channel: a user has a fixed number of bits per block group, and transport blocks fail at random
(`bler`, divided by `retx_gain` for every retransmission). Processing times come from the UE
capability (N1 and N2 of TS 38.214), so its latency has a known answer.

`StackSimulation` runs the stacks over `propagon.system.DuplexSimulation`: TR 38.901 channels,
interference between cells and between users, link adaptation with an outer loop, MIMO, power
control and HARQ timing, on TDD, subband full duplex and dynamic TDD. The connection is the new
`buffers` argument of `DuplexSimulation`: an object whose `attach(simulation)` returns the transmit
buffers of both directions. Without it, `DuplexSimulation` gives bit for bit the results it gave before.

`grant="configured"` in `stack=dict(...)` gives the uplink resources without asking, as with
configured grants. `sr_period`, `sr_grant`, `mac=UeMacConfig(...)`, `mtu` and `sdap` are set there
too.

## Latency: 3GPP's own numbers

`user_plane_latency` follows the evaluation of TR 37.910 V19.0.0 (the 3GPP self evaluation for
IMT-2020): a packet waits for the transmitter, for the next slot or mini-slot of the right
direction, for the transmission and for the receiver, with one retransmission at probability `p`.
`compare_tr37910()` evaluates all 685 NR values of the report's Tables 5.7.1.1.1-2 to -5 and
5.7.1.1.2-2 to -5:

| Pattern | Downlink: mean / largest difference | Uplink: mean / largest difference |
|---|---|---|
| FDD | 0.9 % / 3.5 % | 1.3 % / 8.4 % |
| DDDSU | 2.1 % / 6.7 % | 0.7 % / 2.4 % |
| DSUUD | 2.9 % / 8.7 % | 0.7 % / 4.7 % |
| DUDU | 1.4 % / 6.1 % | 1.3 % / 11.4 % |

The simulated stack on `ProtocolBench` gives the same latency as the analysis (30 kHz, UE capability
1, no errors, mean in ms):

| Pattern | Downlink, simulated / analysis | Uplink with configured grants | Uplink with scheduling requests, simulated |
|---|---|---|---|
| FDD | 1.14 / 1.14 | 1.14 / 1.14 | 3.78 |
| DDDSU | 1.23 / 1.22 | 2.13 / 2.14 | 4.58 |
| DSUUD | 1.43 / 1.42 | 1.75 / 1.74 | 4.55 |
| DUDU | 1.39 / 1.39 | 1.40 / 1.39 | 3.94 |

The last column has one scheduling request occasion every 10 slots per user. The best case is
0.29 ms: 2-symbol mini-slots, FDD at 30 kHz, UE capability 2, which meets the 1 ms URLLC
requirement of Report ITU-R M.2410.

## Checks

- **Conformance sequences.** The tests replay the message sequences of the UE conformance
  specification TS 38.523-1 V19.7.0 and check every PDU: RLC UM segmentation and numbering
  (7.1.2.2.4), UM window and t-Reassembly (7.1.2.2.5), AM windows (7.1.2.3.5), polling (7.1.2.3.6),
  status triggers (7.1.2.3.7), reassembly (7.1.2.3.9), retransmission with re-segmentation
  (7.1.2.3.10), PDCP discard (7.1.3.5.1) and reordering (7.1.3.5.4), logical channel prioritization
  (7.1.1.3.2) and buffer status reports (7.1.1.3.4 and 7.1.1.3.5).
- **Security.** The 128-EEA2 and 128-EIA2 test sets of TS 33.401 Annex C.
- **Wireshark.** `tools/check_wireshark.py` sends the simulated transport blocks through `tshark`, an
  independent decoder: 1,928 MAC PDUs, 22,813 header values (logical channels, lengths,
  buffer status reports, sequence numbers, segment offsets, polls, ACK and NACK fields), no
  difference and no malformed frame. In a capture without losses Wireshark reassembles
  2,082 of 2,082 IP packets with correct checksums. Results: [stack-wireshark.json](stack-wireshark.json).
- **Lossy links.** Random loss, duplication and reordering of PDUs: AM delivers every packet once,
  UM never delivers a damaged packet, and random bytes never crash a receiver.
- **By hand.** One uplink packet on DDDSU counted symbol by symbol, from the scheduling request to the
  decoded transport block (`tests/test_stack_radio.py`).

`write_pcap(path, result.driver)` saves the transport blocks of a run with `stack=dict(record=True)`
for Wireshark; `wireshark_options(result.driver)` gives the settings that decode the bearers. Use
`sdap=False` to see the IP packets as well, because Wireshark does not expect SDAP headers.

## Results of the example

`examples/63_network_stack.py`, saved in [stack.json](stack.json).

**When HARQ is not enough.** One user, 10 % of all transmissions lost, retransmissions no better than
first transmissions:

| HARQ transmissions | AM delivered, 99 % within | UM delivered |
|---|---|---|
| 1 | 100.00 %, 71 ms | 90.15 % |
| 2 | 100.00 %, 30 ms | 99.20 % |
| 3 | 100.00 %, 5 ms | 99.85 % |
| 4 | 100.00 %, 5 ms | 99.95 % |

Acknowledged mode repairs what HARQ loses, at the price of latency. Unacknowledged mode loses what
HARQ loses.

**Deadlines under load.** Ten headsets with 15 Mbit/s video (5QI 80, 10 ms budget) share a cell with
file downloads. Video frames delivered within the budget:

| Files per second and user | Load | Proportional fair | QoS-aware |
|---|---|---|---|
| 1 | 55 % | 99.1 % | 100.0 % |
| 2 | 70 % | 98.1 % | 99.9 % |
| 3 | 89 % | 95.8 % | 99.6 % |
| 4 | 92 % | 94.2 % | 99.4 % |
| 5 | 97 % | 91.0 % | 99.3 % |

**A network of 21 cells.** UMa at 4 GHz with 3 users per cell, each with XR video, head pose, file
downloads and uploads. Median latency, and packets within their delay budget, after 0.2 s of warm-up:

| Frame | Flow | Ideal buffers | Stack, same scheduler | Stack, QoS-aware scheduler |
|---|---|---|---|---|
| TDD DDDSU | video | 2.35 ms, 96.6 % | 2.69 ms, 98.2 % | 2.71 ms, 97.9 % |
| TDD DDDSU | pose | 4.35 ms, 89.2 % | 5.37 ms, 97.4 % | 5.34 ms, 97.5 % |
| TDD DDDSU | files | 7.27 ms, 100.0 % | 7.69 ms, 100.0 % | 8.37 ms, 100.0 % |
| TDD DDDSU | uploads | 13.12 ms, 81.0 % | 15.71 ms, 78.6 % | 14.88 ms, 76.2 % |
| SBFD XXXXU | video | 2.49 ms, 96.4 % | 2.83 ms, 96.8 % | 2.83 ms, 96.7 % |
| SBFD XXXXU | pose | 1.85 ms, 93.7 % | 3.63 ms, 98.0 % | 3.61 ms, 98.2 % |
| SBFD XXXXU | files | 9.13 ms, 100.0 % | 9.51 ms, 100.0 % | 10.81 ms, 100.0 % |
| SBFD XXXXU | uploads | 7.58 ms, 92.9 % | 11.30 ms, 92.9 % | 10.71 ms, 90.5 % |

"Ideal buffers" is `DuplexSimulation` alone: one first-in, first-out buffer per user and direction, no
headers, no uplink requests, and data that HARQ loses go back to the buffer at once. The stack is
slower, most of all in the uplink, where users have to ask first. It still delivers more head poses in
time, because its bearers have priorities: without them 402 of the 425 late poses on TDD waited behind
an upload of the same user. Headers take 1.7 % of the downlink and 4.9 % of the uplink bits,
padding 0.7 % and 7.4 %.

## Limits

- Not implemented: header compression (ROHC, EHC, UDC), PDCP duplication and split bearers, PDU sets,
  t-RxDiscard and the other Rel-19 timers of RLC, power headroom reports and the timing of configured
  grants.
- Without [connection control](stack-control.md) (`control=ControlConfig()`) users are connected from the
  start. They count again after the last scheduling request attempt, where a phone starts random access, and
  an RLC entity that reaches `maxRetxThreshold` goes on, where a phone declares its link lost.
- The latency of traffic tables is that of the radio network. [Applications](stack-internet.md) come with a
  core network and the way to their servers.
- `StackSimulation` uses the frames of `DuplexSimulation` (TDD, subband full duplex, dynamic TDD);
  `ProtocolBench` has FDD as well.
- Scheduling requests and HARQ feedback always arrive; grants get lost only in `DriveTest`.
- 128-NEA2 and 128-NIA2 are written in Python and NumPy for simulation (about 50 and 1.6 Mbit/s). They are
  off by default and must not protect real traffic.

## Sources

TS 37.324 V19.0.0, TS 38.321 V19.5.0, TS 38.322 V19.3.0, TS 38.323 V19.1.0, TS 38.214 V19.5.0
(processing times), TS 38.523-1 V19.7.0 (test sequences), TS 23.501 V19.9.0 Table 5.7.4-1 (5QI),
TS 33.401 V19.2.0 (algorithms and test sets), TR 37.910 V19.0.0 (latency). `tools/extract_l2_tables.py`
builds `propagon/stack/data/l2_tables.json` from the documents. The `mac-nr` framing of the captures
is documented in Wireshark's `packet-mac-nr.h`.
