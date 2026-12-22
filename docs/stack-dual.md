# The network stack: two base stations at once

v4.5 of the [network stack](stack.md) connects a phone to two base stations at the same time, as 5G does with a
wide cell and a small, fast one next to it (dual connectivity). Their speeds add up, important packets can go
both ways, and when one link breaks the other one carries on.

Both base stations have a radio, a MAC and an RLC layer of their own. The PDCP layer in the first one, the
master node, decides which packet goes which way. What belongs to the second one, the secondary node, crosses
the link between them as real packets with real headers.

| Part | Document | What it does here |
|---|---|---|
| Two radios on one clock (`DualConnectivity`) | TS 37.340 V19.4.0 | any two of `ProtocolBench` and `DriveTest`, also with different numerologies |
| Split and doubled bearers (`BearerPath`, `Splitter`) | TS 38.323 V19.1.0 Clauses 5.2.1, 5.5, 5.6, 5.11 | splitting in both directions, uplink threshold, primary way, duplication, data recovery |
| The link between the base stations (`XnLink`) | TS 38.425 V19.1.0, TS 29.281 V19.2.0 | all three frames of the NR user plane protocol in GTP-U tunnels, flow control, reports of losses and of radio link outages |
| Switching duplication | TS 38.321 V19.5.0 Clause 6.1.3.11 | the MAC control element |
| A second base station that comes and goes (`ControlConfig`) | TS 38.331 V19.5.0 Clauses 5.3.5, 5.3.10.3, 5.7.3 | addition, change and release with encoded messages, random access, failure and what follows |

## Quick start

A car downloads a file in a wide cell with 35 Mbit/s and passes a small cell at 28 GHz.

```python
import numpy as np
from propagon.stack import (BearerPath, Download, DriveTest, DualConnectivity, Internet, NrCell, ProtocolBench,
                            RadioTrace, XnLink, write_xn_pcap)

t = np.arange(500) / 100
level = -80 - 40 * np.clip(abs(t - 2) - 0.8, 0, 1)            # dBm: close to the small cell from 1.2 to 2.8 s
wide = ProtocolBench(apps=[Download()], internet=Internet(100), duration=5.0, dl_bits=1500.0)
small = DriveTest([NrCell(pci=7, fc=28e9, scs_khz=120, prbs=32)], traces=[RadioTrace(level[:, None])],
                  duration=5.0, load=0.0)
r = DualConnectivity(wide, small, path=BearerPath("split"), xn=XnLink(delay=0.005, capture=True)).run()

d = r.apps["download"]
d.goodput(0.3, 0.5) / 1e6            # 35 Mbit/s with one base station
d.goodput(1.5, 2.5) / 1e6            # 166 Mbit/s with two
r.moves()                            # when the second one was added and left
r.messages()                         # the RRC messages that did it
r.ways()                             # bytes over each of the two ways
write_xn_pcap("xn.pcap", r)          # the packets between the base stations, for Wireshark
```

Apps, traffic and everything else above the radio belong to the first simulation; the second one is only a radio.

## Which way does a packet go?

`path=` takes one `BearerPath` for all bearers, or a dictionary by 5QI; bearers that are not in it stay with the
master node.

| `mode` | Downlink | Uplink |
|---|---|---|
| `"split"` | each packet takes one of the two ways | the primary way while less than `threshold` bytes wait, both above |
| `"duplicate"` | each packet takes both ways, the receiver keeps the first copy | the same |
| `"secondary"` | only the second base station | the same |
| `"master"` | only the first one | the same |

3GPP leaves the choice in the downlink to the network. Propagon's rule: the second way is used when it is faster,
that is when the first one would need longer for all that waits than the next packet needs on the second way.
Light traffic therefore stays on the shorter way, and a download uses both.

`primary` is the way of PDCP control messages. `t_reordering` is how long the receiver waits for a packet that is
still under way on the slower path; without a value it is long enough for the delay between the base stations.

`DualConnectivity(..., actions=[(1.0, lambda net: net.duplicate(0, on=True))])` switches duplication while the
simulation runs: the network at once, the phone with a control element. `net.outage(0)` breaks the second radio link.

## The link between the base stations

`XnLink(delay, rate, jitter, loss)` is the wire. The secondary node asks for data before its queue runs dry: for as
much as its radio takes until the next packets can be there, `hold` seconds more to be safe, and twice as much
when it ran empty although there was more. When nothing gets through to a phone for `outage` seconds, it says so,
and the master node sends again on its own radio what is stuck there. A radio link that is only very weak still gets
a block through now and then. When a packet waits at the secondary node longer than `limit` (three times what a
request for data and its answer take, at least 50 ms), it goes over the first radio as well, and nothing new is sent
to the secondary node until it has caught up. These rules are Propagon's own; the reports that carry them are those
of TS 38.425. `r.xn()` counts what crossed the link.

## A second base station that comes and goes

With a `DriveTest` as the second radio the network does what a real one does. It tells the phone what to look for,
the phone reports a cell that is good enough (event A4), gets the configuration inside a message of the master node,
and reaches the new cell by random access. A better cell replaces it (A3), and one that has become too weak is
released (A2). `ControlConfig(a4_dbm=-108, a2_dbm=-114, offset_db=3, patience=0.1)` sets the thresholds.

When the second radio link fails, the phone keeps its connection. It stops using the link, tells the master node
what happened and what it hears, and the network chooses. `patience` is how long the network waits for a phone that
the second base station does not reach any more before it gives this way up.

`r.messages()`, `r.moves()`, `r.states()` and `r.failures()` tell the story, `r.own` and `r.second` are the results of
the two radios, and `write_rrc_pcap(path, r.second.driver)` writes the messages for Wireshark.

## Checks

- **Wireshark.** `tools/check_xn_wireshark.py`: 75,329 values of random frames and of a simulation, and 828 values of
  RRC messages. Wireshark 4.2 and 4.6 read all of them as they were written.
- **Speeds add up.** Two radios carry the sum of what each of them carries alone, within 3 % in both directions and
  with 0 to 30 ms between the base stations (tests).
- **Every packet of a download arrives once and in order**, also when the link between the base stations loses 1 %
  of them.
- **Against errors.** Without any repetition a packet is lost when both ways lose it: 0.1 x 0.1 = 1 %, simulated 1.0 %.
- **Flow control.** With 5 ms between the base stations the secondary node keeps data for 25 ms, the value that a
  3GPP contribution works out for this case (R2-132897).

## A study of 3GPP

`tools/check_dual_connectivity.py` (10 s on four cores) repeats the simulation of
[R2-133603](https://www.3gpp.org/ftp/tsg_ran/WG2_RL2/TSGR2_83bis/Docs/), whose figure is also in TR 36.842: two radio
links with 10 Mbit/s each, 30 ms between the base stations, 30 % errors in first transmissions. How fast is a file, for
different times that PDCP waits for missing packets? Mbit/s, 3GPP / Propagon:

| File | One base station | 68 ms | 81 ms | 119 ms | 139 ms | 160 ms | 220 ms |
|---|---|---|---|---|---|---|---|
| 8 Mbyte | 7.1 / 6.8 | 4.4 / 7.7 | 5.05 / 12.5 | 12.3 / 13.3 | 13.1 / 13.3 | 13.2 / 13.3 | 13.2 / 13.3 |
| 1 Mbyte | 6.7 / 6.4 | 2.3 / 9.6 | 2.55 / 10.3 | 8.05 / 10.6 | 8.25 / 10.6 | 8.25 / 10.6 | 8.25 / 10.6 |

With a timer that is long enough the large file is as fast as in the study, and in both a timer that is too short
takes away most of what the second base station brings. Propagon loses less with short timers, and small files are
faster, because the first packets take the shorter way. The study does not say which TCP it used; here it is Reno, as
was usual then.

## What it shows

From `examples/67_two_base_stations.py` (90 seconds), saved in [stack-dual.json](stack-dual.json). The first base
station carries 35 Mbit/s, the second one 70; both take 5 Mbit/s from the phone.

| Base stations | Between them | Download | Upload |
|---|---|---|---|
| the first one alone |  | 33.3 Mbit/s | 4.8 Mbit/s |
| the second one alone | 5 ms | 67.2 Mbit/s | 4.8 Mbit/s |
| both | 0 ms | 99.5 Mbit/s | 9.7 Mbit/s |
| both | 5 ms | 100.2 Mbit/s | 9.8 Mbit/s |
| both | 20 ms | 91.0 Mbit/s | 9.8 Mbit/s |
| both | 60 ms | 45.9 Mbit/s | 8.9 Mbit/s |
| every packet both ways | 5 ms | 67.1 Mbit/s | 4.9 Mbit/s |

The values are averages from 0.5 to 2.5 s. With 60 ms between the base stations TCP is slower to find out how much
both can carry: in a longer run it reaches 100 Mbit/s after 3.5 s.

**A message of 100 bytes every millisecond, without time for a repetition.** When 10 % of the blocks are lost, one
base station loses 10.2 % of the messages and two lose 1.0 %.

**Past two cells at 28 GHz.** What the phone and the network say to each other on the way:

| Time | To the | Message | Bytes |
|---|---|---|---|
| 0 ms | phone | `rrcReconfiguration`: what to look for (event A4) | 25 |
| 11 ms | network | `rrcReconfigurationComplete` | 2 |
| 1,160 ms | network | `measurementReport`: cell 11 is good enough | 8 |
| 1,215 ms | phone | `rrcReconfiguration`: configuration of the second base station | 136 |
| 1,233 ms | network | `rrcReconfigurationComplete` | 4 |
| 1,295 ms | | *the phone has reached cell 11 by random access* | |
| 4,080 ms | network | `ulInformationTransferMRDC`: cell 22 is better (A3) | 14 |
| 4,133 ms | phone | `rrcReconfiguration`: configuration of the other cell | 107 |
| 4,150 ms | network | `rrcReconfigurationComplete` | 4 |
| 4,195 ms | | *the phone has reached cell 22 by random access* | |
| 7,160 ms | network | `ulInformationTransferMRDC`: cell 22 has become too weak (A2) | 10 |
| 7,168 ms | phone | `rrcReconfiguration`: go on without a second base station | 16 |
| 7,185 ms | network | `rrcReconfigurationComplete` | 2 |

A download runs at 33 Mbit/s in the wide cell and at 167 Mbit/s next to a small one. Between the small cells it stays
above what the wide cell gives, and it drops to 27 Mbit/s for 0.2 s when the last one is released.

**A hand in front of the antenna.** An upload with 28 GHz and the wide cell, Mbit/s in the 1.5 s from the moment
that the hand comes:

| The hand stays for | Given up at once | After 0.1 s | Never |
|---|---|---|---|
| 0.1 s | 21.4 | 26.0 | 26.0 |
| 0.3 s | 21.4 | 20.3 | 22.5 |
| 1 s | 6.7 | 6.7 | 5.6 |

A blink is over before the network could react, so waiting is right; when the way is closed for a second, giving
it up is. A tenth of a second is a good compromise, and the default.

## Limits

- Both base stations are 5G and on the same core network (NR-DC). A 4G master node (EN-DC) is not included.
- The PDCP layer is always in the master node. The secondary node has no bearers of its own and no signalling bearer
  (SRB3).
- Not included: conditional addition and change, a second base station that is configured but asleep, a change of the
  master node, more than two base stations.
- The transmit power of a phone is not shared between the two radios.
- An uplink packet that is lost between the base stations is lost for good, because the phone already has its
  confirmation. TCP repeats it, after about 0.3 s.

## Sources

TS 37.340 V19.4.0, TS 38.425 V19.1.0, TS 29.281 V19.2.0, TS 38.323 V19.1.0, TS 38.321 V19.5.0, TS 38.331 V19.5.0;
TR 36.842 V12.0.0 with R2-133603 (Figure 2) and R2-132897. `tools/extract_l3_tables.py` reads the tables from the
documents.
