# The network stack: direct links

v4.5 of the [network stack](stack.md) lets devices talk to each other without a base station, over the sidelink of 5G
(PC5). Cars on a highway warn everybody around them, groups confirm what they hear, and two phones open a
connection over which every app of the [internet part](stack-internet.md) runs.

There is nobody who hands out the radio. Every device listens to the control messages of the others, leaves out what
they have reserved, and announces what it takes itself (Mode 2). The simulation goes slot by slot and tells who got
what, when, and why not.

| Part | Document | What it does here |
|---|---|---|
| The simulation (`Sidelink`, `Messages`) | TS 38.214 V19.5.0 Clause 8.1.4, TS 38.321 V19.5.0 Clause 5.22 | sensing, choice of resources, reservations, re-evaluation, pre-emption, congestion control, broadcast, groups and pairs |
| Control information and feedback (`ResourcePool`, `Sci1`, `Sci2`) | TS 38.212 V20.0.0 Clause 8, TS 38.213 V19.6.0 Clause 16 | both stages of the control information bit by bit, the feedback channel |
| The radio (`SidelinkRadio`, `HighwayChannel`, `DeviceChannel`) | TR 37.885 V15.3.0, TS 38.101-1 V20.1.0 | the highway of the 3GPP study or devices at any places, fading, interference, leakage into other sub-channels |
| Two devices with a connection (`PeerConfig`, `PeerLink`) | TS 38.331 V19.5.0 Clause 5.8.9, TS 38.321, TS 38.322, TS 38.323, TS 37.324 | set-up messages, bearers, HARQ, channel reports, loss of the link and a new one |
| Services (`pqi`) | TS 23.287 V20.0.0 Table 5.4.4-1 | priority, delay budget and error rate of the PC5 QoS identifiers |

## Quick start

```python
import numpy as np
from propagon.stack import DeviceChannel, Download, HighwayChannel, Messages, Sidelink, write_rrc_pcap

# 150 cars on a highway, each with a message of 300 bytes for everybody, ten times per second
r = Sidelink(HighwayChannel(), Messages(size=300, period=0.1)).run(3.0)
r.prr_at(310)                        # 0.996 of the messages arrive 300 to 320 m away
np.median(r.delays(320))             # 53 ms from the birth of a message to its reception
r.losses(320)                        # what happened to the others: most cars that missed one were sending themselves

# a file from phone to phone, 40 m apart
r = Sidelink(DeviceChannel([0, 40]), apps=[Download(size=5e6, user=0, peer=1)]).run(4.0)
r.apps["download"].goodput() / 1e6   # 31 Mbit/s in 20 MHz
r.links[0].setup                     # connected after 17 ms
write_rrc_pcap("pc5.pcap", r)        # the set-up messages, for Wireshark
```

An app with a `peer` runs between two devices. With `internet=Internet(500)` the peer shares its connection, and the
app reaches servers 500 km behind it.

## Messages

`Messages(size, period, ...)` says what the devices send:

| You want | Arguments |
|---|---|
| sizes and times of the 3GPP study | `Messages.study("periodic 1")` to `"periodic 3"`, `"aperiodic 1"`, `"aperiodic 2"` |
| messages for a group, or for one other device | `cast="groupcast"` or `"unicast"` with `groups=[...]`, or `within=` metres |
| every message several times | `attempts=2` |
| repeat only what is missing | `feedback="ack"` (every receiver confirms) or `"nack"` (who misses it complains, within `range_m`) |
| urgent messages | `priority=1` to `8` and `budget=` in seconds, or `qos=` one of the PC5 identifiers |

`Sidelink(..., mode="random")` picks resources without listening, `reevaluate=False` leaves out the last check before a
resource is announced. `ResourcePool` has the carrier: sub-channels, reference signals, thresholds, periods that
may be reserved, how often there is a feedback channel. `TxSettings` limits a device: modulation, sub-channels,
attempts, share of the channel for every level of congestion.

The results: `reception()` over the distance, `prr_at(310)` as the 3GPP study counts it, `ratio()` for groups and pairs,
`losses()` with the reason, `delays()`, `gaps()` between two messages of the same sender, `busy` (channel busy ratio).

## A connection between two devices

The first device opens it with an RRC message that names the bearers, the other one answers. Every block is confirmed
on the feedback channel and repeated until it arrives. The sender asks for the quality of the channel now and then, and
the modulation follows the answer. After 32 missing answers in a row the connection counts as lost; the devices set
up a new one with new identities, and TCP goes on where it was.

A device cannot listen while it sends, and 3GPP leaves to it how it divides its time. Propagon's rules:

- it leaves out the slots in which its partner has announced a transmission;
- it sends in at most three quarters of the slots, less when its partner sends much as well;
- with much to send it reserves slots that repeat every few milliseconds, so the partner knows when to answer;
- when both have chosen the same slots, neither hears the other: who gets no answer there looks for other slots, in half
  of the cases, so that not both of them leave.

`DeviceChannel.block(0, 1, start, stop, loss_db)` puts something between two devices for a while.

## Checks

- **Wireshark.** `tools/check_pc5_wireshark.py`: 2,000 random set-up messages with 53,948 values and the IP packets of a
  run with 73,619 values, no difference. Wireshark does not know the MAC and PDCP formats of PC5; tests compare
  them with the specification byte by byte.
- **Formulas.** Random choice loses what a closed expression says, within 0.015; losses through own transmissions are
  5.3 %, expected 5.1 %. The largest blocks reach 96 to 98 % of the highest rate of TS 38.306 Clause 4.1.5.
- **Emissions.** What leaks into other sub-channels just meets the limits of TS 38.101-1 Clause 6.4E.2.4.

## The highway of the 3GPP study

`tools/check_sidelink_study.py` (5 minutes on four cores) repeats eight sets of simulations of TR 38.885: cars on the
highway of TR 37.885 with 18 or 20 MHz at 6 GHz, which choose their resources themselves. The number is the share of
the messages that arrive 300 to 320 m away.

| Company (source, note) | SCS | Every 50 ms: study | Propagon | rejecting | Random times: study | Propagon | rejecting |
|---|---|---|---|---|---|---|---|
| 5, 7a | 30 kHz | 0.982 | 0.998 | 0.998 | 0.897 | 0.996 | 0.996 |
| 6, 8 | 30 kHz | 0.947 | 0.976 | 1.000 | 0.899 | 0.839 | 0.997 |
| 6, 8 | 15 kHz | 0.888 | 0.913 | 1.000 | 0.923 | 0.793 | 0.996 |
| 7, 9 | 15 kHz | 0.939 | 0.910 | 0.997 | 0.952 | 0.682 | 0.981 |
| 9, 16 | 15 kHz | 0.983 | 0.896 | 0.987 | 0.808 | 0.672 | 0.897 |
| 9, 17 | 15 kHz | 0.871 | 0.700 | 0.928 | 0.822 | 0.650 | 0.899 |
| 11, 22 | 15 kHz | 0.868 | 0.910 | 0.997 | 0.674 | 0.665 | 0.983 |
| 13, 24 | 30 kHz | 0.847 | 0.976 | 1.000 | 0.606 | 0.839 | 0.997 |

"Propagon" has the receiver that the company describes, which mostly takes interference as noise; "rejecting" has one
that cancels it with its antennas. On average over the eight sets Propagon is 0.01 below the companies for periodic
messages and 0.06 below them for messages at random times; a single set differs by up to 0.17 and 0.27. The study notes
that no calibration between the companies was performed. For the same traffic they differ by up to 0.4: all results of
the study are between 0.85 and 1.00 for periodic messages, and between 0.61 and 1.00 at random times.

## What it shows

From `examples/68_direct_links.py` (3 minutes), saved in [stack-sidelink.json](stack-sidelink.json).

**Listening pays, and so does a good receiver.** 150 cars, 300 bytes 20 times per second, half of the channel in use:

| A car | 100 m | 200 m | 300 m | 400 m | 500 m |
|---|---|---|---|---|---|
| listens, rejects interference | 0.992 | 0.989 | 0.995 | 0.992 | 0.975 |
| listens, takes interference as noise | 0.987 | 0.962 | 0.910 | 0.885 | 0.875 |
| does not listen, rejects interference | 0.992 | 0.985 | 0.988 | 0.984 | 0.966 |
| does not listen, takes interference as noise | 0.904 | 0.815 | 0.765 | 0.739 | 0.704 |

The four antennas of a car can cancel a few signals that they do not want. With receivers that cannot, a car that does
not listen before it chooses loses almost every fourth message at 300 m.

**Say it twice, or ask who has it?** Groups of five cars, 400 bytes ten times per second:

| How | Messages that arrive | Channel in use |
|---|---|---|
| sent once | 99.80 % | 38 % |
| sent twice | 100.00 % | 70 % |
| sent 4 times | 100.00 % | 92 % |
| everybody confirms | 100.00 % | 52 % |
| who misses it complains | 99.83 % | 36 % |

Confirmations are as safe as sending everything twice and take a quarter less of the channel. A receiver can only
complain when it has noticed that it missed something.

**From phone to phone** at 5.9 GHz with 23 dBm and nothing in between:

| Distance | 40 m | 500 m | 1,000 m | 1,500 m | 2,000 m | 3,000 m | 4,500 m | 6,000 m |
|---|---|---|---|---|---|---|---|---|
| Download, Mbit/s | 30.9 | 30.9 | 24.7 | 19.8 | 16.7 | 11.9 | 7.4 | 5.1 |
| Ping next to it, ms | 8.4 | 8.4 | 7.4 | 9.2 | 9.7 | 6.7 | 7.4 | 10.2 |

Both directions at once carry 19.4 and 18.5 Mbit/s.

**A wall for one second.** The sender notices after 24 ms that no answers come, and the link counts as lost. A second
later it tries again, the connection stands after 14 ms, and the download is back at 31 Mbit/s within 0.2 s.

**Apps over a direct link.**

| | Between the phones | Internet of the other phone (500 km) |
|---|---|---|
| web page | 190 ms | 263 ms |
| ping | 7.4 ms | 24.9 ms |
| call, score (1 to 5) | 4.3 | 4.3 |
| game in the cloud, score (1 to 5) | 4.13 | 3.88 |
| video, until it starts | 0.33 s | 0.56 s |
| video, mean quality | 10.5 Mbit/s | 9.2 Mbit/s |

**A video from car to car**, next to the messages of the other 148 cars, takes the channel from 26 to 82 % use, and the
share of the messages that arrive 300 m away falls from 0.990 to 0.960.

## Limits

- Not included: the search for other devices, the messages of the PC5 signalling protocol and the keys (TS 24.587,
  TS 33.536), synchronization signals, power control, relays, resources from a base station (Mode 1), partial sensing
  of devices that save energy, devices that coordinate their choices.
- Synchronization, gain control and channel estimation are ideal. Interference between subcarriers from Doppler shifts
  is left out.
- A block is lost with the probability that information theory gives for its length, 1 dB away from the bound; no
  decoder runs.
- 3GPP leaves thresholds and pool settings to operators, and some choices to the device. The defaults are Propagon's.

## Sources

TS 38.212 V20.0.0, TS 38.213 V19.6.0, TS 38.214 V19.5.0, TS 38.215 V19.4.0, TS 38.321 V19.5.0,
TS 38.322 V19.3.0, TS 38.323 V19.1.0, TS 37.324 V19.0.0, TS 38.331 V19.5.0, TS 38.101-1 V20.1.0, TS 38.306 V19.5.0,
TS 23.287 V20.0.0, TR 37.885 V15.3.0, TR 38.885 V16.0.0; Y. Polyanskiy, H. V. Poor and S. Verdu, "Channel Coding Rate in
the Finite Blocklength Regime", IEEE Trans. Inf. Theory 56(5), 2010; A. S. Akki and F. Haber, "A Statistical Model of
Mobile-to-Mobile Land Communication Channel", IEEE Trans. Veh. Technol. 35(1), 1986. `tools/extract_sl_tables.py` reads
the tables from the documents.
