# The network stack: Internet and applications

v4.3 of the [network stack](stack.md) puts something to do on the phones. They open web pages, stream
videos, make calls, play games in the cloud and load files. Every packet of these applications is a real
IP packet that crosses the 5G protocols, the simulated radio, the core network and the Internet to a
server and back, and TCP reacts to what happens on the way.

| Part | Specification | What it does here |
|---|---|---|
| IP, UDP, ICMP | RFC 791, 768, 792 | headers, checksums, echo requests |
| TCP | RFC 9293, 7323, 2018, 2883, 6298, 6937, 8985 | connections, time stamps, selective acknowledgements, loss detection by time (RACK-TLP), proportional rate reduction, pacing |
| Congestion control | RFC 8312 (CUBIC), BBR version 1, RFC 5681 (Reno), RFC 8257 with RFC 9331 (L4S) | how much data may be on the way |
| Queues of the bearers | RFC 8289 (CoDel), RFC 9332 (L4S marks), a limit in bytes | how long packets wait in front of the radio |
| Names and encryption | RFC 1035 (DNS), RFC 8446 (TLS 1.3) | the messages and records in their real format and size, without real keys |
| Voice and video packets | RFC 3550 (RTP) | numbers, time stamps, markers |
| Core network and Internet | TS 23.501, ITU-T G.826, G.114 | the delay to a server at a given distance, jitter, loss, narrow links |
| Quality | ITU-T G.107, G.107.1, G.107.2, G.113, G.1030, G.1072 | a mean opinion score for calls, web pages and games |

## Quick start

```python
from propagon.stack import (Call, Download, Internet, Ping, ProtocolBench, QueueConfig, TcpConfig, Video,
                            WebPage, bearer_for, write_ip_pcap)

# one phone opens a web page, 2000 km from the server
r = ProtocolBench(apps=[WebPage(main=30_000, objects=[20_000] * 20)], duration=3.0,
                  internet=Internet(distance_km=2000), stack=dict(capture=True)).run()
web = r.apps["web"]
web.load_time, web.mos                 # seconds from the click to the last byte; what a user thinks of it
web.rows                               # name lookup, connection, keys, first and last byte of every object
write_ip_pcap("page.pcap", r.driver)   # what a capture on the phone shows, for Wireshark

# two phones: a call and a download on the first one, a video on the second one
apps = [Call(), Download(tcp=TcpConfig("bbr")), Video(user=1)]
r = ProtocolBench(apps=apps, n_users=2, duration=8.0, scheduler="qos").run()
r.apps["call"].quality("DL")           # delay from mouth to ear, lost and late speech, MOS
r.apps["download"].goodput() / 1e6     # Mbit/s
r.apps["video"].summary()              # start, stalls, mean bit rate, changes of the quality

# a queue in front of the radio that does not grow
short = bearer_for(9, queue=QueueConfig(aqm="codel"))
r = ProtocolBench(apps=[Download(qos=short), Ping(qos=short)], duration=5.0).run()
r.apps["ping"].rtt                     # round-trip times in seconds
```

The same `apps` and `internet` work in `StackSimulation`, the network simulation with interference and
antennas, and in `DriveTest`, where phones move from cell to cell. Traffic tables (`Packets`) and
applications can run side by side. The simulation works on copies: the results are in `result.apps`, by
name or by kind (`"web"`, `"web 2"`).

## The applications

| Class | What it does | Settings | Results |
|---|---|---|---|
| `WebPage` | looks up the name, opens a TCP connection with TLS 1.3, loads the page and what is embedded in it | `main`, `objects`, `http` (2 or 1), `pages`, `reading` | `load_time`, `loads`, `rows`, `mos` |
| `Video` | loads segment after segment in the best quality that the connection carries | `ladder`, `segment`, `ahead`, `enough`, `safety` | `startup`, `stalls`, `segments`, `buffer(t)`, `average_rate`, `switches` |
| `Call` | both sides talk and pause; the listener has a playout buffer | `codec`, `users`, `jitter` | `quality("DL")`, `heard("DL")` |
| `Game` | the server sends 60 pictures per second, the phone sends what the player does | `rate`, `frame_rate`, `size` | `quality()`, `frames` |
| `Download`, `Upload` | one file over TCP | `size`, `tcp` | `goodput()`, `finished`, `rate()`, `sender.stats` |
| `Ping` | echo requests | `interval`, `size` | `rtt` |

Every application has a `user`, a `start`, a `qos` (5QI or `BearerConfig`), and it can have its own
`internet` and `tcp`. Applications with the same `qos` share a radio bearer and its queue. By default a
call uses 5QI 1, a game 5QI 7 and everything else 5QI 9.

Without `objects`, every page is drawn from the web model of the 3GPP evaluations (R1-070674): about
56 kbytes on average, which is small for today. The voice model comes from the same document, the game
from TR 38.838 and the video rates from TR 26.925.

A new application is a class with a method `begin`:

```python
from dataclasses import dataclass
from propagon.stack import App, ProtocolBench

@dataclass(kw_only=True)
class Sensor(App):
    """Sends a reading of 40 bytes over UDP every ten seconds and notes when the answer is there."""
    kind = "sensor"

    def begin(self):
        self.sent, self.answers = [], []
        self.server.udp[7000] = lambda address, port, data: self.server.send_udp(7000, address, port, b"ok")
        self.phone.udp[7000] = lambda address, port, data: self.answers.append(self.clock.now)
        self.reading()

    def reading(self):
        self.sent.append(self.clock.now)
        self.phone.send_udp(7000, self.server.address, 7000, bytes(40))
        self.clock.at(self.clock.now + 10.0, self.reading)

r = ProtocolBench(apps=[Sensor(start=1.0)], duration=60.0).run()
s = r.apps["sensor"]
[round(1e3 * (b - a), 1) for a, b in zip(s.sent, s.answers)]     # milliseconds
```

## The way to the server

`Internet(distance_km=500, core_delay=0.005, jitter=0.0, loss=0.0, rate=math.inf)` describes one way
from the base station to a server. The delay has two parts: `core_delay` for the core network of the
operator (TS 23.501 plans with 1 to 20 ms, by service), and the cable. The cable is longer than the
distance (1.5 times below 1000 km, 1.25 times above 1200 km, ITU-T G.826) and takes 5 µs per kilometre
(ITU-T G.114). The default gives 8.75 ms one way. `Internet(0, core_delay=0.0)` is a server at the
base station.

`rate` and `queue` put a narrow link on the way, `loss` and `jitter` make it a bad one, and `mark` lets
its router set congestion marks. The phones have addresses from 10.45.0.0/16, the servers from
198.18.0.0/15, the range for tests (RFC 2544). Packets are at most 1,358 bytes long, because the core
network puts them into a tunnel (TS 23.501 Clause 5.6.10.4), and TCP segments carry up to 1,306 bytes
of data with time stamps.

## TCP

`TcpConfig` has the settings of a connection end. The defaults are those of Linux: CUBIC, ten segments in
the first window, a retransmission timeout of at least 200 ms, an acknowledgement for every second
segment. `TcpConfig("cubic")`, `"bbr"`, `"reno"` and `"l4s"` choose the congestion control:

- **CUBIC** is the default of Linux, Windows and Apple's systems. It fills the queue in front of the
  slowest link until a packet is lost, unless something keeps the queue short.
- **BBR** measures the rate and the shortest round-trip time of the path and keeps about two
  bandwidth-delay products on the way, whatever is lost.
- **Reno** is the standard algorithm, the reference for formulas and fairness.
- **L4S** needs a network that marks packets early. It then keeps the queue at a few milliseconds.

`TcpEndpoint` is one end of a connection and works without the rest: give it a clock, an output and a
peer. `tools/check_linux_tcp.py` lets it talk to the Linux kernel.

## The queue in front of the radio

A download sends faster than the radio, so a queue grows at the base station. `QueueConfig` says what
happens with it: `limit` (bytes, more are dropped), `aqm="codel"` (packets that waited too long are
dropped or marked at the head of the queue, 5 ms and 100 ms as in RFC 8289) and `aqm="l4s"` (packets
of L4S senders are marked with a probability that rises from 0 at 5 ms to 1 at 15 ms, Propagon's own
setting for a TDD radio). Without a `QueueConfig` the queue has no limit, as before.

```python
bearer_for(9, queue=QueueConfig(limit=500_000))
bearer_for(9, queue=QueueConfig(aqm="codel", target=0.010))
bearer_for(9, queue=QueueConfig(aqm="l4s"))              # with TcpConfig("l4s") at the senders
```

## Quality for people

The mean opinion score (MOS) runs from 1 (bad) to 5 (excellent).

| Function | Model | Needs |
|---|---|---|
| `call_quality(delay, loss, codec)` | E-model, ITU-T G.107 (narrowband), G.107.1 (wideband), G.107.2 (full band), codec values of G.113 | delay from mouth to ear, lost speech, codec |
| `web_quality(waiting, longest)` | ITU-T G.1030 | time to load the page, the longest time that users expect (6 s) |
| `gaming_quality(rate, delay, shown=...)` | ITU-T G.1072 | video rate, round trip, pictures that were shown |

`JitterBuffer` is the playout buffer of a call: it follows the delays of the last 250 packets, so that
0.5 % of them would have come too late, with a margin of 4 ms. For video there is no score: the standard model
(ITU-T P.1203) comes with patent notices. `Video` reports the measures of TS 26.247 instead: initial delay,
stalls, bit rates.

## Checks

- **The Linux kernel.** `tools/check_linux_tcp.py talk` connects Propagon's TCP to the kernel's through a
  virtual network card, over a path that loses and reorders packets. In all 8 transfers, in both
  directions and with all options, every byte arrives. `compare` runs the same transfers between two
  kernels and in the simulator; see the table below.
- **Wireshark.** `tools/check_wireshark.py` captures all applications at the phone and at the server: 9,995
  packets, 139,178 header values, no difference, no wrong checksum. Wireshark follows the retransmissions,
  puts the TLS records together, and reads the DNS, RTP and ICMP messages
  ([stack-wireshark.json](stack-wireshark.json)).
- **Standards.** The tests replay the examples of the RFCs: selective acknowledgements (RFC 2018 Section 7),
  proportional rate reduction (RFC 6937), the drop times of CoDel (RFC 8289).
- **Playout buffer.** `tools/check_jitter_buffer.py` plays the six recorded delay series of TS 26.114. The
  buffer has to lose less than 1 % of the packets, and may keep them at most 60 ms longer than the
  reference algorithm, which knows the future, for 90 % of them. It meets both for all six:

| Delay series | Lost by the buffer | Within the limit | Mean time in the buffer | Reference |
|---|---|---|---|---|
| 1 | 0.08 % | 100 % | 23.5 ms | 27.6 ms |
| 2 | 0.69 % | 100 % | 47.3 ms | 55.8 ms |
| 3 | 0.40 % | 100 % | 35.6 ms | 40.2 ms |
| 4 | 0.84 % | 100 % | 55.3 ms | 64.0 ms |
| 5 | 0.63 % | 99.9 % | 93.1 ms | 97.8 ms |
| 6 | 0.80 % | 95.2 % | 38.8 ms | 48.0 ms |

## Published numbers

The values of this section and the next come from `examples/65_internet_and_applications.py` (about 4
minutes), saved in [stack-internet.json](stack-internet.json), and from the tools above.

**The TCP of Linux.** Transfers of 15 s, Linux / Propagon, with the window and the round-trip time over the
time in [stack-linux-tcp.json](stack-linux-tcp.json):

| Path | Control | Goodput, Mbit/s | Mean round trip, ms | Sent again |
|---|---|---|---|---|
| 20 Mbit/s, 40 ms, queue of one BDP | Reno | 19.1 / 19.1 | 61 / 62 | 142 / 143 |
| 20 Mbit/s, 40 ms, queue of one BDP | CUBIC | 19.1 / 19.1 | 70 / 69 | 10 / 10 |
| 20 Mbit/s, 40 ms, queue of one BDP | BBR | 18.8 / 18.8 | 55 / 46 | 169 / 147 |
| 20 Mbit/s, 40 ms, queue of five BDP | Reno | 19.1 / 19.1 | 152 / 155 | 409 / 403 |
| 20 Mbit/s, 40 ms, queue of five BDP | CUBIC | 19.1 / 19.1 | 185 / 184 | 27 / 25 |
| 20 Mbit/s, 40 ms, queue of five BDP | BBR | 18.8 / 18.8 | 63 / 47 | 0 / 0 |
| 20 Mbit/s, 40 ms, short queue, 0.5 % loss | Reno | 4.0 / 4.1 | 43 / 43 | 34 / 36 |
| 20 Mbit/s, 40 ms, short queue, 0.5 % loss | CUBIC | 3.8 / 3.9 | 43 / 43 | 32 / 34 |
| 20 Mbit/s, 40 ms, short queue, 0.5 % loss | BBR | 18.8 / 18.8 | 46 / 45 | 421 / 401 |
| 8 Mbit/s, 100 ms, queue of one BDP | Reno | 7.6 / 7.6 | 150 / 151 | 137 / 140 |
| 8 Mbit/s, 100 ms, queue of one BDP | CUBIC | 7.6 / 7.6 | 172 / 173 | 13 / 57 |
| 8 Mbit/s, 100 ms, queue of one BDP | BBR | 7.4 / 7.4 | 117 / 118 | 137 / 135 |

Two differences come from the clock, which is exact in the simulator and not in a computer. BBR keeps a
queue that is up to 16 ms shorter; a random delay of 0.1 to 0.3 ms per packet makes it as long as with Linux.
And at 8 Mbit/s the slow start of CUBIC ends one round trip earlier or later, which decides about some 40
packets. That changes from run to run with Linux too, which sent 13, 50 and 13 packets again in three runs.

**The windows of CUBIC.** RFC 8312 lists the average window (segments) when one of so many packets is lost:

| Lost packets | Standard TCP | CUBIC, 100 ms | CUBIC, 10 ms |
|---|---|---|---|
| 1 in 100 | 12 / 12 | 12 / 11 | 12 / 11 |
| 1 in 1,000 | 38 / 38 | 38 / 39 | 38 / 37 |
| 1 in 10,000 | 120 / 122 | 187 / 192 | 120 / 121 |
| 1 in 100,000 | 379 / 387 | 1,054 / 1,009 | 379 / 386 |
| 1 in 1,000,000 | 1,200 / 1,224 | 5,926 / 5,459 | 1,200 / 1,276 |
| 1 in 10,000,000 |  | 33,325 / 32,521 | 5,926 / 5,919 |
| 1 in 100,000,000 |  | 187,400 / 175,481 | 33,325 / 33,144 |

**Random losses.** Reno against the equation of RFC 5348 (segments per second, 40 ms):

| Losses | RFC 5348 | Propagon |
|---|---|---|
| 0.3 % | 544 | 589 |
| 1 % | 281 | 296 |
| 3 % | 138 | 159 |

With many losses the simulated connection is faster: selective acknowledgements avoid timeouts, which the
equation counts.

**A web page.** ITU-T G.1030 Clause I.6 works out an example by hand: 26 ms for the name, 73 ms round trip,
1 Mbit over a link of 3 Mbit/s. The Recommendation gets 0.553 s, the simulation 0.565 s.

**Quality.** The rating and the score of the E-model agree with ITU-T G.107 (93.2 without impairments, Table
B.1 for the scores).

## What it shows

**One web page**, 30 kB with 20 objects of 20 kB each, 500 km from the server, in a cell with 50 Mbit/s:
the name takes 18 ms, the connection is open after 44 ms, encrypted after 71 ms, the page is there after
130 ms. The browser needs 130 ms more to read it before it asks for the objects, and everything is there
after 434 ms. On a phone that has no radio connection yet it takes 489 ms.

| Server | HTTP/2 | HTTP/1.1 | MOS, HTTP/2 |
|---|---|---|---|
| at the core network | 364 ms | 381 ms | 4.61 |
| 500 km | 434 ms | 452 ms | 4.39 |
| 2,000 km | 521 ms | 632 ms | 4.15 |
| 8,000 km | 1,121 ms | 1,382 ms | 3.16 |

| Cell | Time (500 km, HTTP/2) | MOS |
|---|---|---|
| 2 Mbit/s | 2,252 ms | 2.26 |
| 5 Mbit/s | 1,028 ms | 3.28 |
| 20 Mbit/s | 474 ms | 4.27 |
| 100 Mbit/s | 368 ms | 4.6 |
| 400 Mbit/s | 358 ms | 4.64 |

**The queue in front of the radio.** A download and a ping share a bearer at 30 Mbit/s:

| Control | Queue | Download | Ping: 5 %, median, 95 % | Sent again |
|---|---|---|---|---|
| Reno | no limit | 28.5 Mbit/s | 1,751, 1,761, 1,770 ms | 0 |
| CUBIC | no limit | 28.6 Mbit/s | 170, 297, 418 ms | 0 |
| CUBIC | 500 kB | 28.5 Mbit/s | 111, 128, 156 ms | 29 |
| CUBIC | CoDel | 27.4 Mbit/s | 25, 30, 34 ms | 7 |
| BBR | no limit | 28.7 Mbit/s | 45, 51, 57 ms | 0 |
| BBR | CoDel | 28.7 Mbit/s | 29, 41, 58 ms | 374 |
| L4S | L4S marks | 28.0 Mbit/s | 25, 28, 32 ms | 0 |

Reno fills the receive window of 6 MB: every other packet waits 1.8 s. CoDel costs 4 % of the speed and
brings the ping down to 30 ms.

**A call and a game next to that download:**

| Case | Call: mouth to ear | Speech too late | Call, MOS | Game: round trip | Game, MOS | Download |
|---|---|---|---|---|---|---|
| alone | 68 ms | 0.0 % | 4.3 | 31 ms | 3.8 | - |
| own bearers | 68 ms | 0.0 % | 4.3 | 28 ms | 3.8 | 18.6 Mbit/s |
| one bearer | 295 ms | 12.3 % | 1.8 | 353 ms | 1.6 | 19.1 Mbit/s |
| one bearer, CoDel | 93 ms | 0.0 % | 4.3 | 35 ms | 3.6 | 18.0 Mbit/s |
| one bearer, L4S | 78 ms | 0.0 % | 4.3 | 32 ms | 3.8 | 17.3 Mbit/s |

Bearers of their own solve the problem, if the network knows what is urgent. A short queue solves it without
that knowledge.

**How far away the server may be:**

| Server | Call: mouth to ear | Call, MOS | Game: round trip | Game, MOS |
|---|---|---|---|---|
| at the core network | 66 ms | 4.3 | 23 ms | 4.1 |
| 500 km | 69 ms | 4.3 | 31 ms | 4.1 |
| 2,000 km | 79 ms | 4.3 | 48 ms | 4.0 |
| 5,000 km | 97 ms | 4.3 | 86 ms | 3.8 |
| 10,000 km | 129 ms | 4.3 | 148 ms | 3.2 |
| 15,000 km | 159 ms | 4.3 | 210 ms | 2.7 |

The delay of a call has room for the other side of the Earth. The score of a game falls with every
kilometre and has lost almost a point at 10,000 km.

**A video through a dead spot**, 10 MHz at 800 MHz. The signal falls for 5 s, stays low for 15 s and comes
back. How much video does the phone have in store?

| Signal falls by | In store | Stalls | Picture stands still | Mean bit rate | Quality changes |
|---|---|---|---|---|---|
| 38 dB | 8 s | 2 | 3.8 s | 3.5 Mbit/s | 5 |
| 38 dB | 15 s | 1 | 0.3 s | 5.3 Mbit/s | 8 |
| 38 dB | 30 s | 0 | 0 s | 6.7 Mbit/s | 4 |
| 60 dB | 8 s | 1 | 16.8 s | 2.8 Mbit/s | 2 |
| 60 dB | 30 s | 0 | 0 s | 6.5 Mbit/s | 4 |

**In a car.** A call and a download while the phone changes its cell:

| Case | Interruption | Speech lost | Call, MOS | Download | Sent again |
|---|---|---|---|---|---|
| handover | 48 ms | 0.0 % | 4.3 | 143 Mbit/s | 0 |
| link lost | 294 ms | 6.4 % | 3.0 | 75 Mbit/s | 12 |

**A network of 21 cells** (UMa at 4 GHz, 63 phones) that all open the page at the same time:

| Frame | Fastest 5 % | Median | Slowest 5 % |
|---|---|---|---|
| TDD DDDSU | 346 ms | 418 ms | 496 ms |
| SBFD XXXXU | 344 ms | 402 ms | 477 ms |

A web page is made of round trips. Subband full duplex has uplink in every slot, so the requests and
acknowledgements wait a little less.

## Limits

- Every packet is computed, so the time goes with the amount of data: on one core of a cloud computer, a second of
  a download takes 0.5 s at 30 Mbit/s and 1.1 s at 100 Mbit/s, of a video at 10 Mbit/s 0.3 s, of a call 0.02 s.
- Not simulated: QUIC and HTTP/3, IPv6, header compression (ROHC), registration and session set-up in the
  core network, calls between two phones of the simulation.
- A TCP connection has no accurate ECN feedback (RFC 9768), urgent data, keep-alive or fast open. BBR is
  version 1, without its detection of traffic policers.
- Servers, routers and phones take no time of their own, except `thinking` and `parsing` of a web page. The
  name server belongs to the operator and always knows the answer.
- The sizes that depend on the site are assumptions: 3,000 bytes for the certificate, 400 bytes for a
  request, 2,000 bytes for the list of a video. The rule that picks the video quality, the playout buffer
  and the marking ramp of L4S are Propagon's own.
- A bearer has one queue. The two queues of RFC 9332, for L4S and for classic traffic, need two bearers.
- The scores are averages over people and services of the experiments behind them. G.1030 is for a page and a
  waiting time that people expect, G.1072 for video with H.264 up to 1080p, with an error of about 0.5.
- Data between base station and server are never lost by themselves (`loss=0`), and a phone keeps its
  address and its server when it changes the cell.

## Sources

RFC 768, 791, 792, 1035, 2018, 2544, 2883, 3168, 3550, 5348, 5681, 6298, 6928, 6937, 7323, 8257, 8289, 8312,
8446, 8985, 9293, 9330, 9331, 9332; N. Cardwell et al., "BBR: Congestion-Based Congestion Control", ACM Queue
14(5), 2016; S. Ha, I. Rhee, "Taming the elephants: New TCP slow start", Computer Networks 55(9), 2011;
ITU-T G.107, G.107.1, G.107.2, G.113, G.114, G.826, G.1030, G.1072; TS 23.501 V19.9.0, TS 26.114 V19.3.0,
TS 26.247, TR 26.925, TR 38.838, R1-070674.
