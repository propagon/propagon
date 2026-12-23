# The network stack: real programs in real time

v4.6 of the [network stack](stack.md) runs at the speed of your clock and takes packets from outside. A browser, `ping`
or your own program sends its packets through the simulated phone, over the simulated radio, and notices what a
user would: the delay, the queue behind a download, the gap of a handover.

| Part | What it does |
|---|---|
| `Emulation` | runs a `ProtocolBench` or `DriveTest` in real time and carries packets between its ports |
| `NetworkSpace` | a computer inside this one (Linux), in which any program runs on the simulated phone or server |
| `Proxy` | a SOCKS5 and HTTP proxy: a browser on any system reaches the Internet through the simulated phone |
| `TunPort`, `UdpPort`, `Port` | a network device of this computer, IP packets in UDP datagrams, or functions of your own |
| `PacketFilter` | gives a service a bearer of its own (TS 23.501 Clause 5.7.6) |
| `propagon emulate` | all of this from the command line |
| `RemoteRic`, `RicServer` | an O-RAN controller in another program, over TCP or SCTP |
| `Outside` | the simulation step by step, with packets from another program or simulator |
| `propagon.realtime` | the clock, the pacing and the record of delays, for loops of your own |

## Quick start

**A browser, on any system.** Start the network, then set the proxy of the browser to `127.0.0.1`, port 1080:

```bash
propagon emulate --proxy 1080 --down 20 --up 5
chromium --proxy-server=socks5://127.0.0.1:1080        # or in the settings of the browser
```

**Any program, on Linux.** The phone is 10.45.0.2, the server 10.45.0.1:

```bash
propagon emulate --server "python3 -m http.server 80" --phone "curl -O http://10.45.0.1/file" --pcap phone.pcap
propagon emulate --server "iperf3 -s" --phone "iperf3 -c 10.45.0.1 -R" --down 50
```

**From Python**, with any radio that the stack can simulate:

```python
from propagon.stack import DriveTest, Emulation, NetworkSpace, NrCell, PacketFilter, RadioTrace
import numpy as np

way = np.linspace(-80, -115, 1000)                                     # from one cell to the other in 10 s
drive = DriveTest([NrCell(pci=1), NrCell(pci=2, identity=17)], duration=10.0,
                  traces=[RadioTrace(np.stack([way, way[::-1]], axis=1))])
with NetworkSpace("10.45.0.2") as phone, NetworkSpace("10.45.0.1") as server:
    with Emulation(drive, [phone.port], server.port, [PacketFilter(1, "udp", 5004)], capture=True) as e:
        phone.run(["ping", "-i", "0.02", "-c", "400", "10.45.0.1"])
e.result.moves()                     # the handover, as after every DriveTest
e.counts[0, "DL"].summary()          # packets and delays
e.pace.late.summary()                # how punctual the slots were
e.write_pcap("phone.pcap")           # for Wireshark
```

What the radio simulates by itself goes on: applications of other phones, traffic, sleeping phones, slices and
controllers.

## Where the packets come from

`Emulation(radio, phones, server)` has a port for every phone and one for the other end. `server` can also be a
dictionary, `{"10.45.0.1": a, "0.0.0.0/0": b}`. Phones reach each other, too.

| Port | Systems | Rights |
|---|---|---|
| `NetworkSpace(address).port` | Linux | none where the system allows user namespaces, otherwise root |
| `TunPort()` | Linux | root |
| `Proxy().phones`, `.server` | all | none |
| `UdpPort()` | all | none |
| `Port(deliver)`, `port.send(packet)` | all | none |

- **Network namespaces.** `phone.run([...])` and `phone.popen([...])` start a program that sees one network device, which
  leads into the simulation, and nothing else. Without root this needs user namespaces and a `/dev/net/tun` that
  everybody may open. Ubuntu 24.04 denies the necessary rights to programs without an AppArmor profile
  (`kernel.apparmor_restrict_unprivileged_userns`); use `sudo` there.
- **Proxy.** The connection of the browser ends at the proxy. From there the data crosses the simulated network over
  Propagon's own TCP, from phone to server, and goes on over a connection of this computer. Names are looked up through
  the simulated network as well. If the network is slow, the browser has to wait, as with a real phone. Phone `u`
  listens on `port + u`. `proxy.resolve` and `proxy.reach` can be replaced, for example with a web site of your own.
- **Safety.** By default the proxy, `UdpPort` and `RicServer` only listen to programs on the same computer. They have no
  password. Whoever opens them with another address (`--listen 0.0.0.0`) opens them to everybody in that network.

## Services with their own bearer

Without a filter all packets of a phone share the default bearer (5QI 9). `PacketFilter(1, "udp", 5004)` sends the
packets of a call through a bearer with 5QI 1; `port`, `phone_port`, `address`, `protocol` and `dscp` choose the packets,
and the first filter that fits counts. On the command line: `--filter 1,udp,5004`.

## Time

The simulation of a slot has to be ready before the next slot begins. `Emulation` waits for the time of each slot,
takes the packets that have come until then, and hands over arriving packets at the moment at which they arrive.

- `e.pace.late` has the delay of every slot against the clock, `e.release` that of every packet.
- A computer that is late works without pauses until it has caught up. When it is more than `limit` (0.1 s) behind, the
  simulated time stands still for a moment: `e.pace.slips`. Results stay right as a simulation, but the programs
  notice a pause.
- The load depends on the rate, not on the bandwidth: an idle cell takes 5 µs per slot of 0.5 ms.

`VirtualClock` instead of the default `WallClock` runs as fast as the computer can, with the same results every time.
That suits tests in which ports of your own send the packets.

## A controller in another program

```python
# program 1: the controller
from propagon.oran import RicServer, SliceAssurance
RicServer([SliceAssurance()], ("127.0.0.1", 36421)).serve(60)

# program 2: the network
from propagon.oran import RemoteRic
radio = ProtocolBench(..., slices=slices, ric=RemoteRic(("127.0.0.1", 36421)))
with Emulation(radio, ...): ...
```

The messages are those of [the simulated controller](stack-oran.md), E2AP v04.00 in aligned PER. With
`transport="sctp"` they travel as TS 104 038 wants it, each in one SCTP message with the payload protocol identifier 70.
Over `"tcp"`, for systems without SCTP, each one has its length in four bytes in front; that is Propagon's own format.

Neither end stops when the other one sends something that makes no sense: it answers with an Error Indication, and
`RicServer.strange` counts those messages. A base station that sets up again replaces its old connection, and one that
lacks a function which an xApp asks for refuses the subscription.

## Your own loop

`Outside` is the simulation without a clock. Another program decides how far it runs and hands over packets at
any time:

```python
from propagon.stack import Outside, ProtocolBench

net = Outside(ProtocolBench(duration=60.0), {"data": 9}, on_packet=lambda user, way, packet, time, delay: ...)
net.send(0, "UL", packet)            # now, or at=...
net.advance(0.1)                     # everything up to 0.1 s
result = net.finish()
```

The demo on [propagon.github.io/stack](https://propagon.github.io/stack/#pointer-demo) works like this: with every
picture of the screen it sends the position of the pointer and advances the network to the time of the clock.

## Checks

`tools/check_emulation.py` (two minutes, Linux) compares real programs in the emulation with the simulation alone, which
knows no real time. The numbers are in [stack-emulation.json](stack-emulation.json).

- **The same packets again.** 9,223 packets of an `iperf3` run were recorded with the times at which they entered, and
  sent through a simulation without a clock: the same bytes come out at the same times, without one difference.
- **ping**, 150 answers: 10, 50 and 90 % of the round trips take at most 13.8, 16.2 and 18.1 ms; in the simulation
  13.9, 16.3 and 18.1 ms.
- **UDP**, 20 Mbit/s with `iperf3`: no packet lost; half of the packets cross the radio in 1.2 ms and 99 % in
  4.1 ms; in the simulation 1.3 and 4.2 ms.
- **TCP** of the Linux kernel against Propagon's TCP in the simulation, three runs for each rate:

| Peak of the cell | Simulation | Linux in the emulation | 99 % of the packets at most this late |
|---|---|---|---|
| 5 Mbit/s | 4.17 Mbit/s | 4.19, 4.19, 4.19 Mbit/s | 0.1, 0.1, 0.1 ms |
| 20 Mbit/s | 16.9 Mbit/s | 17.0, 17.0, 17.0 Mbit/s | 12.4, 0.2, 1.5 ms |
| 50 Mbit/s | 42.2 Mbit/s | 42.6, 42.6, 42.6 Mbit/s | 1.1, 0.2, 0.6 ms |
| 100 Mbit/s | 84.1 Mbit/s | 76.6, 59.8, 84.7 Mbit/s | 17.2, 17.6, 1.8 ms |
| 200 Mbit/s | 164.6 Mbit/s | 118.5, 112.9, 103.8 Mbit/s | 30.5, 34.3, 22.6 ms |

  Up to 50 Mbit/s all runs agree within about 1 %. From 100 Mbit/s on, the computer decides. This one is a virtual machine
  with 4 processors that shares its hardware with others: the speed of an empty loop changed between 21 and
  40 million rounds per second during the check. Run the tool on yours to see what it can do.
- **Capture.** `tshark` 4.2 reads the file of a download with 15,318 packets, with no malformed packet and no wrong
  checksum.
- **SCTP**, with Linux 6.8 in a virtual machine: 1,513 messages of 1 to 200,000 bytes arrive unchanged and in order,
  and a controller steers the shares of three slices as over TCP. All 79 messages of that run are SCTP messages of
  their own with the payload protocol identifier 70.
- **Browser.** Chromium loads a page with 3 MB through the proxy, as SOCKS5 and as HTTP proxy. `curl` gets the same bytes
  from four sites of the real Internet (HTTPS, HTTP/2) with the simulated phone in between and without it.

## What it shows

From `examples/70_real_time_emulation.py` (half a minute), with programs of Linux:

| | |
|---|---|
| a packet of a call next to a download, in the same queue | 16 or 27 ms, depending on how the download begins (95 %: 21 or 32 ms) |
| the same with a bearer of its own | 3 ms (95 %: 4 ms) |
| handover while packets arrive every 10 ms | 48 ms without a connection; half of the packets take 2.4 ms, the slowest 57 ms |
| a web page of 400 kB through the proxy, at 5 and 40 Mbit/s | 0.80 and 0.15 s |

## Limits

- IPv4 only. The proxy carries TCP only, so a browser uses HTTP/2 instead of HTTP/3.
- The rate that a computer can keep up with: 50 Mbit/s for sure on the computer above, less with many phones or with
  `DriveTest`. Programs in the emulation need processors, too.
- `StackSimulation` has no real-time mode, since the channels of a whole network take longer than real time.
- The operating system decides when a program runs. Single slots begin a few milliseconds late, on a
  shared computer up to 20 ms.
- Over SCTP a message can be as large as the send buffer of the system, 212,992 bytes on Linux if nobody has changed
  it. A connection to a controller that is lost is not made again.
- An `Emulation` has not been tried with a controller other than Propagon's.
