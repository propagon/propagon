# The network stack: servers at the edge

v4.5 of the [network stack](stack.md) puts servers next to the cells. The way to them is short, but phones move: when
one reaches a cell of another site, its server is suddenly far away. The simulation has the three answers that 5G
gives, with the messages that they need. Computers get queues, and a phone can share its tasks with a server.

| Part | Document | What it does here |
|---|---|---|
| Sites with servers (`EdgeNetwork`, `EdgeSite`) | TS 23.548 V20.0.0 | every app has a server at each site and talks to the one next to its phone |
| Servers that follow a phone (`follow=`) | TS 23.548 Clauses 6.2.3.3, 6.3.3, 6.3.5, 6.3.6, 6.3.7 | a new search by the phone, a server that keeps its address, packets that wait for it, a limit for the delay, a move that an operator orders |
| Messages to the phone (`change_command`, `change_answer`) | TS 24.501 V19.9.0, TS 24.008 V20.2.0 Clause 10.5.6.3 | PDU session modification with the indication to look for the servers again, encoded and with integrity protection |
| Computers (`Processor`, `Computer`) | queueing theory | workers, one queue, tasks of others |
| Shared tasks (`Offload`, `Split`, `network_splits`) | TR 22.874 V18.2.0 Clause 5.1 | pictures to a server, or a neural network of which the phone computes the first layers |

## Quick start

A camera sends ten pictures per second to a server that finds out what is in them. The phone drives from the cells of
one site to those of another, 10 ms away.

```python
import numpy as np
from propagon.stack import DriveTest, EdgeNetwork, EdgeSite, NrCell, Offload, Processor, RadioTrace

t = np.arange(400) / 100
f = np.clip((t - 1) / 2, 0, 1)                                # from the first cell to the second one
levels = RadioTrace(np.stack([-75 - 25 * f, -100 + 25 * f], axis=1))                  # dBm
cells = [NrCell(pci=11, identity=0x110), NrCell(pci=22, identity=0x220)]
edge = EdgeNetwork([EdgeSite("west", cells=[0], computer=Processor(1e12)),
                    EdgeSite("east", cells=[1], computer=Processor(1e12))], between=0.010, follow="rediscover")
camera = Offload(size=50e3, work=5e9, period=0.1, deadline=0.05)
r = DriveTest(cells, traces=[levels], duration=4.0, load=0.0, apps=[camera], internet=edge).run()

a = r.apps["offload"]
a.quality(3.0)                       # after the move: all in time, half of the answers within 21 ms
a.parts(3.0)                         # 15 ms on the way up, 5 ms at the server, 2 ms down
a.changes                            # when the server changed, step by step
```

An `EdgeNetwork` takes the place of the `Internet` in every simulation of the stack. All apps of the
[internet part](stack-internet.md) work with it.

## Three ways to follow a phone

| `follow` | What happens | What the phone notices |
|---|---|---|
| `"stay"` | the server stays where it is | the way gets longer by the distance between the sites |
| `"rediscover"` | the network opens a way to the new site next to the old one and tells the phone to ask for its servers again | new requests go to the new server, over new connections; what is under way ends at the old one |
| `"replace"` | the server moves with its state and gets another address, which the network exchanges in every packet | a pause while the state is under way; packets wait for the server |

`decision` is the time from the arrival of the phone until the network acts (30 ms), `context` what a server has to know
about a phone (1 MB for each app) and `rate` how fast that travels (10 Gbit/s). 3GPP gives no values for them. With
`latency=0.012` a server only moves when the way to it would be longer than 12 ms.

`actions=[(2.0, lambda net: net.relocate("offload", "east"))]` moves the server of an app by hand, for example to a
computer with less to do.

Apps decide for themselves what they do with the news: videos, web pages and shared tasks change over when the new
connection stands, a download goes on with the old server. Your own app overrides `nearer()`.

## Computers

`Processor(speed=1e12, workers=1, load=0.0)` has a speed in operations per second and works on one task per worker;
the others wait. `load` is the share of its time that tasks of others take, which come at random and last `other`
seconds on average. All apps of a site share its computer. Your own app calls `self.compute(work, done)`.

## Tasks that a phone shares

`Offload(size, work, period, deadline)` sends a task to the server every `period` seconds. `splits` lists other ways to do
it: how much the phone computes, how many bytes go up, and how much is left for the server. `network_splits("AlexNet")`
and `network_splits("VGG-16")` have the ways of TR 22.874 to divide a neural network between its layers.

`use=` names one of the ways. With `use="auto"` the phone takes the one with the shortest expected time. It knows its own
processor and learns the rest from the answers; now and then it tries a way with more bytes, up to three tasks in a
row, since TCP needs a few transfers until it is fast.

`transport="udp"` sends each task as a burst of packets, `"tls"` over one connection that stays open. `rows` has the times
of every task, `parts()` says where the time went, `quality()` how many were done within `deadline`.

## Checks

- **Wireshark.** `tools/check_edge_wireshark.py`: 2,000 random messages of the core network with 33,424 values, and the
  packets of a phone that drives there and back with seven apps, 1,775,926 values. Wireshark 4.6 reads the same values,
  finds every checksum right, also where the network has exchanged an address, and no malformed packet.
- **Queues.** The mean waiting times agree with queueing theory (M/M/1, Erlang C) within 6 %.
- **Rates of 3GPP.** TR 22.874 lists the uplink rate that 30 pictures per second need: 36 Mbit/s for whole pictures, 65
  and 41 Mbit/s behind the first and second pooling layer of AlexNet. With 1.25 times as much all pictures arrive in
  time, with 0.9 times as much fewer than one in five.
- **Operations.** The layers of both networks have the numbers of operations of arXiv 1506.02626, and their sums those of
  TR 22.874 (0.72 and 15.5 billion).

## A measured private 5G network

In [arXiv 2403.19729](https://arxiv.org/abs/2403.19729) a drone sends 30 pictures per second over a private 5G network. A
server looks for a person in them and answers with a command: once a server at the site of the base station, once one in
a data centre in Paris. `tools/check_edge_testbed.py` (8 s) repeats it.

| Milliseconds | Server | Mean: measured | Propagon | Median: measured | Propagon | 10 to 90 %: measured | Propagon |
|---|---|---|---|---|---|---|---|
| a picture on its way up | near | 12.6 | 12.3 | 12.1 | 12.4 | 9.5 to 16.7 | 8.3 to 15.5 |
| a picture on its way up | Paris | 25.8 | 25.8 | 25.6 | 25.7 | 23.2 to 28.7 | 23.2 to 28.8 |
| a command on its way down | near | 9.8 | 10.1 | 9.9 | 10.1 | 9.8 to 9.9 | 8.9 to 11.1 |
| a command on its way down | Paris | 22.6 | 22.5 | 22.3 | 22.5 | 22.2 to 24.7 | 20.8 to 23.9 |
| from the picture to the command, with computing | near | 57.4 | 57.5 | 57.1 | 57.8 | 53.3 to 61.9 | 52.8 to 61.7 |
| from the picture to the command, with computing | Paris | 107.0 | 107.1 | 105.6 | 107.3 | 101.7 to 114.0 | 99.8 to 114.0 |

One number was adjusted: the time that this network needs beyond the processing times of 3GPP, 6.2 ms each way, from the
commands of the near server. The way to Paris follows from the pings, and the computing times are the measured ones. The
delays of the pictures and all numbers for Paris are predictions. The pings to the near server do not fit, 11.5 ms
measured and 7.9 with Propagon: a picture and a command of that network take 8 ms longer than its pings would suggest,
for which the paper gives no reason.

## What it shows

From `examples/69_edge_servers.py` (half a minute), saved in [stack-edge.json](stack-edge.json).

**A phone drives away from its server**, to the cell of a site 10 ms away, with pings, tasks and web pages:

| Median, on the old cell / on the new cell | `"stay"` | `"rediscover"` | `"replace"` |
|---|---|---|---|
| ping | 11 / 28 ms | 11 / 8 ms | 11 / 9 ms |
| task of 8 kB with 5 ms of computing | 28 / 46 ms | 28 / 26 ms | 28 / 26 ms |
| web page | 47 / 92 ms | 47 / 54 ms | 47 / 51 ms |

A server that stays costs 20 ms for every round trip. Close to the handover all three have pings of up to 109 ms, since
the signal is weak there. The servers cannot help with that.

**Step by step with `"rediscover"`.** The network sees the phone in the new cell at 2.525 s and takes 30 ms to decide. The
message is at the phone at 2.560 s. The phone's question for the name of the server waits behind other data, and the
answer is there at 2.584 s. The next ping goes to the new server.

**With `"replace"`** the old server stops at 2.556 s, and the new one goes on at 2.567 s. How long it stands still depends
on what it takes along:

| State | The server stands still | Longest ping |
|---|---|---|
| 1 MB | 11 ms | 22 ms |
| 10 MB | 18 ms | 29 ms |
| 50 MB | 50 ms | 61 ms |

No ping is lost, since the packets wait at the new site. A download does not notice, because its packets still queue at
the base station.

**A busy computer nearby or a free one far away?** Tasks of 50 kB with 5 ms of computing, wanted within 50 ms (all times
in ms):

| Computer | Way up | Queue | Computing | Way down | Together | In time |
|---|---|---|---|---|---|---|
| nearby, free | 16.2 | 0.0 | 5 | 2.0 | 23.2 ms | 100 % |
| 20 ms farther away, free | 36.2 | 0.0 | 5 | 22.0 | 63.2 ms | 0 % |
| nearby, 50 % busy with other tasks | 16.2 | 9.3 | 5 | 2.1 | 32.6 ms | 89 % |
| nearby, 80 % busy with other tasks | 16.2 | 35.3 | 5 | 2.2 | 58.7 ms | 54 % |
| nearby, 95 % busy with other tasks | 16.2 | 153.4 | 5 | 2.2 | 176.8 ms | 16 % |

Half busy, the near computer is still the better choice; at 80 % almost every second answer comes too late. When an
operator moves the server from a computer that is 95 % busy to a free one 5 ms away, the time in the queue falls from
202 ms to 0.

**Who computes the neural network?** AlexNet, ten pictures per second, a phone with 10 billion multiplications per second
and a server with a hundred times as many. Median time until the phone knows what is in the picture, in ms:

| Uplink, Mbit/s | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|
| the server does everything | 665 | 280 | 152 | 90 | 52 | 40 |
| the phone computes up to the last pooling layer | 179 | 129 | 111 | 104 | 99 | 96 |
| the phone does everything | 72 | 72 | 72 | 72 | 72 | 72 |
| `use="auto"` | 72 | 72 | 72 | 72 | 52 | 40 |

Between 20 and 50 Mbit/s it becomes better to send the picture. Sharing never wins here: up to the last pooling layer the
phone has done nine tenths of the work, and could as well do the rest.

**TCP does not like pauses.** A picture of 150 kB over 100 Mbit/s takes 40 ms if ten come per second, but 105 ms if one
comes per second, because TCP starts with a small window again after every pause. As a burst of UDP packets it takes
37 ms both times.

## Limits

- IPv4 only. The phone keeps its address when the server changes (a branching point close to the cell); a new session
  with a new address is not included.
- The network knows where the servers are. The messages between an application and the core network (TS 23.548 Clause
  6.3.7, TS 23.558) and their time are part of `decision`.
- Phones ask for a name every time and do not keep the answers (no DNS cache).
- Computers work first come, first served. Tasks are not put together in batches, and energy is not counted.
- What a split does to the accuracy of a neural network is not modelled.
- The rule of `"auto"` and the defaults of `decision`, `context` and `rate` are Propagon's own assumptions.

## Sources

TS 23.548 V20.0.0; TS 23.501 V20.4.0, Table 5.7.4-1; TS 24.501 V19.9.0; TS 24.008 V20.2.0; TS 22.261 V20.8.1; TR 22.874
V18.2.0; D. Candal-Ventureira et al., "Is the edge really necessary for drone computing offloading? An experimental
assessment in carrier-grade 5G operator networks", Software: Practice and Experience 53, 2023, arXiv 2403.19729;
K. Simonyan and A. Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition", arXiv 1409.1556;
S. Han et al., "Learning both Weights and Connections for Efficient Neural Networks", arXiv 1506.02626.
`tools/extract_edge_tables.py` reads the tables from the 3GPP documents.
