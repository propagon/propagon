# Co-simulation: ns-3, OMNeT++ and simulators of your own

ns-3 and OMNeT++ simulate networks: applications, routers, cables, Wi-Fi. Propagon simulates radio channels and the 5G
radio network. `propagon.cosim` (v5.0) runs them at the same time, with one clock. The other simulator asks Propagon for

- the **channel** between any two of its nodes while they move: ray-traced in a scene or a city, or from TR 38.901 and
  the other scenarios of Propagon;
- a **5G network** that carries its IP packets, with everything of the [network stack](stack.md): scheduling,
  retransmissions, handovers, slices, controllers.

| Part | For |
|---|---|
| [`propagon cosim ns3`](cosim-ns3.md) | ns-3 3.49, also with 5G-LENA: loss, delay and channel matrices, and phones of a 5G network |
| [`propagon cosim omnetpp`](cosim-omnetpp.md) | OMNeT++ 6 with INET 4.8: path loss and delay for its radios, and 5G interfaces for its hosts |
| `propagon cosim cpp` | simulators in C++: one header file |
| `LiveNetwork`, `Client` | simulators in Python, also with SimPy |
| `CoSimulation` | Propagon's end of all of them |
| `RayTracedChannel`, `StatisticalChannel`, `FunctionChannel` | the channels |
| `ProtocolBench`, `DriveTest`, `LiveCells` | the 5G networks |

## Quick start

The connection starts in Python. This runs a program of ns-3 on ray-traced channels, and then one that sends its packets
through a 5G cell:

```python
from propagon import Scene
from propagon.cosim import CoSimulation, RayTracedChannel
from propagon.stack import ProtocolBench

street = Scene()
street.add_building([(15, 10), (70, 10), (70, 40), (15, 40)], 20.0)

r = CoSimulation(channel=RayTracedChannel(street, fc=3.5e9)).run(["./ns3", "run", "propagon-nr"], cwd="ns-3.49")
print(r.output)                      # what ns-3 has printed

r = CoSimulation(network=ProtocolBench(duration=2.0, dl_bits=700.0, bler=0.1)).run(
    ["./ns3", "run", "propagon-phones --seconds=2"], cwd="ns-3.49", echo=True)
r.asked, r.seconds                   # {'steps': 7219, 'states': 1}, {'all': 1.1, 'propagon': 0.6}
r.flows()                            # packets, rates and delays: {'data': {'DL': {'arrived': 2553, ...}, 'UL': ...}}
r.packets, r.network                 # each packet, and the result of the 5G network with the rest
```

Or from the command line, with a file `setup.py` that sets `channel`, `network` (and `flows`), or `cosim`:

```bash
propagon cosim run setup.py -- ./ns3 run propagon-nr
propagon cosim run setup.py --port 5005             # waits for a program that you start in a debugger
```

An error on one side ends both, and `run` raises it with what the other simulator has printed.

## Who does what

**The other simulator leads.** Its events and its clock count. Before it asks, it says where its nodes are now. Nothing
has to be known in advance, so where a node goes can depend on what the network does.

**Packets arrive at the right time.** When packets are under way, Propagon says when something can come out of its
network next. The other simulator plans an event for that time and hands over what happened until then. An arrival
therefore becomes known at the very moment at which it happens, and both clocks agree to the last digit. Without packets
nothing is exchanged.

**A channel holds for a while.** A new answer is only fetched when both ends together have moved `step` (0.1 m), or after
`period` (10 ms when objects in the scene move). In between, the phases and delays of the rays follow the nodes, so
fast fading and Doppler shift are right at every moment.

**One question costs about 60 µs** over the socket, plus the work itself. A new position in a ray-traced street
takes some milliseconds, the rays of a statistical channel about one.

## Channels

| | Path gain | Rays | Notes |
|---|---|---|---|
| `RayTracedChannel(tracer, fc, step, coherent, period)` | power of all paths; `coherent=True`: sum of their fields | yes | a `RayTracer` or `Scene`; objects with a velocity move with the clock of the other simulator |
| `StatisticalChannel(scenario, fc, seed, step, segment, overlap)` | path loss and shadow fading | yes | every scenario of `Simulation`, with spatial consistency |
| `FunctionChannel(function, fc)` | `function(at_a, at_b, time, fc)` in dB | no | a formula or a map of yours |

- Path gains are for isotropic antennas with vertical polarization. The other simulator adds the gains of its
  antennas. Rays have a 2 x 2 polarization matrix, delay, directions at both ends and a Doppler shift from moving objects.
- A link is the same in both directions, and at the same place the same whenever it is asked for.
- In a `StatisticalChannel` the node that is higher at the first question counts as the base station. The clusters are
  those of `propagon.Simulation` at the place where the link began. After `segment` (20 m) new ones take their place,
  over a distance of `overlap` (10 m).
- A channel of your own is a class with `gains(time, fc, links)` and, for antenna arrays, `rays(time, fc, link)`; see
  `LiveChannel`.

## 5G networks

`network` is any radio of the stack that has no fixed end: a `ProtocolBench` (one cell, scripted), a `DriveTest` (its
phones know their ways), or `LiveCells`, a drive test whose phones are where the other simulator moves them:

```python
from propagon.cosim import CoSimulation, LiveCells, RayTracedCells
from propagon.system import Network

sites = Network.hexagonal(200.0, n_rings=1, scenario="UMi")
network = LiveCells(net=sites, n_users=2, duration=20.0)                       # TR 38.901
network = LiveCells(net=sites, n_users=2, duration=20.0,
                    radio={"propagation": RayTracedCells(sites, street)})      # or ray-traced
cosim = CoSimulation(network=network, flows={"data": 9, "voice": 1})
```

- `duration` is the longest time that the network simulates; the other simulator may end earlier.
- `flows` gives the packets their quality of service: a 5QI, a `BearerConfig`, or `(5QI, Slice)`. The other simulator
  names the flow of a packet, for example by its port.
- Phones begin without a connection, as real ones do. The first packet of a phone takes about 60 ms, and the first packet
  to a phone up to 1.3 s, because the network can only call it when it listens. With `control=None` the phones are
  connected from the start and stay in their cell.
- Everything else goes on as usual: `apps` of other phones, `traffic`, `ControlConfig` with sleep and handovers,
  `slices`, a `Ric` with xApps. `cosim.result().network` has their results.
- `LiveCells` looks at the propagation on a lattice of `step` (1 m) and lets the phones measure every 10 ms. A ray-traced
  drive then takes 0.4 s of computing for each second.
- A packet that the radio has lost on a bearer without acknowledgements counts as dropped after `patience` (10 s).

## A simulator of your own in Python

`LiveNetwork` makes the network a part of an event simulator. `clock` is a SimPy environment, or an object with `now` and
`at(time, action)`:

```python
import simpy
from propagon.cosim import Client, CoSimulation, LiveNetwork
from propagon.stack import ProtocolBench, udp_packet

env = simpy.Environment()
cosim = CoSimulation(network=ProtocolBench(duration=1.0, bler=0.1))
net = LiveNetwork(Client(exchange=cosim.answer), env)        # in the same process, without a socket

def sensor():
    for i in range(50):
        yield env.timeout(0.0137)
        packet = udp_packet(0x0A2D0002, 5000, 0xC6120001, 5000, bytes(100), ident=i)
        net.send(0, "UL", packet, lambda e: print(f"{env.now:.6f} s: {e.what} after {1e3 * e.delay:.3f} ms"))

env.process(sensor())
env.run(1.0)
```

With `LiveCells`, `LiveNetwork(client, env, where)` also gets a function that returns the positions of the phones.
`client.gains([...])` and `client.rays(...)` ask for channels. `response(rays, tx, rx, fc, frequencies)` turns rays
into the channel matrix between two antenna arrays.

In [example 71](../examples/71_cosimulation.py) somebody steers a vehicle from far away. The network decides when the
commands arrive, and the vehicle's position decides how good the network is:

| 40 s on the same way | Distance | Stands still | Answers after (median, 99 %) |
|---|---|---|---|
| without a network in between | 367 m | 0 s | 0 ms, 0 ms |
| reports in the queue of the camera | 236 m | 11 s | 14 ms, 7.9 s |
| reports with a bearer of their own | 366 m | 0 s | 6 ms, 56 ms |

In the second case the vehicle stops just where the signal is weak, and stays there. A simulation in which the way is
fixed in advance can't show that.

## In C++

`propagon cosim cpp folder` writes `propagon-client.h`, which needs C++17 and nothing else, and `example.cc`, a small
simulator that uses it:

```cpp
propagon::Client client("my simulator");                      // finds Propagon through PROPAGON_COSIM
auto rays = client.rays({0, 1, {0, 0, 10}, {30, 5, 1.5}}, now);

client.send(phone, uplink, bytes, size, now);                 // a packet
next = client.due(now, next);                                 // when to call advance
next = client.advance(next, events);                          // what has arrived, and the next time
```

`propagon::Memory` keeps the answers as long as they hold.

## In any other language

The messages are short and binary; [`propagon.cosim.wire`](../propagon/cosim/wire.py) describes every byte. The other
simulator connects to the address in `PROPAGON_COSIM`, sends a request and waits for its answer:

| Message | Question | Answer |
|---|---|---|
| `HELLO` | name of the simulator | what there is: channel, network, phones, flows |
| `GAINS` | time, frequency, links with positions | gain and delay of each |
| `RAYS` | the same for one link | its rays |
| `ADVANCE` | time, positions of phones, new packets | when to come back, and which packets have arrived or were dropped |
| `STATE` | | cell, RSRP and SINR of every phone |
| `BYE` | | |

The [live demo](https://propagon.github.io/stack/#vehicle-demo) on the website has such a client in JavaScript, about 50
lines (`class Propagon` in `stack.js`), and shows what the two say to each other.

## Checks

| Check | Result |
|---|---|
| Rays of a `StatisticalChannel` against `propagon.Simulation` | the same to seven digits |
| Packets step by step against one run | the same packets at the same times |
| [ns-3](cosim-ns3.md#checks) and [INET](cosim-omnetpp.md#checks) with Propagon against Propagon alone | the same signal levels, packets and times; downloads within 1 % |
| The client in C++ against the one in Python | the same bytes |

`tools/check_ns3.py` and `tools/check_omnetpp.py` repeat them in half a minute each.

## Limits

- IPv4 packets. Networks of `StackSimulation` can't be led from outside; use `LiveCells`.
- The parts for ns-3 and OMNeT++ and the client in C++ run on Linux and macOS, and in WSL on Windows. They were tested
  on Linux.
- A `CoSimulation` is one run of the other simulator. Make a new one for the next run.
- There is no password on the connection. Propagon only listens to programs on the same computer, for one connection.
- Licences: the parts in `propagon/cosim/ns3`, `omnetpp` and `cpp` are under the MIT licence, so they may be combined
  with the GPL of ns-3 and with OMNeT++. No code of ns-3, 5G-LENA, INET or OMNeT++ is in Propagon. OMNeT++ is free for
  teaching and research that is not commercial; companies need [OMNEST](https://omnest.com).
