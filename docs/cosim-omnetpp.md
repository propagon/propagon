# Co-simulation with OMNeT++ and INET

OMNeT++ runs together with Propagon ([how that works](cosim.md)). Its INET framework gets from it

- path loss and delays for the radio medium: Wi-Fi, IEEE 802.15.4, everything with an INET radio;
- a 5G network as network interfaces of hosts and routers, with the whole [protocol stack](stack.md) behind them.

Tested with OMNeT++ 6.5 and INET 4.8.

OMNeT++ is free for teaching and research that is not commercial (Academic Public License). Companies need its commercial
edition, [OMNEST](https://omnest.com). Propagon has none of its code, and the project below is under the MIT licence.

## Install

```bash
pip install propagon
propagon cosim omnetpp .                      # writes the project "propagon" into this folder
. omnetpp-6.5.0/setenv && . inet-4.8.0/setenv # as always for INET
make -C propagon
```

`propagon/run` starts a simulation with the modules of the project and of INET, in a terminal with the same settings:

```python
from propagon.cosim import CoSimulation, StatisticalChannel

r = CoSimulation(channel=StatisticalChannel("UMi", fc=2.412e9)).run(
    ["./run", "-u", "Cmdenv", "-c", "Walk", "simulations/wifi/omnetpp.ini"], cwd="propagon", echo=True)
```

For a project of your own, load the library `propagon/src/propagon` and add `propagon/src` to the NED path, as `run` does.
In the IDE, import the folder as a project, set `PROPAGON_COSIM` in the run configuration, and let Propagon wait:
`propagon cosim run setup.py --port 5005`.

## The connection

Every network has one module `Propagon`:

```ned
import propagon.Propagon;

network Factory
{
    submodules:
        propagon: Propagon;
        radioMedium: Ieee80211ScalarRadioMedium;
        ...
}
```

Modules that stand elsewhere find it with their parameter `propagonModule`.

## Channels

| Module | Takes the place of | What it takes from Propagon |
|---|---|---|
| `PropagonPathLoss` | `radioMedium.pathLoss` | path gain at the carrier; with `selective = true` the sum of all rays at each frequency |
| `PropagonPropagation` | `radioMedium.propagation` | the first path instead of the straight line |

```ini
*.radioMedium.pathLoss.typename = "PropagonPathLoss"
*.radioMedium.propagation.typename = "PropagonPropagation"
```

With `selective = true` a signal fades from place to place. For fading over its bandwidth it needs the dimensional radios and
medium of INET, and `*.radioMedium.analogModel.attenuateWithCenterFrequency = false`; otherwise INET only looks at the
carrier. The configuration `Fading` in `simulations/wifi/omnetpp.ini` has all of it. Antennas and obstacles of INET stay
as they are; leave out its obstacle loss when the channel of Propagon knows the buildings.

The signals have to be at the carrier frequency of the channel in Propagon (within 10 %), unless `frequency` names another
one.

## Phones in Propagon's 5G network

`PropagonInterface` is a wireless interface for any host or router of INET. One router is the gateway to the internet:

```ini
*.gateway.numWlanInterfaces = 1
*.gateway.wlan[0].typename = "PropagonInterface"
*.gateway.wlan[0].gateway = true
*.phone[*].numWlanInterfaces = 1
*.phone[*].wlan[0].typename = "PropagonInterface"
*.propagon.flows = {"5060": "voice"}          # packets of this port take the flow "voice" in Propagon
```

There have to be as many phones as the network in Propagon has. They are its users in the order in which they stand in the
simulation, or as `phone` says. If the network is `LiveCells`, their mobility modules say where they are.

The interfaces record the packets into and from the 5G network, the time that they spend there and what was dropped, and
at the end cell, RSRP and SINR. `*.propagon.packetLog` writes every packet to a file.

`simulations/phones` has a server, a cable of 10 ms, the gateway and phones, which download with TCP (`-c Download`) or
answer UDP packets (`-c Echo`):

```python
from propagon.stack import ProtocolBench

r = CoSimulation(network=ProtocolBench(n_users=2, duration=1.0)).run(
    ["./run", "-u", "Cmdenv", "-c", "Download", "--*.phones=2", "simulations/phones/omnetpp.ini"], cwd="propagon")
r.flows()["data"]["DL"]              # packets, rate and delay in the 5G network
```

## Checks

`tools/check_omnetpp.py propagon` repeats them in half a minute; the numbers are in
[cosim-omnetpp.json](cosim-omnetpp.json).

| INET with Propagon | against | Largest difference |
|---|---|---|
| Signal-to-noise ratio of 131 Wi-Fi packets, in a ray-traced street, UMi and InH-Office | path gain, or sum of the rays, at the place of the phone | 1e-14 dB |
| The same of 66 packets with fading over 20 MHz | rays over the band | 1e-14 dB |
| Times at which 13,848 packets leave the 5G network, also with handovers | the same packets in Propagon alone | 1 ps, the clock of OMNeT++ |

Downloads with the TCP of INET and with that of Propagon, over the same radio:

| Cell | INET | Propagon |
|---|---|---|
| 250 bits per resource block, no errors | 5.90 Mbit/s | 5.93 Mbit/s |
| 700 bits, 10 % of the blocks sent twice | 15.0 Mbit/s | 15.1 Mbit/s |
| 2,500 bits, 10 % of the blocks sent twice | 53.1 Mbit/s | 53.6 Mbit/s |

One second with two downloads takes 8 s of computing, 2 s of them in Propagon.

## Good to know

- IPv4 only for the 5G network. INET leaves out the checksums of its packets by default; Propagon then gets the headers
  with the right length and zeros instead of the data, which changes nothing.
- A channel holds until both ends together have moved `step` (0.1 m, an argument of the channel in Python).
- One `CoSimulation` goes with one run. If an ini file describes several, start each with a `CoSimulation` of its own
  and name it, such as `["./run", "-u", "Cmdenv", "-r", "3", ...]`.
- Two radios of the same node hear each other without loss. If that disturbs, give them different channels.
