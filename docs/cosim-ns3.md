# Co-simulation with ns-3

ns-3 runs together with Propagon ([how that works](cosim.md)) and gets from it

- the channel for its radios: Wi-Fi, LTE, 5G-LENA, everything on a spectrum channel;
- a 5G network as network devices of its nodes, with the whole [protocol stack](stack.md) behind them.

Tested with ns-3.49 and 5G-LENA v5.3. The export of whole networks to files, which needs no connection while ns-3 runs, is
in [the guide of Propagon System](system.md#ns-3-export).

## Install

```bash
pip install propagon
propagon cosim ns3 ns-3.49                    # writes the module into ns-3.49/contrib/propagon
cd ns-3.49
./ns3 configure --enable-examples --enable-modules "propagon;applications;point-to-point;wifi"
./ns3 build
```

For 5G-LENA put its folder into `contrib/nr` first and add `nr` to the modules. Write the module again after an update of
Propagon; the two compare their versions when they connect.

A program that uses the module starts from Python with `CoSimulation(...).run(["./ns3", "run", "my-program"], cwd=...)`, or
with `propagon cosim run setup.py -- ./ns3 run my-program`. Alone it stops with a message that says so.

## Channels

| Class | For | What it takes from Propagon |
|---|---|---|
| `PropagonPropagationLossModel` | every channel with a `PropagationLossModel`, such as Wi-Fi | path gain at the carrier |
| `PropagonPropagationDelayModel` | the same | delay of the first path |
| `PropagonSpectrumPropagationLossModel` | spectrum channels with single antennas | all rays: the gain depends on the frequency and fades |
| `PropagonChannelModel` | `ThreeGppSpectrumPropagationLossModel` | the matrix between two antenna arrays, from all rays |

The two for wideband signals include the path loss; use no other loss model with them. The first two leave antennas to
ns-3. `Frequency` (Hz) chooses a carrier other than that of the channel in Propagon.

**Wi-Fi** (`propagon-wifi.cc` is the whole program):

```cpp
YansWifiChannelHelper channel;
channel.SetPropagationDelay("ns3::PropagonPropagationDelayModel");
channel.AddPropagationLoss("ns3::PropagonPropagationLossModel");
phy.SetChannel(channel.Create());
```

**5G-LENA** (`propagon-nr.cc`): give the bandwidth parts a channel of Propagon instead of one of `NrChannelHelper`:

```cpp
auto band = creator.CreateOperationBandContiguousCc({3.5e9, 20e6, 1});
CcBwpCreator::GetAllBwps({band})[0].get()->SetChannel(PropagonHelper::CreateSpectrumChannel());
```

Everything after that is as before: beamforming, link adaptation and scheduler of 5G-LENA now work on ray-traced channels.
`PropagonChannelModel` works out a matrix again when a node has moved and `UpdatePeriod` (1 ms) has passed. There is no
delay model on such a channel, because 5G-LENA has no timing advance.

## Phones in Propagon's 5G network

```cpp
PropagonHelper propagon;
NetDeviceContainer devices = propagon.Install(phones, gateway);        // the gateway first, then the phones
Ipv4AddressHelper addresses("10.0.0.0", "255.255.0.0");
addresses.Assign(devices);

auto network = propagon.GetNetwork();
network->AssignPort(5060, "voice");                                    // packets of this port take the flow "voice"
network->TraceConnectWithoutContext("Arrived", MakeCallback(&Arrived)); // also "Sent" and "Dropped"
network->GetState();                                                   // cell, RSRP and SINR of every phone
```

The phones are the users of the network in Propagon, in the same order, and there have to be as many. TCP, applications,
routers and cables are those of ns-3. If the network is `LiveCells`, the mobility models of the phones say where they are.

`propagon-phones.cc` connects a server over a cable of 10 ms with the gateway and lets every phone download with TCP, or
answer UDP packets (`--tcp=0`):

```python
from propagon.cosim import CoSimulation, LiveCells
from propagon.system import Network

cells = LiveCells(net=Network.hexagonal(300.0, n_rings=1, scenario="UMi"), n_users=2, duration=6.0)
r = CoSimulation(network=cells).run(
    ["./ns3", "run", "propagon-phones --phones=2 --seconds=6 --speed=15"], cwd="ns-3.49", echo=True)
r.flows()                            # packets, rates and delays in the 5G network
r.network.moves()                    # the handovers: the second phone changes its cell twice
```

ns-3 takes 536 bytes for a TCP segment and 128 kB for its buffers, less than a phone of today. The example sets 1,448 bytes
and 8 MB.

## Checks

`tools/check_ns3.py ns-3.49` repeats them in half a minute; the numbers are in [cosim-ns3.json](cosim-ns3.json).

| ns-3 with Propagon | against | Largest difference |
|---|---|---|
| Path gain, in a ray-traced street, UMi and InH-Office | Propagon alone | 0 dB |
| Delay | the same | 0.5 ns, half a step of the clock of ns-3 |
| 11 bands of 10 MHz with single antennas | sum of the rays | 1e-13 dB |
| Arrays of 2 x 4 and 1 x 2 elements with one and two polarizations at 3.5 and 28 GHz, both ways | matrix from the rays | 1e-9 dB |
| Level of 202 Wi-Fi packets at a phone that moves with 10 m/s | gain at the place where each one arrives | 0.003 dB |
| Times at which 14,591 packets leave the 5G network, also with handovers | the same packets in Propagon alone | 0.6 ns |
| SINR that 5G-LENA reports for a beam of 16 elements at six places | link budget, and the sum of the rays | 0.0008 dB |

Downloads with the TCP of ns-3 and with that of Propagon, over the same radio:

| Cell | ns-3 | Propagon |
|---|---|---|
| 250 bits per resource block, no errors | 5.98 Mbit/s | 5.93 Mbit/s |
| 700 bits, 10 % of the blocks sent twice | 15.2 Mbit/s | 15.1 Mbit/s |
| 2,500 bits, 10 % of the blocks sent twice | 54.1 Mbit/s | 53.6 Mbit/s |

2 s of the last one take 3 s of computing, with 12,566 exchanges between the two.

## Good to know

- **Phones with several antenna elements in 5G-LENA v5.3.** `DirectPathBeamforming` gives a phone the weights with which
  it would send. ns-3 conjugates the weights of a receiver since version 3.49, so the phone listens in the wrong
  direction: in free space two elements lost up to 36 dB, depending on the angle, while one element agrees with the
  link budget everywhere. Take one element (as `propagon-nr.cc` does) or another beamforming method. This is
  independent of Propagon.
- **Doppler shift.** The phases of the rays turn in Propagon while the nodes move. The Doppler term of
  `ThreeGppSpectrumPropagationLossModel` therefore stays zero, and nothing is counted twice.
- **IPv4 only** for the 5G network.
