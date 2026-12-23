# Hardware in the loop

`propagon.hil` takes Propagon's channels out of the simulation. Samples stream through them as they do through a real
channel emulator: from a radio to a radio, between the base station and the phone of an open 5G stack, or into a file
for a signal generator.

**Not tested on a real radio.** Everything here ran with software radios, files and the network radios of the open
stacks. `SoapyRadio`, the class for real hardware, was written from the documentation of SoapySDR and has only met a
stand-in for its driver. If you try it, please report how it went.

| Part | What it does |
|---|---|
| `ChannelEmulator` | sends a stream of samples through any Propagon channel, with noise and a frequency offset |
| `LoopbackRadio`, `FileRadio`, `ZmqRadio`, `SoapyRadio`, `LiveRadio` | radios with the same few methods: no hardware, recordings, the network radio of the open stacks, real hardware, and one that is as strict about time as hardware |
| `EmulatorBox` | the emulator as a box in real time: one radio in, one out |
| `RfsimBridge`, `ZmqBridge` | a channel between the gNB and the UE of OpenAirInterface and srsRAN |
| `Listener`, `DataChannel` | Propagon's receivers, classical and trained, on the signals of a running stack |
| `export_c`, `export_onnx`, `NativeReceiver` | trained receivers as C99 code and ONNX files |
| `test_model`, `reference_channel`, `measure` | the 15 NR test models (TS 38.141), 141 reference channels (TS 38.104), and the signal quality of a received one |
| `Chamber` | a phone in a ring of 16 probe antennas (TS 38.151) |
| `Sounder`, `play_and_measure` | measuring a channel, and test signals, over any of the radios |
| `load_iq`, `save_iq`, `save_taps` | recordings, playback files for signal generators, tables for lab channel emulators |

`pip install propagon[hil]` adds SciPy (faster) and pyzmq (for `ZmqRadio` and `ZmqBridge`). The filters are C code that
is compiled on first use if the computer has a compiler; without one, and always on Windows, NumPy does the work.

## A channel for a stream

```python
import numpy as np
from propagon.hil import ChannelEmulator, FadingSource

fs = 30.72e6
e = ChannelEmulator(FadingSource("A", max_doppler=70, delay_spread=100e-9, n_rx=2), fs, noise_power=1e-6)
x = 0.1 * np.ones((1, 30720), np.complex64)        # 1 ms, one transmit antenna
y = e.process(x)                                   # (2, 30720); call it again with the next millisecond
e.speed                                            # seconds of signal per second; above 1 it keeps up
```

The channel can be a TDL profile (`"A"` to `"E"`), a `propagon.Channel` from any part of Propagon (3GPP, ray traced,
measured), or an object with a method `at(t)`. Fading is computed a few times per Doppler period and drawn as a straight
line in between, which keeps the error below -50 dB. The samples do not depend on how the stream is cut.

How fast it is on 1 thread of a shared cloud processor, with noise, as seconds of signal per second:

| Antennas | 7.68 MS/s (5 MHz) | 30.72 MS/s (20 MHz) |
|---|---|---|
| 1 x 1 | 7.7 | 2.4 |
| 2 x 2 | 3.0 | 0.7 |
| 4 x 4 | 0.8 | 0.2 |

`python -m propagon.hil speed` measures yours.

## Radios

```python
from propagon.hil import LoopbackRadio, SoapyRadio

radio = LoopbackRadio("A", fs, noise_power=1e-7, cfo=300)         # no hardware
radio = SoapyRadio("driver=uhd", fs, 3.5e9, tx_gain=10, rx_gain=30)      # a USRP; not tested yet
radio.transmit(x, at=30720)                                       # at a time of the radio's clock
y, first = radio.receive(61440)
```

SoapySDR has drivers for USRP, bladeRF, LimeSDR, HackRF, Pluto, RTL-SDR and others. Install it with the driver of your
radio; `python -m propagon.hil radios` lists what it finds. Transmitting needs a licence for the band almost
everywhere: use a cable with an attenuator of at least 30 dB, or a shielded box.

`EmulatorBox(radio, emulator).run(seconds)` receives, emulates and transmits in real time, and reports how much time was
left and which samples came too late. Its delay is some milliseconds, too long for a live 5G link with its answers
within a slot or two; for that, let the stack run on the time of the bridges below.

## A channel between a real gNB and a real UE

OpenAirInterface's RF simulator and the ZeroMQ radio of srsRAN carry samples over the network. A bridge in the middle
adds the channel. The stacks wait for the samples, so nothing is lost when the computer is slower than real time.

OpenAirInterface, in its test mode without a core network, with two antennas in the phone:

```sh
nr-softmodem -O gnb.conf --rfsim --phy-test --noS1 -m 13 --rfsimulator.[0].serveraddr server
python -m propagon.hil bridge rfsim --channel A --doppler 70 --delay-spread 100 --antennas 1x2
nr-uesoftmodem --rfsim --phy-test --noS1 -r 106 --numerology 1 --band 78 -C 3619200000 --ssb 516 \
    --reconfig-file reconfig.raw --rbconfig-file rbconfig.raw --ue-nb-ant-rx 2 \
    --rfsimulator.[0].serveraddr 127.0.0.1 --rfsimulator.[0].serverport 4044
```

srsRAN (now developed as OCUDU) needs these lines in the configuration of its gNB, and
`python -m propagon.hil bridge zmq` in the middle:

```yaml
ru_sdr:
  device_driver: zmq
  device_args: tx_port=tcp://*:2000,rx_port=tcp://localhost:2101,base_srate=61.44e6
  srate: 61.44
  tx_gain: 0        # 0 or less
  rx_gain: 0
```

A UE with a ZeroMQ radio transmits at port 2001 and receives from port 2100. From Python, `RfsimBridge(down, up)` and
`ZmqBridge(down, up)` take any two emulators, and a function `tap` that sees every block of samples.

What ran here, each over TDL-A:

| gNB | UE | Result |
|---|---|---|
| OpenAirInterface 2026.w51 | OpenAirInterface 2026.w51 | test mode, data in both directions, over both bridges |
| srsRAN (OCUDU) 26.12 | OpenAirInterface 2026.w51 | synchronisation, system information, random access, connection set up; then released, because there was no core network |

Propagon's own receivers decoded the data blocks recorded from all three programs.

## Propagon's receivers in a running stack

`Listener` decodes the data channel before and after the emulator, so it knows which blocks a receiver gets wrong. With
`help=True` the stack gets a clean copy of every block that was decoded. A trained receiver then works for a real UE or
gNB, without a change in the stack:

```python
from propagon.hil import ChannelEmulator, DataChannel, FadingSource, Listener, NativeReceiver, RfsimBridge
from propagon.link import Carrier, DMRSConfig, SharedChannel, load_receiver

pdsch = DataChannel(Carrier(n_rb=106, scs_khz=30), mcs=13, frequency=3619.2e6, slots=(1, 11),
                    channel=SharedChannel(start_symbol=1, n_symbols=13, n_rb=50, rnti=0x1234,
                                          dmrs=DMRSConfig(additional_position=1, cdm_groups_without_data=1)))
ear = Listener(pdsch, NativeReceiver(load_receiver("16qam")), help=True)
down = ChannelEmulator(FadingSource("A", 1677, 2, 1, 100e-9), 61.44e6, gain_db=-10, noise_power=5e-7)
with RfsimBridge(down, tap=ear.tap("down")) as b:
    b.wait()
print(ear.first, ear.first_errors)
```

The listener must be told where the data channel lies and how it is coded, as in the test modes: it does not read the
control channel.

### Whose receiver is better?

`tools/compare_oai_receivers.py` records the signals that the UE of OpenAirInterface receives and decodes them again with
Propagon's receivers. OpenAirInterface's gNB sends 16QAM (MCS 13, 50 resource blocks) from one antenna to a UE with two,
over TDL-A with a delay spread of 100 ns. A block is lost when its first transmission cannot be decoded:

| Speed at 3.6 GHz | SNR | Blocks | OpenAirInterface's UE | Propagon, LMMSE | Propagon, trained |
|---|---|---|---|---|---|
| 3 km/h | 25 dB | 291 | 0 % | 0 % | 0 % |
| 3 km/h | 8 dB | 420 | 15 % | 2 % | 4 % |
| 300 km/h | 14 dB | 120 | 93 % | 0 % | 0 % |
| 500 km/h | 14 dB | 173 | 100 % | 52 % | 12 % |

* The trained receiver pays off in a very fast train only. At walking speed the classical one is as good.
* The comparison favours Propagon at 8 dB: the listener knows where the data channel is, while the UE misses about one
  control message in twelve.
* Both decoders use 20 iterations. The signal has the level at which OpenAirInterface's UE loses the fewest blocks;
  much weaker or stronger signals cost it more. Why it fails at high speed was not looked into.

With `help=True`, at 500 km/h and 14 dB, the UE then loses only what Propagon loses:

| In front of the UE | Blocks | Lost by the UE at the first attempt |
|---|---|---|
| nothing | 92 | 92 (100 %) |
| Propagon, LMMSE | 169 | 93 (55 %) |
| Propagon, trained | 201 | 22 (11 %) |

The C files of `export_c` have no dependencies and can be compiled into a stack; that was not tried. The receivers that
come with Propagon have 164,200 weights and take 130 ms of one processor core for a slot of 106 resource blocks, which
lasts 0.5 ms. For real time they need a GPU (`export_onnx`), or a smaller network.

## Test signals and their quality

```python
from propagon.hil import load_iq, measure, reference_channel, test_model

w = test_model("NR-FR1-TM3.1", bandwidth_mhz=20, scs_khz=30)          # TS 38.141-1
w.save("tm31.wv")                                                     # Rohde & Schwarz; .wiq for Keysight
q = measure(load_iq("recording.sigmf-meta").samples, w, loop=True)
print(q)                                      # EVM 64QAM 1.33 % (limit 9 %); frequency error ...; clock error ...

w = reference_channel("G-FR1-A5-8")                                   # TS 38.104 Annex A
w.channel.decode(samples_of_a_slot, slot=0)                           # a DataChannel, with the blocks in w.blocks
```

The test models exist for all channel bandwidths and subcarrier spacings, FDD and TDD, FR1 and FR2. Those for subband
full duplex and for NB-IoT inside the band are missing. `python -m propagon.hil waveform` and `quality` do the same from
the command line.

## Over the air

```python
from propagon import AntennaArray
from propagon.hil import Chamber, Sounder

chamber = Chamber("UMi", frequency=3.6e9)               # CDL-C of TS 38.151 Annex C, FR1; or "UMa"
print(*chamber.check(), sep="\n")                       # against the reference values and limits of the document
probes = ChannelEmulator(chamber.source(), fs)          # 32 outputs: two polarizations of 16 probes
phone = ChannelEmulator(chamber.source(AntennaArray(rows=1, cols=2)), fs)       # what a phone in the ring receives

s = Sounder(fs, n_tx=2).measure(radio, seconds=0.2)     # measure a channel with any radio
s.delay_spread(), s.doppler_spread(), s.correlation()
LoopbackRadio(s.channel(), fs)                          # and play it back
```

All values that TS 38.151 gives for the two channel models at its nine test frequencies are met within its limits:
delay profile, Doppler, polarization, and correlation between places. With 8 probes in place of 16 the correlation is
wrong by up to 0.84 at 3.6 GHz.

A passed test does not mean that the signal behaves as in the street everywhere in the test zone. Sixteen probes are too
few for short waves, and at 3.6 and 4.7 GHz the reference values are those of a ring with 16 probes, not those of the
channel model itself. At 3.6 GHz, two places on opposite sides of the 20 cm zone have a correlation of 0.93 in the ring
and 0.14 in the street (`spatial_correlation(..., chamber=False)`). With `probes=24` the ring follows the street within
0.07, and is then outside the limits.

## Files for lab equipment

| Ending | For |
|---|---|
| `.sigmf-meta` | SigMF, the open format for recordings |
| `.wv` | signal generators of Rohde & Schwarz |
| `.wiq`, `.bin` | signal generators of Keysight |
| `.cf32`, `.cs16` | GNU Radio, UHD, bladeRF, srsRAN |
| `.csv`, `.mat`, `.npz` | `save_taps`: the paths of a channel over time, for channel emulators |

The makers of channel emulators do not publish their file formats, so `save_taps` writes plain tables for their import
tools. No file was tried on an instrument.

## How it was checked

| What | Against | Result |
|---|---|---|
| Emulator | Propagon Link's channel for whole waveforms, the same paths | difference -73 dB |
| Both engines, C and NumPy | each other | difference below -72 dB |
| Exported receivers, C and ONNX | the same receiver in Propagon | equal to 5 digits |
| Signal quality (EVM) | Propagon Link's own measurement, after TS 38.104 Annex B | 3.846 and 3.846 % |
| Reference channels | the 146 block sizes printed in TS 38.104 | all equal |
| Chamber | reference values of TS 38.151 Annex C | all within its limits |
| Sounder | the channel in the loop | delay spread 201 of 201 ns, Doppler spread 143 of 141 Hz |
| Real-time loop | the same samples offline, on a clock that is simulated | equal |

`tools/compare_oai_receivers.py` repeats the comparison with OpenAirInterface. `tools/extract_38141_test_models.py` and
`tools/extract_38151_chamber.py` read the tables from the documents of 3GPP.

## Licences

Nothing from the open stacks or the radio drivers is copied into Propagon or shipped with it. The bridges speak the
network protocols of the stacks, and everything below is installed by you:

| Software | Licence |
|---|---|
| OpenAirInterface RAN and UE | [CSSL](https://openairinterface.org/oai-license-model), before that the OAI Public License 1.1. Patents are free for study, testing and research; anything else needs an agreement with their owners |
| srsRAN Project, now OCUDU | BSD 3-Clause Open MPI |
| SoapySDR | Boost Software License 1.0 |
| UHD (USRP) and SoapyUHD | GPL 3 or later; [Ettus](https://www.ettus.com/sdr-software/uhd-usrp-hardware-driver/) sells another licence |
| pyzmq | BSD 3-Clause |

If you pass on a product that contains one of them, its licence applies to you.
