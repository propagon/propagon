"""Hardware in the loop (7.0) without any hardware: a channel for a stream of
samples, the test signals of 3GPP on a software radio, a channel that is
measured and played back, a trained receiver next to a classical one, and a
phone in a test chamber.

With a real radio, ``SoapyRadio("driver=uhd", ...)`` takes the place of ``LoopbackRadio``. Writes to the folder
``hil_files``.
"""
from pathlib import Path

import numpy as np

from propagon import AntennaArray
from propagon.hil import (Chamber, ChannelEmulator, DataChannel, FadingSource, LoopbackRadio, NativeReceiver, Sounder,
                          export_c, native, play_and_measure, save_iq, save_taps, speed_test, test_model)
from propagon.link import Carrier, DMRSConfig, SharedChannel, load_receiver

out = Path("hil_files")
out.mkdir(exist_ok=True)
fs = 7.68e6

# 1. A channel for a stream of samples
rng = np.random.default_rng(1)
emulator = ChannelEmulator(FadingSource("A", max_doppler=70.0, delay_spread=100e-9, rng=1), fs, noise_power=1e-5)
stream = 0.1 * (rng.normal(size=(1, 768000, 2)) @ [1, 1j]).astype(np.complex64)
received = [emulator.process(block) for block in np.split(stream, 100, axis=1)]       # blocks of 1 ms
print(f"{emulator.processed / fs * 1e3:.0f} ms of signal, engine '{emulator.engine}', the output is "
      f"{emulator.latency} samples late")
for (n_tx, n_rx), times in speed_test(fs).items():
    print(f"  {n_tx} x {n_rx} antennas at {fs / 1e6:g} MS/s: {times:.1f} times as fast as real time")

# 2. The test signal of a base station on a radio
tm = test_model("NR-FR1-TM3.1", bandwidth_mhz=5, scs_khz=15)
tm.save(out / "tm31.wv")                                              # for a signal generator
with LoopbackRadio(None, tm.sample_rate, gain_db=-30, noise_power=2e-8, cfo=250.0, rng=1) as radio:
    print(play_and_measure(radio, tm))

# 3. Measure a channel, and play it back
with LoopbackRadio(FadingSource("B", 30.0, 2, 2, 200e-9, rng=2), fs, gain_db=-40, noise_power=1e-10, rng=1) as radio:
    measured = Sounder(fs, n_tx=2, bandwidth=6e6).measure(radio, seconds=0.2)
print(f"gain {measured.gain_db:.1f} dB, delay spread {measured.delay_spread() * 1e9:.0f} ns, "
      f"Doppler spread {measured.doppler_spread():.0f} Hz, {len(measured.times)} snapshots")
channel = measured.channel()
again = LoopbackRadio(channel, fs)                                     # the same street, as often as you like
save_taps(out / "measured.csv", channel, channel.times)                # a table for a channel emulator in a lab
save_iq(out / "sounder.sigmf-meta", Sounder(fs).waveform(4), fs)

# 4. A trained receiver next to a classical one, on foot and in a very fast train
pdsch = DataChannel(Carrier(n_rb=25, scs_khz=30), SharedChannel(dmrs=DMRSConfig(additional_position=1)), mcs=13,
                    frequency=3.6e9)
trained = load_receiver("16qam")
trained = NativeReceiver(trained) if native.compiler() else trained     # the same receiver as C code
for name, doppler, snr in (("3 km/h", 10.0, 6.0), ("500 km/h", 1667.0, 14.0)):
    air = ChannelEmulator(FadingSource("A", doppler, 2, 1, 100e-9, rng=3), pdsch.carrier.sample_rate,
                          noise_power=10 ** (-snr / 10), rng=4)        # every subcarrier is sent with power 1
    lost = np.zeros(2, int)
    for k in range(100):
        bits = rng.integers(0, 2, pdsch.tbs)
        x = np.pad(pdsch.waveform(bits, slot=k), ((0, 0), (0, air.latency)))
        y = air.process(x, at=k * 5 * x.shape[1])[:, air.latency:]
        grid = pdsch.demodulate(y, slot=k)
        lost += [not pdsch.decode_grid(grid, k, receiver, rvs=(0,)).ok for receiver in (None, trained)]
    print(f"{name}, {snr:g} dB: the classical receiver loses {lost[0]} of 100 blocks, the trained one {lost[1]}")

# 5. The trained receiver for a program that is not written in Python
for path in export_c(load_receiver("16qam"), out):
    print(path, f"{path.stat().st_size / 1e3:.0f} kB")

# 6. A phone in a ring of 16 probe antennas (TS 38.151)
chamber = Chamber("UMi", frequency=3.6e9)
for check in chamber.check():
    print(check)
phone = AntennaArray(rows=1, cols=2)
over_the_air = ChannelEmulator(chamber.source(phone), fs)              # what the two antennas of the phone receive
probes = ChannelEmulator(chamber.source(), fs)                         # what the 16 probes send, each in two polarizations
print(over_the_air.n_rx, "antennas in the phone,", probes.n_rx, "signals for the probes")
for n in (16, 8, 6):
    worst = max(Chamber("UMi", 3.6e9, probes=n).check(), key=lambda c: c.worst if "spatial" in c.name else 0)
    print(f"{n:2d} probes: the correlation between two places is wrong by up to {worst.worst:.2f},",
          "allowed" if worst.passed else "not allowed")
