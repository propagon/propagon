"""Propagon channels in other link simulators (3.3): Sionna PHY, NeoRadium and
MATLAB's 5G Toolbox, from the same ray-traced or 3GPP channels.

Needs ``pip install propagon[interop]``. Sionna and NeoRadium are optional: their
steps are skipped if they are not installed. NeoRadium has its own licence. Writes to the folder ``link_files``.
"""
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import atlas, interop
from propagon.cdl import CDL

out = Path("link_files")
out.mkdir(exist_ok=True)
fc = 3.5e9
bs, ue = pg.AntennaArray(rows=2, cols=4, polarization="X"), pg.AntennaArray(rows=1, cols=2)

# 1. Ray-traced channels: one site and moving users in a small city
scene = pg.city_grid(3, 3, seed=2)
rng = np.random.default_rng(0)
xy = np.c_[rng.uniform(-100, 100, (80, 2)), np.full(80, 1.5)]
users = atlas.DeviceSet("ue", xy[scene.inside(xy) < 0], velocities=[10.0, 0.0, 0.0])
sc = atlas.trace_scenario("city", scene, {"bs": np.array([[-42.0, -42.0, 10.0]])}, {"ue": users}, fc, max_depth=3)
print(sc)

# 2. A source for Sionna: impulse responses with antennas, 14 OFDM symbols in time
src = interop.CIRSource.from_scenario(sc, tx_array=bs, rx_array=ue, num_time_steps=14, sampling_frequency=28e3,
                                      normalize=True)
print(src)
a, tau = next(src())
print("a  [num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps]:", a.shape)
print("tau [num_rx, num_tx, num_paths]:", tau.shape)

# 3. The same source from 3GPP channels, drawn anew on every pass
sim = pg.Simulation("UMi", fc=fc, seed=1)


def drops():
    for k in range(64):
        x, y = rng.uniform(20, 150, 2)
        yield sim.run(pg.Transmitter(position=[0, 0, 10], array=bs), pg.Receiver(position=[x, y, 1.5], array=ue, name=f"u{k}"))


print(interop.CIRSource(drops, normalize=True))

# 4. Inside Sionna: a CIRDataset for its OFDM channel
try:
    from sionna.phy.channel import OFDMChannel  # noqa: F401
    from sionna.phy.ofdm import ResourceGrid  # noqa: F401
    model = src.dataset(batch_size=8)
    a8, tau8 = model()
    print("Sionna batch:", tuple(a8.shape), tuple(tau8.shape))
except ImportError:
    print("Sionna is not installed: src.dataset(batch_size=8) would give its CIRDataset")

# 5. Inside NeoRadium: its own channel-model class, along a trajectory
track = sc.paths("bs", "ue", fc, 0).to_channel(bs, ue, times=np.arange(21) * 0.5e-3)
moving = max(track, key=lambda c: c.n_paths)
try:
    from neoradium import Carrier
    bwp = Carrier(startRb=0, numRbs=25, spacing=30).curBwp
    model = interop.neoradium_channel(moving, bwp)
    for slot in range(3):
        print(f"NeoRadium slot {slot}: channel matrix {model.getChannelMatrix().shape}")
        model.goNext()
except ImportError:
    print("NeoRadium is not installed: neoradium_channel(channel, bwp) would give its ChannelModel")

# 6. MATLAB 5G Toolbox: the channel itself, and custom delay profiles
paths = sc.paths("bs", "ue", fc, 0)
i = int(np.argmax(paths.n_paths))
ch = paths.to_channel(bs, ue, rx_index=[i], times=np.arange(20) * 0.5e-3)[0]
cdl = interop.cdl_profile(paths, i, max_doppler=117.0)
tdl = interop.tdl_profile(paths, i, max_doppler=117.0)
interop.save_matlab_channel(out / "channel.mat", ch, cdl=cdl, tdl=tdl)
print(f"channel.mat: {(out / 'channel.mat').stat().st_size // 1024} kB, {len(cdl['PathDelays'])} clusters, "
      f"line of sight: {cdl['HasLOSCluster']}")
print("CDL-D as nrCDLChannel properties: K-factor "
      f"{interop.cdl_profile(CDL.from_3gpp('D'), fc=fc)['KFactorFirstCluster']:.1f} dB")

# 7. The MATLAB functions, and a scenario file for the MATLAB reader
sc.save(out / "city.pgs")
for f in interop.matlab_tools(out):
    print(f.name)
