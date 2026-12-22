"""Replay a measured drive, look at everything in plots, and hand the channel to MATLAB (2.19).

Runs on the CPU with NumPy in about half a minute. The plots of step 6 need Matplotlib
(pip install "propagon[plot]") and are skipped without it.
"""
import os
import tempfile

import numpy as np

import propagon as pg
from propagon import analysis, plotting

out = tempfile.mkdtemp(prefix="propagon-")

# 1. A drive classified by hand: which stretches of the 500 m route see the transmitter
route = pg.Track.linear(start=[90.0, -80.0, 1.5], heading=-120.0, distance=500.0, spacing=0.25, speed=10.0)
states = [(0, "NLOS"), (60, "LOS"), (110, "NLOS"), (210, "LOS"), (240, "NLOS"), (320, "LOS"), (345, "NLOS")]
for metre, state in states:
    route.add_segment(int(metre / 0.25), state=state)
roof = pg.Transmitter([0.0, 0.0, 125.0], array=pg.AntennaArray(1, 1, "X", "3gpp"), orientation=(-105.0, 25.0, 0.0))
car = pg.Receiver(track=route, array=pg.AntennaArray(1, 1, "X"))
sim = pg.Simulation("Berlin-UMa", fc=2.53e9, seed=4)       # parameters measured in Berlin
ch = sim.run(roof, car)
power = ch.received_power_db()
at = np.arange(route.n_snapshots) * 0.25
los = np.zeros(at.size, bool)
for (a, s), b in zip(states, [m for m, _ in states[1:]] + [501]):
    los[(at >= a) & (at < b)] = s == "LOS"
print(f"{ch.n_snapshots} snapshots, {ch.n_paths} paths; median power {np.median(power[los]):.0f} dB in "
      f"LOS and {np.median(power[~los]):.0f} dB in NLOS")

# 2. The power delay profile over the distance, with a 20 MHz receiver
h = ch.frequency_response(20e6, 256, excess_delay=False)
pdp = 10 * np.log10(np.sum(np.abs(np.fft.ifft(h, axis=1)) ** 2, axis=(2, 3)) + 1e-30)
first = np.argmax(pdp > pdp.max(1, keepdims=True) - 25, axis=1) / 20e6
print(f"the first path moves from {first[0] * 1e6:.2f} to {first[-1] * 1e6:.2f} us along the route")

# 3. Turn the receive antenna: a dipole keeps the signal only while it stays aligned
tx = pg.Transmitter([0.0, 0.0, 1.5])
for slant in (0, 30, 60, 80):
    rx = pg.Receiver(position=[50.0, 0.0, 1.5], orientation=(180.0, 0.0, float(slant)))
    p = pg.analysis.los_channels(pg.Simulation("UMi", fc=2.53e9, seed=1), tx, rx).received_power_db()[0]
    print(f"receiver tilted sideways by {slant:2d} deg: {p:7.1f} dB")

# 4. A probe antenna separates the paths of a channel: directions and polarization
probe = analysis.sphere_test_array(2.53e9)
one = pg.Simulation("UMa", fc=2.53e9, seed=2).run(
    pg.Transmitter([0, 0, 25.0]), pg.Receiver(position=[60.0, 80.0, 1.5], array=probe))
ang = analysis.estimate_angles(one, probe)
xpr = analysis.estimate_xpr(one, probe, ang)
k = np.argsort(-one.path_info["power"])[:3]
for i in k:
    print(f"path {i:2d}: azimuth {ang['azimuth'][i]:6.1f} deg, elevation {ang['elevation'][i]:5.1f} deg, "
          f"vertical / horizontal {xpr['linear'][i]:5.1f} dB")

# 5. Two carriers at once, a third of the users indoors, 70 % low-loss buildings
net = pg.Layout.generate("regular", n_sites=3, isd=400.0, fc=[2.6e9, 3.5e9])
net.randomize_rx(30, radius=300.0, rng=1)
indoor = net.set_scenario("UMa", indoor_fraction=0.33, rng=2)
channels = net.get_channels(seed=3, o2i_low_loss=0.7, o2i_shared=True)
gain = np.array([[c.received_power_db()[0] for c in v] for v in channels.values()])
print(f"{len(channels)} links x 2 carriers, {indoor.sum()} users indoors; "
      f"3.5 GHz is {np.median(gain[:, 0] - gain[:, 1]):.1f} dB weaker (median)")

# 6. Save for MATLAB and read back only what is needed
mat = os.path.join(out, "drive.mat")
pg.save_channels(mat, ch)
part = pg.load_channels(mat, snapshots=slice(0, 1000, 10))[(1, 1)]
print(f"{os.path.getsize(mat) / 1e6:.1f} MB file with link size {pg.matfile.channel_dims(mat)[(1, 1)]}; "
      f"loaded {part.n_snapshots} snapshots of it")
net.to_kml(os.path.join(out, "network.kml"), antennas=True, res_deg=5.0)      # opens in Google Earth

# 7. Plots
try:
    import matplotlib
    matplotlib.use("Agg")
except ImportError:
    print('no Matplotlib: pip install "propagon[plot]" to see the plots')
else:
    grid = np.arange(-300.0, 301.0, 20.0)
    maps = pg.lsp_map(pg.Simulation("UMa", fc=2.6e9, seed=3), net.tx[0], grid, grid)
    array = pg.AntennaArray(4, 8, "V", "3gpp")
    for name, ax in {
        "layout": plotting.plot_layout(net, names=False),
        "delay-profile": plotting.plot_map(np.arange(200) / 20, at[::4], pdp[::4, :200], "power [dB]",
                                           vmin=pdp.max() - 60, vmax=pdp.max()),
        "delay-spread": plotting.plot_map(grid, grid, maps["DS"] * 1e9, "delay spread [ns]", layout=net),
        "beam": plotting.beam_explorer(array, fc=3.5e9, start=(25.0, -10.0)),
        "scatterers": plotting.plot_clusters(one),
    }.items():
        if name == "delay-profile":
            ax.set(xlabel="delay [us]", ylabel="distance [m]")
            ax.set_aspect("auto")
        ax.figure.savefig(os.path.join(out, name + ".png"), dpi=120)
    print("plots saved in", out)
