"""A car radar looks at people, bicycles, cars and drones (7.4).

Every swinging leg, spoke and rotor blade has its own speed. The radar sees
them all: the micro-Doppler that tells a person from a car.

Runs in about half a minute. python examples/83_radar_sees_people_and_wheels.py
"""
import numpy as np

import propagon as pg
from propagon import movers, radarscene

# 1. A person walks towards the radar -----------------------------------------
radar = radarscene.Radar.automotive(position=(0, 0, 0.7), beamwidth_deg=(80, 20))
print(f"radar: {radar.range_resolution:.2f} m and {radar.speed_resolution:.2f} m/s resolution, up to {radar.max_range:.0f} m "
      f"and {radar.max_speed:.1f} m/s")
walker = movers.pedestrian(speed=1.4, position=(12, 1, 0), heading=180)
data = radar.record(walker, duration=1.5)                       # samples of every chirp: (frames, chirps, tx, rx, samples)
print("samples:", data.samples.shape)
for d in data.detections(frame=10)[:3]:
    print(f"  echo at {d['range_m']:.2f} m, {d['speed']:+.2f} m/s, {d['azimuth_deg']:+.1f} degrees, SNR {d['snr_db']:.0f} dB")
s = data.spectrogram(range_m=(8, 13))
low, high = s.edges(0.01).T
print(f"the body moves at {np.median(s.mean_speed()):.1f} m/s, the fastest foot at {np.percentile(high, 90):.1f} m/s, "
      f"{2 * walker.info['strides_per_second']:.1f} steps per second")

# 2. Who is it? The spread of speeds tells ------------------------------------
fast = radarscene.Radar.automotive(chirp_period=20e-6, position=(0, 0, 0.7))
for name, body in (("person", movers.pedestrian(1.4, position=(12, 1, 0), heading=180)),
                   ("cyclist", movers.cyclist(4.0, position=(12, 1, 0), heading=180)),
                   ("car", movers.car(4.0, position=(12, 4, 0), heading=150))):
    v = body.info["speed"]
    s = fast.record(body, duration=0.4).spectrogram(range_m=(9, 17), oversample=2)
    seen = s.speed[(s.signal() > 0).any(0)]                     # speeds that stand out of the noise at some moment
    print(f"{name:8s} at {v:.1f} m/s: echoes from {seen[0]:+.1f} to {seen[-1]:+.1f} m/s")

# 3. The street answers too ---------------------------------------------------
scene = pg.Scene(ground_material="concrete")
scene.add_building([[2, 5], [30, 5], [30, 9], [2, 9]], 8.0, material="concrete")
tracer = pg.RayTracer(scene, max_depth=1)
street = radar.record(walker, frames=1, tracer=tracer)
r = street.range_doppler(0, remove_static=True)
P = r.power[r.speed > 0.8].sum(0)
n = r.noise * np.sum(r.speed > 0.8)
print("with a wall beside the walker, moving echoes stand out at",
      ", ".join(f"{x:.1f} m" for x, p in zip(r.range_m, P) if p > 4 * n and 5 < x < 20))

# 4. A drone: motors and propellers -------------------------------------------
drone = movers.multirotor(rotors=4, span=0.35, radius=0.11, rpm=(5400, 5500, 5600, 5700), position=(15, 0, 6))
quick = radarscene.Radar(fc=24e9, bandwidth=250e6, n_samples=64, chirp_period=22e-6, n_chirps=4096, position=(0, 0, 1), power_dbm=20,
                         gain_dbi=15)
s = quick.record(drone, frames=1).spectrogram(range_m=(14, 18), oversample=2)
P = s.signal()[0]
motor = np.pi * 5700 / 60 * 0.024
for name, use in (("body", np.abs(s.speed) < 0.3), ("motor cases", (np.abs(s.speed) >= 0.3) & (np.abs(s.speed) < motor)),
                  ("propellers", np.abs(s.speed) >= motor)):
    print(f"drone, {name:11s}: {100 * P[use].sum() / P.sum():5.1f} % of the echo, up to {np.abs(s.speed[use & (P > 0)]).max():.0f} m/s")
print(f"the blade tips move at {drone.info['tip_speed']:.0f} m/s, the motor cases turn at {motor:.0f} m/s")

# 5. How strong is the echo? --------------------------------------------------
for name, body in (("person", walker), ("cyclist", movers.cyclist(4.0)), ("car", movers.car(10.0)), ("drone", drone)):
    sigma = radarscene.radar_cross_section(body, fc=77e9, azimuth_deg=[0, 45, 90], looks=60).mean(1)
    print(f"{name:8s} mean cross section at 77 GHz from the front, 45 degrees and the side: "
          + ", ".join(f"{10 * np.log10(q):.0f}" for q in sigma) + " dBsm")
