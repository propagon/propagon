"""Radio on the Moon and Mars: real hills, soil, dust, noise and relay satellites (8.0).

On the Moon there is no air that bends or weakens a wave. Hills, craters, the
short way to the horizon and the dry ground decide how far a radio reaches.
The ray tracer computes the whole wave over a height map: it bends around
crests and reflects off slopes in one step.

Downloads about 2 MB of a public height map of the lunar south pole (NASA/GSFC/MIT,
LOLA) and keeps it on disk. Runs in about half a minute. python examples/87_moon_and_mars.py
"""
import numpy as np

import propagon as pg
from propagon import fullwave as fw
from propagon import planets as pp
from propagon.orbit import ecef_to_enu, lunar_relays


def loss(paths):
    """Loss beyond free space in dB at every receiver, all waves added with their phases."""
    h = np.sum(np.where(paths.valid, paths.a[..., 0, 0] * np.exp(-2j * np.pi * paths.fc * paths.delay), 0), 1)
    free = pg.SPEED_OF_LIGHT / (4 * np.pi * paths.fc * np.linalg.norm(paths.rx - paths.tx, axis=-1))
    return -20 * np.log10(np.maximum(np.abs(h), 1e-30) / free)


# 1. A mast on a ridge at the lunar south pole --------------------------------
lat, lon, fc = -89.45, -137.3, 2.4e9
terrain = pp.fetch_heights("moon", lat, lon, 4000, spacing=5)
moon = pg.Scene()
terrain.add_to(moon, mesh=False)                                  # no triangles: the waves use the heights themselves
print(f"{terrain.z.size} heights from {terrain.z.min():.0f} to {terrain.z.max():.0f} m around the mast ({terrain.source})")
print(f"smooth ground: the horizon of a 10 m mast is {pp.MOON.horizon(10) / 1000:.1f} km away on the Moon, "
      f"{pp.MARS.horizon(10) / 1000:.1f} km on Mars, {pp.EARTH.horizon(10) / 1000:.1f} km on Earth")

mast = np.array([0, 0, 10.0])
grid = np.arange(-1950, 1951, 100.0)
tracer = pg.RayTracer(moon, terrain_waves=dict(average=40))       # power averaged over 40 m
area = tracer.coverage(mast, grid, grid, 1.5, fc)
gain, seen = area["gain_db"], area["los"]
print(f"map of 4 x 4 km at 2.4 GHz: {100 * seen.mean():.0f} % of the places see the mast, "
      f"{100 * np.mean(gain > -130):.0f} % lose less than 130 dB")

# 2. A rover drives away behind the ridge ------------------------------------
way = np.arange(100, 1900, 100.0)
place = np.c_[way * np.cos(0.6), way * np.sin(0.6), 0 * way]
rover = place + [0, 0, 1.5] + np.c_[0 * way, 0 * way, terrain.height(place[:, 0], place[:, 1])]
paths = pg.RayTracer(moon, terrain_waves=True).trace(mast, rover, fc)
for d, L, s in list(zip(way, loss(paths), paths.los()))[::4]:
    print(f"   rover at {d:5.0f} m: {'in view' if s else 'hidden '}  {L:5.1f} dB beyond free space")

# 3. The same rover and a relay satellite ------------------------------------
relay = lunar_relays(["LCRNS"])
hours = np.arange(0, 30, 2.0)
sky = ecef_to_enu(relay.ecef(hours * 3600), lat, lon, terrain.elevation_at_origin, pp.MOON.radius)[0]
tracer = pg.RayTracer(moon, terrain_waves=True)
print(f"relay satellite, period {relay.orbit_period()[0] / 3600:.0f} h, for the rover at {way[-1]:.0f} m:")
for h, s in list(zip(hours, sky))[::2]:
    up = np.degrees(np.arctan2(s[2], np.hypot(s[0], s[1])))
    p = tracer.trace(s, rover[-1:], 2.2e9)
    print(f"   hour {h:2.0f}: {up:5.1f} degrees high, " + (f"{'in view' if p.los()[0] else 'behind a hill'}, {loss(p)[0]:5.1f} dB beyond free space" if p.valid.any() else "below the horizon"))

# 4. What a receiver hears ----------------------------------------------------
noon, night = (pp.ground_temperature(fc, "moon", 0.0, h) for h in (12, 0))
print(f"lunar ground at 2.4 GHz: {noon:.0f} K at noon and {night:.0f} K at midnight; a whip antenna picks up {pp.antenna_temperature(fc):.0f} K")

# 5. Air and dust of Mars ------------------------------------------------------
for name, medium in (("air", pp.mars_air()), ("dust on a normal day", pp.mars_dust(0.5)), ("dust in the storm of 2018", pp.mars_dust(8.5, 4.1))):
    print(f"Mars, {name}: {1000 * medium.loss_db(32e9):.1e} dB per km at 32 GHz")

# 6. An antenna on the ground --------------------------------------------------
r = np.array([20.0, 100, 500, 1500])
points = np.c_[0 * r, r, 0 * r + 2.5]
for name, soil in (("deep soil", pp.lunar_soil(26)), ("rock 18 m below", pp.lunar_soil(26, rock=18.0))):
    H = np.abs(soil.wire_field(4e6, 51.0, 0.05, points)[1][:, 2])  # a wire of 51 m at 4 MHz, as Apollo 17 laid out
    print(f"4 MHz wire on the ground, {name}: level at 100, 500, 1500 m against 20 m:", (20 * np.log10(H[1:] / H[0])).round(1), "dB")

# 7. Any profile, without a scene ----------------------------------------------
x, z = pp.fetch_profile("moon", (lat, lon), azimuth=100, length=4000, spacing=5)
wave = fw.TerrainWave(x, z, 450e6, height=10, ground=pp.lunar_soil(), radius=pp.MOON.radius)
print("450 MHz along one line: loss at 1, 2 and 3 km", wave.loss_db([1000, 2000, 3000], 1.5).round(1), "dB")
