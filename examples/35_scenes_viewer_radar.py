"""Scene files, the 3D viewer and radar targets (2.9).

1. Write a city with vehicles as Mitsuba XML (the format Sionna RT and
   Blender's Mitsuba add-on read) and as glTF, read both back and check that
   the ray tracer finds the same paths. Diffraction edges are found from the
   mesh triangles.
2. Open the city, its paths and a radio map in the 3D viewer (a standalone
   HTML page; in Jupyter or Colab ``pg.show(...)`` draws in the cell).
3. Radar: the physical-optics radar cross section of a car at 77 GHz, the
   echoes of a moving car through the city (delay, Doppler, power), and a
   TR 38.901 vehicle with five scattering points.

Runs in about 20 s.
"""
import tempfile
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import isac, radar
from propagon import radiomap as rm

out = Path(tempfile.mkdtemp())
fc = 28e9

# 1. Scene files ------------------------------------------------------------
city = pg.city_grid(3, 3, seed=2, material="itu-concrete")        # streets along x, y = +-40
city.add_object(pg.objects.car(name="car", position=(15.0, -38.0, 0.0), velocity=(13.9, 0.0, 0.0)))
city.add_object(pg.objects.bus(name="bus", position=(-40.0, 10.0, 0.0), orientation=(90.0, 0, 0)))
xml = pg.save_scene(city, out / "city" / "scene.xml", fc=fc)
glb = pg.save_scene(city, out / "city.glb")
print(f"wrote {xml} and {glb} ({glb.stat().st_size / 1e3:.0f} kB)")

tx = np.array([40.0, 0.0, 25.0])
rx = np.array([[40.0, 70.0, 1.5], [-40.0, 40.0, 1.5], [0.0, -40.0, 1.5], [70.0, -40.0, 1.5]])
ref = pg.RayTracer(city, max_depth=2).trace(tx, rx, fc)
for f in (xml, glb):
    back = pg.load_scene(f, objects=["car", "bus"])
    p = pg.RayTracer(back, max_depth=2).trace(tx, rx, fc)
    same = np.allclose(np.sort(p.delay[p.valid]), np.sort(ref.delay[ref.valid]), atol=1e-12)
    print(f"{f.name}: {len(back.triangles()[0])} triangles, materials {sorted(m.name for m in back.materials)}, "
          f"{int(p.valid.sum())} paths, same delays as the original: {same}")

# 2. 3D viewer ---------------------------------------------------------------
surf = rm.ground(np.arange(-110, 111, 4.0), np.arange(-110, 111, 4.0), 1.5, city)
rmap = pg.radio_map([tx], surf, fc, scene=city, max_depth=1)
view = pg.show(city, paths=ref, radio_map=rmap, title="City at 28 GHz", filename=out / "city.html")
print(f"3D view: {out / 'city.html'} ({len(view.html) / 1e3:.0f} kB, {view.data['paths']['count']} paths)")

# 3. Radar --------------------------------------------------------------------
car = city.objects["car"]
az = np.arange(0, 181, 15)
S = radar.monostatic_pattern(car.world_triangles(), 77e9, az, 0.0)
print("car RCS at 77 GHz (dBsm, far field) vs azimuth:",
      ", ".join(f"{a}: {v:.0f}" for a, v in zip(az, radar.rcs_dbsm(S, "VV"))))

rt = pg.RayTracer(city, max_depth=1)
radar_pos = np.array([-40.0, -40.0, 6.0])                           # a roadside radar on a pole
e = radar.radar_echoes(rt, radar_pos, [radar_pos], "car", 77e9)
g = e.gain("V", "V")[0]
for k in np.argsort(-g)[:4]:
    if e.valid[0, k]:
        print(f"  echo: range {e.range_m[0, k] / 2:6.2f} m, Doppler {e.doppler[0, k]:8.1f} Hz, "
              f"power gain {10 * np.log10(g[k]):6.1f} dB")
print(f"  {int(e.valid.sum())} echoes; near field: {e.info['near_field']} "
      f"(the far field of a car at 77 GHz starts at {e.info['far_field_distance_m'] / 1e3:.1f} km)")

veh = isac.SensingTarget(position=(0.0, 38.0, 0.0), kind="vehicle-5", orientation=(0.0, 0.0, 0.0),
                         velocity=(-10.0, 0.0, 0.0))
e5 = radar.radar_echoes(rt, [40.0, 38.0, 6.0], [[40.0, 38.0, 6.0], [-40.0, 42.0, 1.5]], veh, 28e9, min_gain_db=-160.0)
print(f"TR 38.901 vehicle, 5 scattering points: {e5.valid.sum(1)} echoes above -160 dB at the two receivers, "
      f"total gains {np.round(e5.gain_db(), 1)} dB")
