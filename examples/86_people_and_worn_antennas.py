"""People who block links, hold phones and wear antennas (7.7).

Waves bend around a body, creep over its skin and reflect off it. The ray
tracer takes people as it takes buildings: they stand or walk through the
scene, swing their arms and legs, and carry phones, watches and belts along.

Runs in about 40 seconds. python examples/86_people_and_worn_antennas.py
"""
import numpy as np

import propagon as pg
from propagon import fullwave as fw
from propagon import movers


def level(paths, average=False):
    """Received level over free space at every receiver in dB; ``average``: the powers of all paths, as after small movements."""
    free = pg.SPEED_OF_LIGHT / (4 * np.pi * paths.fc * np.linalg.norm(paths.rx - paths.tx, axis=-1))
    if average:
        return 10 * np.log10(np.where(paths.valid, paths.path_gain(), 0).sum(1) / free ** 2)
    h = np.sum(np.where(paths.valid, paths.a[..., 0, 0] * np.exp(-2j * np.pi * paths.fc * paths.delay), 0), 1)
    return 20 * np.log10(np.abs(h) / free)


# 1. A person walks through a link of 8 m ------------------------------------
hall = pg.Scene()
hall.add_person("ben", position=(4, -1.0), heading=90, speed=1.2)
tracer, times = pg.RayTracer(hall, max_depth=0), np.arange(0, 1.67, 0.01)
for fc in (2.45e9, 28e9, 73e9):
    L = np.array([level(p)[0] for p in tracer.trace_series((0, 0, 1.2), [[8, 0, 1.2]], fc, times)])
    print(f"{fc / 1e9:5g} GHz: {-L.min():4.1f} dB at the deepest, {10 * np.sum(L < -3):3d} ms below -3 dB, up to {L.max():.1f} dB more than without him")

# 2. The phone in front of the chest and at the ear, base station at 40 m -----
for pose in ("browse", "call"):
    for fc in (3.5e9, 28e9):
        L = []
        for heading in range(0, 360, 45):
            street = pg.Scene()
            ben = street.add_person("ben", position=(40, 0), heading=heading)
            L.append(level(pg.RayTracer(street, max_depth=0).trace((0, 0, 10.0), ben.hold(pose), fc), average=True)[0])
        print(f"phone in the hand, {pose:6s} {fc / 1e9:4g} GHz: {np.min(L):6.1f} dB at worst, {np.max(L):4.1f} dB at best while he turns around")

# 3. From the belt to other places on the body while walking, small dipoles that stand up on the skin ------------------
park, dipole = pg.Scene(), pg.AntennaArray(element="dipole")
anna = park.add_person("anna", position=(0, 0), speed=1.3, height=1.7)
belt = anna.wear("belly", axis="out")
places = ["left wrist", "right ear", "chest", "back", "right ankle"]
series = pg.RayTracer(park, max_depth=0).trace_series(belt, [anna.wear(p, axis="out") for p in places], 2.45e9, np.arange(0, 1.1, 0.1))
gain = np.array([[20 * np.log10(np.abs(c.coeff.sum())) for c in p.to_channel(dipole, dipole)] for p in series])
for i, place in enumerate(places):
    print(f"belt to the {place:11s}: {np.median(gain[:, i]):6.1f} dB, from {gain[:, i].min():6.1f} to {gain[:, i].max():6.1f} dB during two steps")

# 4. An office with and without people ----------------------------------------
office, rng = pg.Scene(), np.random.default_rng(3)
for x0, y0, x1, y1 in ((0, -0.1, 8, 0), (0, 6, 8, 6.1), (-0.1, 0, 0, 6), (8, 0, 8.1, 6)):
    office.add_building([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 3, material="itu-plasterboard")
desks = np.stack(np.meshgrid(np.linspace(1.5, 7, 5), np.linspace(1, 5, 4), [0.8]), -1).reshape(-1, 3)
point, tracer = (0.3, 3, 2.2), pg.RayTracer(office, max_depth=1)
empty = {fc: tracer.trace(point, desks, fc).gain_db() for fc in (5.8e9, 60e9)}
for x, y in rng.uniform((1.5, 1), (7, 5), (6, 2)):
    office.add_person(position=(x, y), heading=rng.uniform(0, 360))
for fc, before in empty.items():
    loss = before - tracer.trace(point, desks, fc).gain_db()
    print(f"six people in the office at {fc / 1e9:3g} GHz: {np.sum(loss > 6)} of {len(desks)} desks lose more than 6 dB, the worst {loss.max():.0f} dB")

# 5. The same body, solved exactly -------------------------------------------
fc, lab = 900e6, pg.Scene()
ben = movers.pedestrian(speed=0, height=1.8, position=(2, 0, 0))
for part in ben.parts:
    part.shape.material = None                                       # of metal, for both ways
lab.add_body(ben, name="ben")
behind = np.array([(5, y, 1.2) for y in (0, 0.2, 0.4, 0.6)])
tracer = pg.RayTracer(lab, max_depth=0)
rays = level(tracer.trace((0, 0, 1.2), behind, fc))
exact = fw.FullWaveObject(fw.fuse(ben, 0.05), fc)
del lab.bodies["ben"]
print(f"metal person at 900 MHz, {exact.model.n_unknowns} unknowns")
for y, a, b in zip(behind[:, 1], rays, level(fw.trace_with_objects(tracer, (0, 0, 1.2), behind, exact, fc))):
    print(f"  {y:.1f} m beside the axis: {b:6.1f} dB exact, {a:6.1f} dB from the ray tracer")
