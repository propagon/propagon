"""A live digital twin: a model of a network that follows the real one.

The twin traces its streets again whenever a vehicle moves, learns from every
measurement report where it is wrong, and notices when a cell no longer does
what the plan says. A practice network stands in for a real one here.

Runs on the CPU in about a minute; the site and a recording are written to the
current folder.
"""
import time

import numpy as np

import propagon as pg
from propagon.twin import (LiveTracer, LiveTwin, PracticeNetwork, Recorder, Replay, SiteModel, read_reports,
                           report_from_rrc, report_to_rrc)

# 1. A site: buildings and cells in one document, with operations that can be undone
site = SiteModel.from_scene(pg.city_grid(4, 4, height=(12, 28), seed=1), name="sample city")
for name, x in (("west", -80), ("east", 80)):
    for i, azimuth in enumerate((30, 150, 270), 1):
        site.add("cell", f"{name}-{i}", position=[x, 0, 32], azimuth_deg=azimuth, downtilt_deg=8, power_dbm=43)
tower = site.add("building", footprint=[[-8, -8], [8, -8], [8, 8], [-8, 8]], height=45, material="itu-glass")
site.undo()
print(site, "| the tower is gone again:", tower not in site.things["building"])
site.save("sample-city.json")

# 2. Paths that keep up with the traffic: only what a moving bus changes is traced again
streets = site.copy()
streets.add("object", "bus 7", kind="bus", position=[-60, 0, 0], velocity=[12, 0, 0])
phones = np.c_[np.linspace(-90, 90, 60), np.full(60, 6.0), np.full(60, 1.5)]
live = LiveTracer(streets.scene)
live.trace([-80, 0, 32], phones, 3.5e9)
first = live.stats["seconds"]
for k in range(5):
    streets.set("object", "bus 7", position=[-60 + 12 * k, 0, 0])
    paths = live.trace([-80, 0, 32], phones, 3.5e9)
print(f"first trace {1e3 * first:.0f} ms, an update {1e3 * live.stats['seconds']:.0f} ms:", {k: live.stats[k] for k in ("retraced", "kept", "blocked", "on_objects")})
t = time.perf_counter()
full = pg.RayTracer(streets.scene).trace([-80, 0, 32], phones, 3.5e9)
print(f"the ray tracer needs {1e3 * (time.perf_counter() - t):.0f} ms for the same paths: {int(paths.valid.sum())} and {int(full.valid.sum())}")

# 3. Follow a network: 20 phones report every 2 seconds, vehicles send their tracks
network = PracticeNetwork(site, phones=20, vehicles=6, seed=1)
twin = LiveTwin(site, feeds=Recorder(network, "monday.jsonl"))
twin.run(until=60, interval=2)
a = twin.accuracy(1000)
print(f"after a minute: {twin.stats['used']} reports, {a['rms_db']:.1f} dB between forecast and measurement, "
      f"{a['within_2sd']:.0%} within two standard deviations; events: {len(twin.events)}")

# 4. Change something and tell nobody: a storm turns one antenna, another cell falls silent
network.change("east-1", azimuth_deg=90.0)
network.change("west-2", on=False)
twin.run(until=90, interval=2)
for e in twin.events:
    print(f"  {e.time - 60:4.0f} s later: {e.text}")

# 5. Ask the twin: coverage now, a change before anybody climbs the mast, and users with real schedulers
now = twin.map(spacing=10).summary()
print(f"map: {now['covered']:.0%} of the streets above -100 dBm, median {now['rate_p50'] / 1e6:.0f} Mbit/s for one user")
plan = twin.what_if(dict(op="set", what="cell", id="west-1", value=dict(downtilt_deg=2)),
                    dict(op="set", what="cell", id="west-3", value=dict(power_dbm=46)))
for k, (before, after) in plan.table().items():
    print(f"  {k:12s}{before / (1e6 if 'rate' in k else 1):9.2f} -> {after / (1e6 if 'rate' in k else 1):.2f}")
users = [r.position for r in list(twin.last_reports.values())[:6]]
served = twin.simulate(users, n_slots=200)
print("six phones, everybody downloading:", np.round(served.throughput_bps() / 1e6, 0), "Mbit/s")

# 6. Real messages: an RRC MeasurementReport (TS 38.331) with the position of the phone in it (TS 37.355)
home = (41.8757, -87.6243)
pci = {101 + i: c for i, c in enumerate(site.things["cell"])}
report = list(twin.last_reports.values())[0]
message = report_to_rrc(report, pci, origin=home)
back = report_from_rrc(message, pci, time=report.time, phone=report.phone, origin=home)
print(f"{len(message)} bytes on the air: {message[:12].hex()}...  serving {back.serving}, {len(back.levels)} cells, "
      f"position off by {np.hypot(*np.subtract(back.position, report.position[:2])):.1f} m")

# 7. Play the recording again, as fast as the computer can: the same twin comes out
again = LiveTwin("sample-city.json", feeds=Replay(read_reports("monday.jsonl")))
t = time.perf_counter()
again.run(interval=2)
print(f"{again.now:.0f} s of the network in {time.perf_counter() - t:.1f} s:", [e.text for e in again.events])

# 8. The same in the browser: a 3D editor and the live view
print("try: propagon twin sample-city.json --replay monday.jsonl --speed 5")
print(" or: propagon edit sample-city.json")
