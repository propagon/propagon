"""Every scenario, every modality: traffic, camera, LiDAR and channels of the
same moments, and a dataset for every scenario of every channel model.

Runs on the CPU in about a minute; the images and the sequence file are
written to the current folder.
"""
import numpy as np

import propagon as pg
from propagon import multimodal as mm

# 1. Streets and traffic: cars, buses, trucks and people on the streets of a small city
scene = pg.city_grid(4, 4, seed=2, material="itu-brick")
net = mm.grid_streets(4, 4)
traffic = mm.simulate_traffic(net, vehicles=24, pedestrians=16, duration=3, dt=0.2, seed=1)
print(net)
print(traffic)
print(f"closest two vehicles come: {min(traffic.min_clearance(i) for i in range(len(traffic))):.2f} m")

# 2. Sensors: a camera and a LiDAR on a roadside unit, a LiDAR on the roof of a car
rsu = (-9.3, -9.3, 6.0)
car = next(n for i, (n, k) in enumerate(zip(traffic.names, traffic.kinds)) if k == "car" and traffic.present[:, i].all())
camera = mm.CameraSensor("camera", rsu, yaw=45, pitch=18, fov_deg=65, width=640, height=360)
lidars = [mm.Lidar("rsu lidar", rsu, fov_deg=(-60, 5)), mm.Lidar("car lidar", (-0.3, 0, 1.9), host=car, motion=True)]

# 3. Record: at every moment the ray tracer, the camera and the LiDARs see the same scene
seq = mm.record(scene, traffic, transmitters={"rsu": rsu}, receivers="all", carriers=28e9, cameras=[camera], lidars=lidars, streets=net)
print(seq)
shot = seq.data("camera", 0)
pg.save_png(shot["rgb"], "camera.png")
pg.save_png(mm.colorize_labels(shot["labels"]), "labels.png")
print("in the picture:", ", ".join(f"{b['name']} ({b['pixels']} px)" for b in shot["boxes"]))
print("LiDAR returns per sweep:", [len(seq.data("car lidar", i)["range"]) for i in range(3)])

# 4. Labels from the channels: line of sight, what blocks it, and the best beam
t = seq.link_table("rsu")
b = t["blocker"][t["present"]]
print(f"links: {b.size}, line of sight {np.mean(b == -1):.0%}, behind a building {np.mean(b == -2):.0%}, behind a road user {np.mean(b >= 0):.0%}")
best = seq.beam_powers("rsu", n_beams=32, orientation=(45, 0, 0)).argmax(-1)
print("best of 32 beams for the first users:", best[0, :8])

# 5. One file with everything, and a PyTorch dataset of (image, position, best beam)
path = seq.save("crossing")
again = mm.load_sequence(path)
print(path, "->", again)
try:
    data = again.to_torch("camera", "rsu", n_beams=32, orientation=(45, 0, 0))
    print("training samples:", len(data), "| image", tuple(data[0][0].shape), "| best beam", int(data[0][2]))
except ImportError:
    print("pip install torch for the PyTorch dataset")

# 6. A dataset for every scenario of every channel model
catalog = mm.scenario_catalog()
print(f"\n{len(catalog)} scenarios, for example:")
for id in ("38.901/UMa", "38.811/Urban", "37.885/V2X-Highway", "38.901-isac/UMi-human-monostatic", "tcsl/UMi"):
    d = mm.make_dataset(id, n=50, seed=1)
    print(f"  {id:34s} H {d['H'].shape}  {mm.catalog_entry(id).title}")
