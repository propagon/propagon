"""Studies that make data: streets with cameras, LiDAR and radio, and datasets of every scenario, on ``propagon.multimodal``."""
from __future__ import annotations

import warnings

import numpy as np

import propagon as pg
from propagon import multimodal as mm
from propagon.backend import subcarrier_frequencies
from propagon.multimodal.sensors import LABELS

from . import bars, cdf, choice, fmt, frames, lines, number, several, study, table, whole

SEED = whole("seed", "Random seed", 1)
KINDS = [("Building", (150, 160, 172), ("building", "structure", "object")), ("Ground", (84, 96, 112), ("ground", "road", "sidewalk", "crosswalk")),
         ("Vehicle", (57, 135, 229), ("car", "van", "bus", "truck")), ("Person", (231, 102, 36), ("pedestrian", "child"))]
MOST_BYTES = 400e6


def _boxed(shot):
    """The camera picture with a frame around every road user in it."""
    rgb = shot["rgb"]
    rgb = np.array(rgb if rgb.dtype == np.uint8 else np.clip(255 * rgb, 0, 255), np.uint8)
    h, w = rgb.shape[:2]
    for b in shot["boxes"]:
        if b["pixels"] < 30:
            continue
        x0, y0, x1, y1 = (int(np.clip(v, 0, m - 1)) for v, m in zip(b["bbox"], (w, h, w, h)))
        color = KINDS[3][1] if b["category"] in KINDS[3][2] else (255, 214, 64)
        rgb[y0:y1 + 1, [x0, x1]] = color
        rgb[[y0, y1], x0:x1 + 1] = color
    return rgb


def _above(sweep, reach=28.0, size=(640, 360)):
    """The LiDAR points from above, north up, with the sensor in the middle."""
    w, h = size
    out = np.zeros((h, w, 3), np.uint8) + np.array([10, 12, 15], np.uint8)
    d, scale = sweep["world"][:, :2] - np.asarray(sweep["position"])[:2], h / (2 * reach)
    x, y = np.round(w / 2 + scale * d[:, 0]).astype(int), np.round(h / 2 - scale * d[:, 1]).astype(int)
    for name, color, labels in (KINDS[1], KINDS[0], KINDS[2], KINDS[3]):
        k = np.isin(sweep["labels"], [LABELS[v] for v in labels]) & (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1)
        r = range(2) if name != "Ground" else range(1)
        for a in r:
            for b in r:
                out[y[k] + a, x[k] + b] = color
    out[h // 2 - 3:h // 2 + 4, w // 2 - 3:w // 2 + 4] = 255
    return out


@study("system", "streets", "Streets with camera, LiDAR and radio",
       "Cars and people move through a city while a roadside unit records camera pictures, LiDAR sweeps and the radio channel to all of them at the same moments. The recording is saved as one file for training.",
       [whole("vehicles", "Vehicles", 24, 1, 200), whole("people", "People on foot", 16, 0, 300), number("seconds", "Recorded time", 2, 0.1, 120, "s"), number("every", "A moment every", 0.25, 0.05, 5, "s"),
        number("fc", "Carrier frequency", 28, 0.5, 140, "GHz"), choice("place", "The sensors and the antenna are", "corner", {"corner": "At a street corner, 6 m high", "car": "On a moving car"}),
        several("sensors", "Sensors", ["camera", "lidar"], {"camera": "Camera", "lidar": "LiDAR"}), choice("beams", "Beams of the antenna", 32, [8, 16, 32, 64]), SEED], memory=2.0)
def streets(p, ctx):
    if p["seconds"] / p["every"] > 400:
        raise ValueError("That is more than 400 moments. Record for a shorter time or less often")
    n = 4
    scene, net = pg.city_grid(n, n, seed=p["seed"] + 1, material="itu-brick"), mm.grid_streets(n, n)
    ctx.progress(0.01, "Driving")
    traffic = mm.simulate_traffic(net, vehicles=p["vehicles"], pedestrians=p["people"], duration=p["seconds"], dt=p["every"], seed=p["seed"])
    yaw = 45
    if p["place"] == "corner":
        at, host, car = (-9.3, -9.3, 6.0), None, None
        cam = dict(yaw=yaw, pitch=18, fov_deg=65)
        lidar = mm.Lidar("lidar", at, fov_deg=(-60, 5))
    else:
        host = next((a for i, (a, k) in enumerate(zip(traffic.names, traffic.kinds)) if k == "car" and traffic.present[:, i].all()), None)
        if host is None:
            raise ValueError("No car stays in the streets for the whole time. Take more vehicles or a shorter time")
        at, car = host, host
        cam = dict(yaw=0, pitch=4, fov_deg=80, host=car)
        lidar = mm.Lidar("lidar", (-0.3, 0, 1.9), host=car, motion=True)
    use = p["sensors"]
    seq = mm.record(scene, traffic, transmitters={"unit": at}, receivers="all", carriers=p["fc"] * 1e9, streets=net, seed=p["seed"],
                    cameras=[mm.CameraSensor("camera", at if host is None else (0.6, 0, 1.4), width=640, height=360, **cam)] if "camera" in use else [], lidars=[lidar] if "lidar" in use else [],
                    progress=lambda i, m: ctx.progress(0.03 + 0.87 * i / m, "Recording"))
    t = np.asarray(seq.times, float)
    t = t - t[0]
    ctx.progress(0.92, "Looking at the links")
    link = seq.link_table("unit")
    here = link["present"] & (link["distance"] > 0.5)
    b, gain = link["blocker"], link["gain_db"]
    share = lambda k: 100 * np.array([(k[i] & here[i]).sum() / max(1, here[i].sum()) for i in range(len(t))])  # noqa: E731
    names = [f"{v:.2f} s" for v in t]
    show = np.unique(np.linspace(0, len(t) - 1, min(len(t), 24)).round().astype(int))
    charts = []
    if "camera" in use:
        shots = [seq.data("camera", int(i)) for i in show]
        charts += [frames("Camera", [_boxed(s) for s in shots], [names[i] for i in show]), frames("What the camera sees", [mm.colorize_labels(s["labels"]) for s in shots], [names[i] for i in show], note="Every pixel is labelled: buildings, road, sidewalk, vehicles and people.")]
    if "lidar" in use:
        sweeps = [seq.data("lidar", int(i)) for i in show]
        charts.append(frames("LiDAR from above", [_above(s) for s in sweeps], [names[i] for i in show], [(a, "#%02x%02x%02x" % c) for a, c, _ in KINDS]))
    steady = [i for i in range(len(seq.receivers)) if here[:, i].all() and np.isfinite(gain[:, i]).all()]
    near = sorted(steady, key=lambda i: link["distance"][:, i].mean())[:6]
    if near:
        charts.append(lines("Path gain of the nearest road users", "Time (s)", "dB", [(seq.receivers[i], t, gain[:, i]) for i in near]))
    charts.append(lines("What is in the way", "Time (s)", "Road users (%)", [("Nothing", t, share(b == -1)), ("A building", t, share(b == -2)), ("Another road user", t, share(b >= 0))], ylim=[0, 100]))
    beam = seq.beam_powers("unit", n_beams=p["beams"], orientation=(yaw if host is None else 0, 0, 0))
    ok = here & np.isfinite(beam.max(-1))
    if host is None and ok.any():                  # a panel on a car would have to turn with it
        charts.append(bars("Best beam", "Links", [str(i + 1) for i in range(p["beams"])], [("Links", np.bincount(beam.argmax(-1)[ok], minlength=p["beams"]))]))
    seq.save(ctx.file("streets.pgq"))
    return dict(kpis=[("Moments", len(t)), ("Radio links", int(here.sum())), ("In line of sight", f"{fmt(100 * np.mean(b[here] == -1))} %"), ("Behind another road user", f"{fmt(100 * np.mean(b[here] >= 0))} %")], charts=charts,
                tables=[table("Recording", ["What", "Amount"], [["Vehicles and people", len(traffic.names)], *([["Camera pictures, 640 x 360, with depth, labels and boxes", len(t)]] if "camera" in use else []),
                                                               *([["LiDAR points in a sweep (first sweep)", len(sweeps[0]["range"])]] if "lidar" in use else []), ["Links with every path", int(here.sum())]])],
                files=["streets.pgq"], notes=["Open the saved streets.pgq in Python with propagon.multimodal.load_sequence."])


# --------------------------------------------------------------------------- #
def _scenarios() -> dict:
    rows = [e for e in mm.scenario_catalog() if not e.id.startswith("vision/")]
    short = lambda s: s.split(" (see")[0].split(", ITU-R P.2040")[0]  # noqa: E731
    out = {e.id: f"{short(e.source)}: {e.title}" for e in rows}
    twice = {v for v in out.values() if list(out.values()).count(v) > 1}
    return dict(sorted(((k, f"{v} ({k.split('/')[1]})" if v in twice else v) for k, v in out.items()), key=lambda q: q[1]))


@study("system", "dataset", "Dataset of any scenario",
       "Channel matrices for machine learning from any scenario that Propagon knows: 3GPP, ITU, satellites, vehicles, WINNER, COST and measurement-based models. Saved as a NumPy file with positions, delays and path loss.",
       [choice("scenario", "Scenario", "38.901/UMa", _scenarios()), whole("n", "Links", 200, 1, 1000000), number("fc", "Carrier, 0 for the usual one", 0, 0, 1000, "GHz"), number("bw", "Bandwidth", 100, 0.1, 10000, "MHz"), whole("sc", "Subcarriers", 32, 1, 4096), SEED], memory=2.0)
def dataset(p, ctx):
    kw = dict(fc=p["fc"] * 1e9 or None, bandwidth=p["bw"] * 1e6, subcarriers=p["sc"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        two = mm.make_dataset(p["scenario"], n=2, seed=p["seed"], **kw)
        size = sum(np.asarray(two[k]).nbytes for k in two.keys()) / 2 * p["n"]
        if size > MOST_BYTES:
            raise ValueError(f"This dataset would have {size / 1e9:.1f} GB. Up to {MOST_BYTES / 1e6:.0f} MB fit here: take fewer links or subcarriers, or make it in parts in Code")
        ctx.progress(0.1, "Making channels")
        d = mm.make_dataset(p["scenario"], n=p["n"], seed=p["seed"], **kw)
    ctx.progress(0.8, "Saving")
    name = p["scenario"].replace("/", "_") + ".npz"
    d.save(ctx.file(name))
    H, e = d["H"], mm.catalog_entry(p["scenario"])
    f = subcarrier_frequencies(p["bw"], H.shape[1])
    power = 10 * np.log10(np.maximum(np.mean(np.abs(H) ** 2, axis=(2, 3)), 1e-300))
    charts = [cdf("Channel gain", "dB", [("All links", 10 * np.log10(np.maximum(np.mean(np.abs(H.reshape(len(H), -1)) ** 2, axis=1), 1e-300)))])]
    if H.shape[1] > 1:
        charts.append(lines("Gain over the band, first links", "Frequency from the carrier (MHz)", "dB", [(f"Link {i + 1}", f, power[i]) for i in range(min(6, len(H)))]))
    if "delay_spread" in d.keys():
        charts.append(cdf("Delay spread", "ns", [("All links", 1e9 * d["delay_spread"])]))
    kpis = [("Links", f"{len(d):,}"), ("Channel matrix", f"{H.shape[2]} x {H.shape[3]} antennas"), ("Carrier", f"{fmt(p['fc'] or e.fc / 1e9)} GHz")]
    if "los" in d.keys():
        kpis.append(("In line of sight", f"{fmt(100 * np.mean(d['los']))} %"))
    return dict(kpis=kpis, charts=charts, tables=[table("In the file", ["Name", "Size", "Type"], [[k, " x ".join(map(str, np.shape(d[k]))), str(np.asarray(d[k]).dtype)] for k in d.keys()])], files=[name],
                notes=[f"Source: {e.source}. The channel matrix H is links x subcarriers x user antennas x base station antennas.", f"Open {name} in Python with propagon.ai.datasets.load_dataset or numpy.load."])
