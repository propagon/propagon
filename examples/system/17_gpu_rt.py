"""Propagon System 3.1: GPU and ray-traced networks.

1. The batched downlink loop (``BatchedSimulation``) against the reference
   ``SystemSimulation`` on two drops of the TR 38.901 urban macro network:
   same statistics, the same result on NumPy and PyTorch, and the speed as
   the batch grows (on the CPU here; ``device="cuda"`` on a GPU).
2. A ray-traced city network (6 x 6 blocks, three tri-sector sites, 90
   users): the full System loop on ray-traced channels against the same
   sites with the stochastic TR 38.901 UMi channel, equal and alpha-fair
   power control, and the network's SINR and rate maps.
3. Three users moving through the city, re-traced every 10 ms, through the
   batched loop: effective SINR, MCS and throughput per slot.
4. Base stations placed by gradient ascent through the ray tracer.

    python examples/system/17_gpu_rt.py            # ~6 minutes on 4 cores
    python examples/system/17_gpu_rt.py --quick    # ~1.5 minutes
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import propagon as pg
from propagon.antenna import AntennaArray
from propagon.coverage import Site
from propagon.radiomap import MapSurface
from propagon.system import Network, SystemSimulation, link_budget
from propagon.system.batched import BatchedSimulation, optimize_sites
from propagon.system.rtnet import (
    RTNetworkChannel,
    network_map,
    rt_link_budget,
    rt_trajectory,
    rt_users,
)

quick = "--quick" in sys.argv
out = Path(__file__).resolve().parents[2] / "docs" / "system-gpu-rt.json"
res = dict(quick=quick)
try:
    import torch
    torch.set_num_threads(4)
    have_torch = True
except ImportError:                                                  # pragma: no cover
    have_torch = False


def stats(s):
    return dict(cell=s["cell_throughput_mbps"], mean=s["user_throughput_mbps"]["mean"],
                p5=s["user_throughput_mbps"]["p5"], p50=s["user_throughput_mbps"]["p50"],
                bler=s["initial_bler"], mcs=s["mean_mcs"])


# --------------------------------------------------------------------------- #
# 1. batched loop vs reference
# --------------------------------------------------------------------------- #
T = 60 if quick else 200
net = Network.preset("38.901-UMa")
lbs = [link_budget(net, net.drop_ues(per_cell=5, seed=s), seed=s) for s in range(2)]
bs = BatchedSimulation(lbs, n_slots=T, backend="numpy")
rb = bs.run()
eq = []
for b, lb in enumerate(lbs):
    t = time.perf_counter()
    ref = SystemSimulation(lb, n_slots=T, seed=bs.sims[b].seed).run()
    t_ref = time.perf_counter() - t
    eq.append(dict(drop=b, reference=stats(ref.summary()), batched=stats(rb.results()[b].summary()),
                   corr=float(np.corrcoef(ref.delivered_bits, rb.delivered_bits[b])[0, 1]),
                   ref_slot_ms=1e3 * t_ref / T))
res["equivalence"] = dict(slots=T, users=int(rb.delivered_bits.shape[1]), cells=net.n_cells, drops=eq)
if have_torch:
    rt_ = BatchedSimulation(lbs, n_slots=T, backend="torch", precision="double").run()
    res["equivalence"]["torch_equals_numpy"] = bool(np.allclose(rt_.delivered_bits, rb.delivered_bits))
print("equivalence", json.dumps(res["equivalence"], indent=0)[:900])

# speed versus batch size
sizes = (1, 2, 4) if quick else (1, 2, 4, 8)
lbs8 = [link_budget(net, net.drop_ues(per_cell=5, seed=10 + s), seed=10 + s) for s in range(max(sizes))]
speed = []
for B in sizes:
    row = dict(drops=B, users=B * len(lbs8[0].ues))
    for be, prec in (("numpy", "double"),) + ((("torch", "single"),) if have_torch else ()):
        r = BatchedSimulation(lbs8[:B], n_slots=30, backend=be, precision=prec).run()
        row[f"{be}_slot_ms"] = round(r.timing["slot_ms"], 2)
        row[f"{be}_user_slots_per_s"] = round(r.timing["user_slots_per_s"])
    speed.append(row)
    print("speed", row)
res["speed"] = dict(rows=speed, reference_slot_ms_per_drop=round(float(np.mean([e["ref_slot_ms"] for e in eq])), 2),
                    cpu_cores=4, gpu=False)

# --------------------------------------------------------------------------- #
# 2. ray-traced city network
# --------------------------------------------------------------------------- #
sc = pg.city_grid(6, 6, seed=3)
ant = AntennaArray(2, 2, "X", "3gpp")
centres = [(-80.0, -80.0, 30.0), (80.0, -80.0, 30.0), (0.0, 80.0, 30.0)]        # street crossings
sites = []
for k, p in enumerate(centres):
    sites += Site.tri_sector(p, 40.0, ant, downtilt_deg=10, name=f"site{k + 1}")
fc, bw = 3.5e9, 20e6
rnet = Network.from_sites(sites, fc=fc, bandwidth=bw, scenario="UMi")
n_users = 45 if quick else 90
ues = rt_users(sc, n=n_users, seed=4, min_distance_to=centres, min_distance=15)
tracer = pg.RayTracer(sc, max_depth=2, diffraction=True)
t = time.perf_counter()
lb_rt = rt_link_budget(rnet, ues, tracer=tracer)
t_trace = time.perf_counter() - t
ch = RTNetworkChannel(lb_rt, n_sites=3)
Tn = 150 if quick else 400
t = time.perf_counter()
s_rt = SystemSimulation(lb_rt, channel=ch, n_slots=Tn, n_links=6).run().summary()
t_rt = time.perf_counter() - t
lb_38 = link_budget(rnet, ues, seed=4)
s_38 = SystemSimulation(lb_38, n_slots=Tn, n_links=6, seed=4).run().summary()
pc = {}
for mode in ("equal", "fair"):
    r = BatchedSimulation([lb_rt], channels=[ch], n_slots=Tn, power_control=mode,
                          backend="torch" if have_torch else "numpy", sim_kw=dict(n_links=6)).run()
    pc[mode] = stats(r.results()[0].summary())
cov = np.array(lb_rt.coupling_db.max(1))
res["rt_network"] = dict(blocks="6 x 6", sites=3, cells=rnet.n_cells, users=n_users, slots=Tn,
                         trace_s=round(t_trace, 2), sim_s=round(t_rt, 2),
                         los_share=float(lb_rt.los[np.arange(n_users), lb_rt.serving].mean()),
                         coupling_db_p50=float(np.median(cov)),
                         ray_traced=stats(s_rt), stochastic_umi=stats(s_38), power_control=pc,
                         positions=np.round(ues.position[:, :2], 1).tolist(),
                         serving=lb_rt.serving.tolist(),
                         buildings=[np.round(b.footprint, 1).tolist() for b in sc.buildings],
                         site_xy=[list(p[:2]) for p in centres])
print("rt network", json.dumps({k: res["rt_network"][k] for k in ("ray_traced", "stochastic_umi", "power_control")}))
step = 16.0 if quick else 8.0
xs = np.arange(-230.0, 230.0 + 1e-9, step)
X, Y = np.meshgrid(xs, xs)
P = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 1.5)]
surf = MapSurface(P, np.tile([0.0, 0.0, 1.0], (len(P), 1)), np.full(len(P), step * step), sc.inside(P) < 0,
                  kind="grid", shape=X.shape, u=xs, v=xs)
t = time.perf_counter()
nm = network_map(rnet, surf, tracer=tracer)
res["map"] = dict(step_m=step, shape=list(X.shape), x=xs.tolist(), summary=nm.summary(), map_s=round(time.perf_counter() - t, 1),
                  sinr_db=np.round(np.nan_to_num(nm.sinr_db, nan=-99.0), 1).tolist(),
                  serving=nm.serving.tolist())
print("map", nm.summary())

# --------------------------------------------------------------------------- #
# 3. moving users, re-traced
# --------------------------------------------------------------------------- #
one = Network.from_sites([Site((0.0, 0.0, 25.0), 30.0, AntennaArray(4, 1, "V", "3gpp"), 45.0, 8.0, "bs")],
                         fc=fc, bandwidth=bw)
start = np.array([[80.0, -200.0, 1.5], [-200.0, 80.0, 1.5], [0.0, 220.0, 1.5]])   # on the streets
vel = np.array([[0.0, 15.0, 0.0], [15.0, 0.0, 0.0], [0.0, -15.0, 0.0]])          # 54 km/h
Tt = 400 if quick else 2000
t = time.perf_counter()
tr = rt_trajectory(one, start, velocity=vel, n_slots=Tt, tracer=tracer, retrace_every=20,
                   ue_antenna=AntennaArray(1, 2, "V", "omni"))
t_tr = time.perf_counter() - t
rtj = BatchedSimulation.from_trajectory(tr, record=True, backend="torch" if have_torch else "numpy").run()
k = 10                                                                            # 5 ms bins for the plot
eff = rtj.trace["eff_db"][:, 0]
bits = rtj.trace["bits"][:, 0]
mcs = rtj.trace["mcs"][:, 0]
ack = rtj.trace["ack"][:, 0]
bins = Tt // k


def binned(a, f):
    """``f`` over bins of ``k`` slots, per user (None where undefined)."""
    out = []
    for u in range(a.shape[1]):
        row = []
        for i in range(bins):
            v = float(f(a[i * k:(i + 1) * k, u]))
            row.append(round(v, 2) if np.isfinite(v) else None)
        out.append(row)
    return out


with np.errstate(all="ignore"):
    res["trajectory"] = dict(slots=Tt, slot_ms=1e3 * tr.slot_s, bin_slots=k, speed_kmh=54, trace_s=round(t_tr, 1),
                             eff_db=binned(eff, np.nanmean),
                             mcs=binned(np.where(mcs >= 0, mcs, np.nan), np.nanmean),
                             mbps=binned(bits, lambda x: x.mean() / tr.slot_s / 1e6),
                             bler=[round(float(1 - ack[ack[:, u] >= 0, u].mean()), 3) for u in range(3)],
                             positions=np.round(tr.positions[::k, :, :2], 1).tolist(),
                             summary=stats(rtj.results()[0].summary()))
print("trajectory", res["trajectory"]["bler"], res["trajectory"]["summary"])

# --------------------------------------------------------------------------- #
# 4. site placement by gradient ascent
# --------------------------------------------------------------------------- #
if have_torch:
    sc4 = pg.city_grid(4, 4, seed=1)
    rt4 = pg.RayTracer(sc4, max_depth=2, diffraction=True)
    users4 = rt_users(sc4, n=60, seed=3).position
    start4 = [(-100.0, -100.0, 45.0), (-80.0, -115.0, 45.0), (-115.0, -80.0, 45.0)]
    t = time.perf_counter()
    opt = optimize_sites(rt4, start4, users4, fc, power_dbm=33.0, steps=6 if quick else 25, max_step=32.0,
                         bounds=((-160, 160), (-160, 160)))
    res["sites"] = dict(time_s=round(time.perf_counter() - t, 1), utility=np.round(opt.utility, 2).tolist(),
                        mean_mbps=np.round(opt.mean_rate, 3).tolist(), p5_mbps=np.round(opt.p5_rate, 3).tolist(),
                        positions=np.round(opt.positions[:, :, :2], 1).tolist(),
                        users=np.round(users4[:, :2], 1).tolist(),
                        buildings=[np.round(b.footprint, 1).tolist() for b in sc4.buildings])
    print("sites", res["sites"]["utility"], res["sites"]["mean_mbps"][-1], res["sites"]["p5_mbps"][-1])

out.write_text(json.dumps(res, indent=None))
print("wrote", out)
