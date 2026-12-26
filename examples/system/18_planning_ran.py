"""Propagon System 3.2: network planning and more RAN.

1. Poisson networks: the closed-form coverage of the PPP downlink (Andrews,
   Baccelli and Ganti 2011; Dhillon et al. 2012) against Monte Carlo, the
   mean rate, the MISR and the SIR gain of the hexagonal lattice; and a
   Poisson urban macro network against the hexagonal one of the same site
   density through the System loop.
2. Planning: neighbour relations, PCIs and a three-channel frequency plan on
   the 57-cell urban macro network; capacity planning on a ray-traced city
   (25 candidate rooftop sites, 300 users).
3. Carrier aggregation (3.5 GHz + 2.1 GHz, joint and independent schedulers,
   all and half of the users CA-capable) and dual connectivity (2.1 GHz
   macro + 3.5 GHz small cells) with the split bearer.
4. NR V2X Mode 2 on the TR 37.885 highway: sensing and random selection,
   PRR against distance, compared with the TR 38.885 company results, and
   the random-selection closed form.
5. Edge computing: local, all-edge and best-response offloading, and the
   server queues against M/M/1.

    python examples/system/18_planning_ran.py            # ~5 minutes on 4 cores
    python examples/system/18_planning_ran.py --quick    # ~1.5 minutes
"""
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

import propagon as pg
import propagon.system as ps
from propagon.antenna import AntennaArray
from propagon.coverage import Site
from propagon.system import carriers, mec, planning, sidelink, stochastic
from propagon.system.batched import BatchedSimulation
from propagon.system.rtnet import rt_link_budget, rt_users

quick = "--quick" in sys.argv
out = Path(__file__).resolve().parents[2] / "docs" / "system-ran.json"
R = dict(quick=quick, system_version=ps.__version__)
f = lambda a, n=4: [None if not np.isfinite(v) else round(float(v), n) for v in np.asarray(a, float).ravel()]  # noqa: E731


def cdf(x, n=40):
    x = np.sort(np.asarray(x, float))
    q = np.linspace(0, 1, n)
    return dict(x=f(np.quantile(x, q), 3), y=f(q, 3))


# ---------------------------------------------------------------- 1. PPP
t0 = time.time()
T = np.arange(-10.0, 21.0, 2.0)
checks = stochastic.coverage_check(T, n_drops=8000 if quick else 40000, seed=1)
R["ppp"] = dict(T_db=f(T, 1), checks=[dict(label=c.label, closed=f(c.closed_form), mc=f(c.monte_carlo),
                                           max_error=round(c.max_error, 4)) for c in checks],
                mean_rate_alpha4=round(stochastic.mean_rate(alpha=4.0), 4),
                sir_gain=stochastic.sir_gain(4.0, n_drops=5000 if quick else 20000, seed=2))
print("ppp", [(c.label, round(c.max_error, 4)) for c in checks], R["ppp"]["sir_gain"]["gain_db"])
# Poisson vs hexagonal network with the same site density, TR 38.901 UMa, through the System loop
isd = 500.0
dens = 1e6 / (np.sqrt(3) / 2 * isd ** 2)                              # sites per km2 of the hexagonal grid
hexn = ps.Network.hexagonal(isd=isd, n_rings=2, sectors=3)
rows = []
for name, mk in (("hexagonal", lambda s: hexn),
                 ("poisson", lambda s: stochastic.poisson_network(dens, 2500.0, sectors=3, seed=s))):
    geo, cell = [], []
    for s in range(1 if quick else 3):
        net = mk(s)
        ues = net.drop_ues(per_cell=10, seed=s + 1) if name == "hexagonal" else \
            stochastic.poisson_users(net, n=net.n_cells * 10, seed=s + 1)
        lb = ps.link_budget(net, ues, seed=s + 1)
        geo.append(lb.geometry_db)
        r = BatchedSimulation([lb], n_slots=60 if quick else 150, seed=s).run()
        cell.append(r.results()[0].summary()["cell_throughput_mbps"])
    g = np.concatenate(geo)
    rows.append(dict(layout=name, geometry=cdf(g), geometry_p5=round(float(np.percentile(g, 5)), 2),
                     geometry_p50=round(float(np.median(g)), 2), cell_mbps=round(float(np.mean(cell)), 2)))
R["ppp"]["networks"] = rows
R["ppp"]["density_per_km2"] = round(dens, 3)
print("ppp networks", [(r["layout"], r["geometry_p50"], r["cell_mbps"]) for r in rows], round(time.time() - t0, 1))

# ---------------------------------------------------------------- 2. planning
t0 = time.time()
net = ps.Network.hexagonal(isd=500, n_rings=2, sectors=3)
ues = net.drop_ues(per_cell=10, seed=1)
lb = ps.link_budget(net, ues, seed=1)
nb = planning.neighbour_relations(lb)
pci = planning.plan_pci(nb, net.site_of_cell, [c.azimuth for c in net.cells])
fp = planning.plan_frequencies(lb, 3, anneal_steps=8000 if quick else 40000)
sector = np.array([k % 3 for k in range(net.n_cells)])
cases = dict(reuse1=lb, plan=dataclasses.replace(lb, network=fp.network),
             sector=dataclasses.replace(lb, network=planning._with_channels(net, sector, 20e6)))
freq = {}
for k, v in cases.items():
    s = v.sinr_db()
    freq[k] = dict(cdf=cdf(s), p5=round(float(np.percentile(s, 5)), 2), p50=round(float(np.median(s)), 2),
                   sum_log2=round(float(np.log2(10 ** (s / 10)).sum()), 1))
R["planning"] = dict(neighbours=nb.summary(), pci=dict(plan=pci.conflicts, random=pci.random_conflicts, **pci.info),
                     frequency=freq)
print("planning", nb.summary(), pci.conflicts, {k: (v["p5"], v["p50"]) for k, v in freq.items()})
# capacity planning on a ray-traced city
sc = pg.city_grid(6, 6, seed=3)
cross = [-160, -80, 0, 80, 160]
ant = AntennaArray(2, 2, "X", "3gpp")
S = []
for i, x in enumerate(cross):
    for j, y in enumerate(cross):
        S += Site.tri_sector((float(x), float(y), 25.0), 40.0, ant, downtilt_deg=10, name=f"site-{i}{j}")
cnet = ps.Network.from_sites(S, fc=3.5e9, bandwidth=20e6, scenario="UMi")
cues = rt_users(sc, n=120 if quick else 300, seed=4)
t1 = time.time()
clb = rt_link_budget(cnet, cues, tracer=pg.RayTracer(sc, max_depth=2, diffraction=True), seed=1)
t_trace = time.time() - t1
cap = []
for dm in (0.5, 1.0, 2.0):
    cp = planning.capacity_plan(clb, demand_mbps=dm, target=0.95)
    xy = np.array([cnet.cells[np.flatnonzero(cnet.site_of_cell == s)[0]].position[:2] for s in cp.sites])
    cap.append(dict(demand_mbps=dm, sites=len(cp.sites), satisfied=f(cp.satisfied, 3), covered=f(cp.covered, 3),
                    served=f(cp.info["served_share"], 3), mean_mbps=f(cp.mean_rate_mbps, 3), site_xy=xy.tolist()))
R["planning"]["capacity"] = dict(candidates=int(cnet.n_sites), users=len(cues), trace_s=round(t_trace, 1), runs=cap,
                                 buildings=[[f(np.r_[b.footprint[:, 0], b.footprint[0, 0]], 1),
                                             f(np.r_[b.footprint[:, 1], b.footprint[0, 1]], 1)] for b in sc.buildings],
                                 candidates_xy=[list(map(float, p)) for p in
                                                {tuple(c.position[:2]) for c in cnet.cells}])
print("capacity", [(c["demand_mbps"], c["sites"], c["satisfied"][-1], c["served"][-1]) for c in cap],
      round(time.time() - t0, 1))

# ---------------------------------------------------------------- 3. CA and DC
t0 = time.time()
unet = ps.Network.hexagonal(isd=200, n_rings=1 if quick else 2, sectors=3, h_bs=10, scenario="UMi", fc=3.5e9,
                            bandwidth=20e6, power_dbm=44)
uues = unet.drop_ues(per_cell=6, seed=1)
cars = [dict(fc=3.5e9), dict(fc=2.1e9)]
slots = 80 if quick else 200
ca = {"single carrier": carriers.carrier_aggregation(unet, uues, cars[:1], n_slots=slots, seed=1).summary()}
for joint in (True, False):
    for share in (1.0, 0.5):
        r = carriers.carrier_aggregation(unet, uues, cars, ca_share=share, joint=joint, n_slots=slots, seed=1)
        ca[f"{'joint' if joint else 'independent'}, {int(share * 100)} % CA"] = r.summary()
R["ca"] = ca
print("ca", {k: (v["mean"], v["p5"], v.get("legacy_users", {}).get("mean")) for k, v in ca.items()})
mac = ps.Network.hexagonal(isd=500, n_rings=1, sectors=3, fc=2.1e9, scenario="UMa")
scn = mac.add_small_cells(per_cell=2, fc=3.5e9, power_dbm=30, seed=1)
small = ps.Network([c for c in scn.cells if c.layer == "micro"], mac.area, mac.wrap, mac.ue_rule)
dues = mac.drop_ues(per_cell=8, seed=2)
dc = carriers.dual_connectivity(mac, small, dues, n_slots=slots, seed=1)
split = {}
for d_ms in (0.0, 5.0, 20.0):
    sb = carriers.split_bearer(dc.mcg, dc.scg, 4e6, d_ms)
    split[str(d_ms)] = dict(p5=round(float(np.percentile(sb["throughput_bps"], 5) / 1e6), 3),
                            p50=round(float(np.median(sb["throughput_bps"]) / 1e6), 3),
                            split_p50=round(float(np.median(sb["split"])), 3),
                            gain_p50=round(float(np.median(sb["gain"])), 3))
R["dc"] = dict(summary=dc.summary(), info=dc.info, split_bearer=split,
               cdf=dict(mcg=cdf(dc.mcg / 1e6), best=cdf(dc.best_layer / 1e6), dc=cdf(dc.dc / 1e6)))
print("dc", dc.summary(), split, round(time.time() - t0, 1))

# ---------------------------------------------------------------- 4. sidelink
t0 = time.time()
sl = {}
for sch in ("sensing", "random"):
    prr, n = [], []
    for s in range(1 if quick else 3):
        r = sidelink.simulate_sidelink(sidelink.SidelinkConfig(scheme=sch), duration_s=3 if quick else 8,
                                       warmup_s=1.5, seed=s)
        prr.append(r.prr * r.n)
        n.append(r.n)
        info, fails = r.info, r.failures
    p = np.sum(prr, 0) / np.maximum(np.sum(n, 0), 1)
    sl[sch] = dict(edges=f(r.edges, 1), prr=f(p), prr_300_320=round(float(p[15]), 4), failures=fails, info=info)
ref = dict(broadcast_periodic_highway=dict(all_sources=[0.9938, 0.9615, 0.9577, 0.9471, 0.9969, 0.9974, 0.9940,
                                                        0.9842, 0.9815, 0.9893, 0.8879, 0.9471, 0.9389, 0.9695,
                                                        0.9828, 0.8714, 0.9590, 0.8684, 0.8472],
                                           long_term_sensing=dict(note2=0.9615, note7a=0.9815, note16=0.9828,
                                                                  note22=0.8684),
                                           random_note17=0.8714))
sl["tr38885"] = ref
rng = np.random.default_rng(10)
Lh = 20000.0
nv = rng.poisson(0.02 * Lh)
V = dict(x=rng.uniform(0, Lh, nv), y=np.zeros(nv), direction=np.ones(nv), speed=np.zeros(nv))
cfg = sidelink.SidelinkConfig(channel="ideal", scheme="random", ideal_threshold_db=3.0, packet_bytes=(300,),
                              packet_prob=(1.0,), mcs=4)
r = sidelink.simulate_sidelink(cfg, sidelink.Highway(length=Lh), duration_s=4 if quick else 10, warmup_s=0.5,
                               seed=1, vehicles=V)
noise = -174 + 10 * np.log10(r.info["subchannels_per_tx"] * 10 * 12 * 30e3) + 9
snr1 = 23 - (32.4 + 20 * np.log10(6)) - noise
a = r.info["transmitters"] / r.info["vehicles"]
cf = sidelink.prr_random_closed_form(r.edges[:-1] + 10, nv / Lh, a, r.info["resources"], r.info["slots_per_period"],
                                     3.0, snr1)
sl["closed_form_check"] = dict(edges=f(r.edges, 1), sim=f(r.prr), closed=f(cf),
                               max_error=round(float(np.nanmax(np.abs(r.prr - cf))), 4))
R["sidelink"] = sl
print("sidelink", sl["sensing"]["prr_300_320"], sl["random"]["prr_300_320"], sl["closed_form_check"]["max_error"],
      round(time.time() - t0, 1))

# ---------------------------------------------------------------- 5. MEC
t0 = time.time()
mnet = ps.Network.hexagonal(isd=200, n_rings=1, sectors=3, h_bs=10, scenario="UMi", fc=3.5e9, bandwidth=100e6,
                            power_dbm=44)
mlb = ps.link_budget(mnet, mnet.drop_ues(per_cell=5, seed=1), seed=1)
tk = mec.Tasks()
plan = mec.plan_offloading(mlb, tk)
pol = {}
for name, o in (("local", "local"), ("all to the edge", "edge"), ("best response", plan.offload)):
    res = mec.simulate_offloading(mlb, tk, o, duration_s=20 if quick else 60, seed=2)
    pol[name] = dict(res.summary(), cdf=cdf(res.latency_s * 1e3))
tk2 = mec.Tasks(f_server_hz=10e9, independent_work=True)
on = mec.uplink_rates(mlb)[0] > 0
on &= mec.uplink_rates(mlb, offloading=on)[0] > 1.2 * tk2.bits * tk2.rate_hz        # uplinks that can carry their tasks
res = mec.simulate_offloading(mlb, tk2, on, duration_s=100 if quick else 600, seed=3)
site = mnet.site_of_cell[mlb.serving]
mm1 = []
for s_ in np.unique(site):
    m = res.edge & (site[res.user] == s_)
    lam = ((site == s_) & on).sum() * tk2.rate_hz
    mu = tk2.f_server_hz / tk2.cycles
    if m.any():
        mm1.append(dict(site=int(s_), load=round(lam / mu, 3), sim_ms=round(float(res.server_sojourn_s[m].mean() * 1e3), 2),
                        mm1_ms=round(float(mec.mm1_sojourn(lam, mu)) * 1e3, 2)))
R["mec"] = dict(policies=pol, plan=dict(plan.info, rounds=plan.rounds), mm1=mm1, tasks=dataclasses.asdict(tk))
print("mec", {k: (v["mean_ms"], v["edge_share"]) for k, v in pol.items()}, mm1, round(time.time() - t0, 1))

out.write_text(json.dumps(R, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
print("wrote", out)
