"""Studies of the System workspace: whole networks, on ``propagon.system``."""
from __future__ import annotations

import dataclasses
import math

import numpy as np

import propagon as pg
import propagon.system as ps

from . import bars, cdf, choice, fmt, heat, lines, number, numbers, several, study, table, whole

PRESETS = {
    "38.901-UMa": "Urban macro, TR 38.901", "38.901-UMi": "Urban micro, TR 38.901", "38.901-InH": "Indoor office, TR 38.901",
    "M.2412-InH-A": "Indoor hotspot, 4 GHz, M.2412", "M.2412-InH-B": "Indoor hotspot, 30 GHz, M.2412", "M.2412-InH-C": "Indoor hotspot, 70 GHz, M.2412",
    "M.2412-DenseUrban-A": "Dense urban, 4 GHz, M.2412", "M.2412-DenseUrban-B": "Dense urban, 30 GHz, M.2412",
    "M.2412-DenseUrban-C": "Dense urban with micro cells, M.2412", "M.2412-Rural-A": "Rural, 700 MHz, M.2412", "M.2412-Rural-B": "Rural, 4 GHz, M.2412",
    "M.2412-Rural-C": "Rural, large cells, M.2412", "M.2412-UMa-mMTC-A": "Massive IoT, 500 m, M.2412", "M.2412-UMa-mMTC-B": "Massive IoT, 1732 m, M.2412",
    "M.2412-UMa-URLLC-A": "Low latency, 4 GHz, M.2412", "M.2412-UMa-URLLC-B": "Low latency, 700 MHz, M.2412"}
SEED = whole("seed", "Random seed", 1)


def _outlines(shapes):
    """Building or cell outlines as one broken line."""
    x, y = [], []
    for s in shapes:
        s = np.asarray(s, float)
        x += [*s[:, 0], s[0, 0], np.nan]
        y += [*s[:, 1], s[0, 1], np.nan]
    return x, y


def _split(n, parts):
    """``n`` things in at most ``parts`` shares."""
    parts = max(1, min(n, parts))
    return [n // parts + (i < n % parts) for i in range(parts)]


# --------------------------------------------------------------------------- #
def _budget(job):
    p, seed = job
    net = ps.Network.preset(p["preset"], fc=p["fc"] * 1e9 if p["preset"].startswith("38.901") else None, seed=seed)
    lb = ps.link_budget(net, net.drop_ues(p["per_cell"], seed=seed), seed=seed, bias_db={"micro": p["bias"]} if "micro" in net.layers else None)
    micro = np.isin(lb.serving, net.cells_in("micro")) if "micro" in net.layers else np.zeros(lb.n_ues, bool)
    return -np.asarray(lb.coupling_serving_db), np.asarray(lb.geometry_db), np.asarray(lb.sinr_db()), micro


@study("system", "layout", "Network and coverage",
       "Sites, users and the link budget of a published evaluation layout: coupling loss, geometry, SINR and its map.",
       [choice("preset", "Network", "38.901-UMa", PRESETS), number("fc", "Carrier frequency", 6, 0.5, 100, "GHz", when={"preset": ["38.901-UMa", "38.901-UMi", "38.901-InH"]}),
        whole("per_cell", "Users per cell", 10, 1, 200), whole("drops", "User drops", 4, 1, 10000), number("bias", "Range extension of micro cells", 0, 0, 20, "dB", when={"preset": ["M.2412-DenseUrban-C"]}),
        choice("grid", "Map points per side", 61, [31, 61, 101]), SEED])
def layout(p, ctx):
    res = ctx.map(_budget, [(p, p["seed"] + k) for k in range(p["drops"])], 0, 0.7, "Dropping users")
    cl, geo, sinr, micro = (np.concatenate([r[i] for r in res]) for i in range(4))
    net = ps.Network.preset(p["preset"], fc=p["fc"] * 1e9 if p["preset"].startswith("38.901") else None, seed=p["seed"])
    if net.area[0] == "hex":
        h = net.area[2] * 1.4
        xs = ys = np.linspace(-h, h, p["grid"])
    else:
        (x0, x1), (y0, y1) = net.area[1], net.area[2]
        xs = np.linspace(x0, x1, p["grid"])
        ys = np.linspace(y0, y1, max(9, int(round(p["grid"] * (y1 - y0) / (x1 - x0)))))
    ctx.progress(0.75, "Computing the map")
    mp = ps.sinr_map(net, xs, ys, seed=p["seed"], shadowing=False, los_mode="expected", n_sinusoids=64, bias_db={"micro": p["bias"]} if "micro" in net.layers else None)
    pos = np.unique(net.positions[:, :2].round(1), axis=0)
    pos = pos[(np.abs(pos[:, 0] - xs.mean()) <= np.ptp(xs) / 2) & (np.abs(pos[:, 1] - ys.mean()) <= np.ptp(ys) / 2)]
    k = [("Cells", net.n_cells), ("Users", f"{sinr.size:,}"), ("Median SINR", f"{fmt(np.median(sinr))} dB"), ("SINR of the worst 5 %", f"{fmt(np.percentile(sinr, 5))} dB")]
    if micro.any():
        k.append(("Users on micro cells", f"{100 * micro.mean():.0f} %"))
    return dict(kpis=k, charts=[heat("SINR map", "x (m)", "y (m)", mp["sinr_db"], xs, ys, "dB", [("Sites", pos[:, 0], pos[:, 1])], note="Mean over line-of-sight states, without shadowing."),
                                cdf("SINR of the users", "dB", [("SINR", sinr), ("Geometry", geo)]), cdf("Coupling loss of the serving cell", "dB", [("Coupling loss", cl)])])


# --------------------------------------------------------------------------- #
TRAFFIC = {"full": "Full buffer", "ftp3": "File downloads (FTP model 3)", "CG": "Cloud gaming", "VR": "Virtual reality", "AR": "Augmented reality"}
NETS = {"uma": "Urban macro, 500 m, 21 cells", "umi": "Urban micro, 200 m, 21 cells", "uma57": "Urban macro, 500 m, 57 cells", **{k: v for k, v in PRESETS.items() if k.startswith("M.2412-InH") or k.startswith("M.2412-Dense")}}


def _network(name, fc, bw):
    if name in ("uma", "umi", "uma57"):
        kw = dict(isd=500, power_dbm=46.0 + 10 * np.log10(bw / 20)) if name != "umi" else dict(isd=200, h_bs=10.0, scenario="UMi", power_dbm=44.0 + 10 * np.log10(bw / 20))
        net = ps.Network.hexagonal(n_rings=2 if name == "uma57" else 1, wrap_around=True, fc=fc * 1e9, bandwidth=bw * 1e6, **kw)
        arr = ps.config1_bs_array(fc * 1e9)
        for c in net.cells:
            c.antenna = arr
        return net
    return ps.Network.preset(name)


def _traffic(p, kind=None, rate=None):
    kind = kind or p["traffic"]
    return None if kind == "full" else ps.FTPModel3(rate=p["files"]) if kind == "ftp3" else ps.XRTraffic(kind, rate or p["xr"])


def _drop(job):
    p, seed, kw, per_cell = job
    return ps.run_drops(_network(p["net"], p["fc"], p["bw"]), n_drops=1, per_cell=per_cell, seed=seed, traffic=_traffic(p), n_slots=p["slots"], **kw)[0]


@study("system", "scheduling", "Scheduling and throughput",
       "A network slot by slot: traffic, channel reports, scheduler, link adaptation and HARQ for every user on fading channels, with the KPIs of ITU-R and 3GPP.",
       [choice("net", "Network", "uma", NETS), number("fc", "Carrier frequency", 3.5, 0.5, 100, "GHz", when={"net": ["uma", "umi", "uma57"]}), choice("bw", "Bandwidth", 20, {20: "20 MHz", 40: "40 MHz", 100: "100 MHz"}, when={"net": ["uma", "umi", "uma57"]}),
        choice("direction", "Direction", "DL", {"DL": "Downlink", "UL": "Uplink"}), several("schedulers", "Schedulers", ["pf", "rr"], {"pf": "Proportional fair", "rr": "Round robin"}),
        choice("traffic", "Traffic", "full", TRAFFIC), number("files", "Files per second and user", 2, 0.01, 100, when={"traffic": ["ftp3"]}), number("xr", "Stream rate", 8, 0.1, 200, "Mbit/s", when={"traffic": ["CG", "VR", "AR"]}),
        whole("per_cell", "Users per cell", 6, 1, 60), whole("slots", "Slots", 200, 50, 100000), whole("drops", "User drops", 4, 1, 10000), SEED], memory=1.0)
def scheduling(p, ctx):
    jobs = [(p, p["seed"] + k, dict(scheduler=s, direction=p["direction"]), p["per_cell"]) for s in p["schedulers"] for k in range(p["drops"])]
    res = ctx.map(_drop, jobs, text="Simulating the network")
    names, rows, tp, sinr, delay, kpi = {"pf": "Proportional fair", "rr": "Round robin"}, [], [], [], [], []
    for i, s in enumerate(p["schedulers"]):
        rr = res[i * p["drops"]:(i + 1) * p["drops"]]
        k = ps.kpis(rr)
        m = [r.summary() for r in rr]
        t = np.concatenate([r.throughput_bps() for r in rr]) / 1e6
        rows.append([names[s], np.mean([v["cell_throughput_mbps"] for v in m]), np.mean(t), np.percentile(t, 5), np.median(t), np.mean([v["initial_bler"] for v in m]), np.mean([v["mean_mcs"] for v in m]), k.resource_utilization])
        tp.append((names[s], t))
        x, y = k.cdf("sinr", 100)
        sinr.append((names[s], x, 100 * np.asarray(y)))
        if p["traffic"] != "full":
            d = np.concatenate([(r.packets["done"] - r.packets["t"]) for r in rr]) * 1e3
            delay.append((names[s], np.where(np.isfinite(d), d, np.nan)))
            f = k.files or {}
            if "within_pdb" in f and p["traffic"] != "ftp3":
                kpi.append((f"Packets in time, {names[s].lower()}", f"{100 * f['within_pdb']:.1f} %"))
    ch = [cdf("User throughput", "Mbit/s", tp), lines("SINR of the transport blocks", "dB", "Share below (%)", sinr)]
    if delay:
        ch.append(cdf("Transfer time", "ms", delay, note="Of the packets that finished."))
    return dict(kpis=[(f"Cell throughput, {r[0].lower()}", f"{fmt(r[1])} Mbit/s") for r in rows] + kpi, charts=ch,
                tables=[table("Results", ["Scheduler", "Cell (Mbit/s)", "User mean (Mbit/s)", "User 5 % (Mbit/s)", "User median (Mbit/s)", "First error rate", "Mean MCS", "Resources used"], rows)])


# --------------------------------------------------------------------------- #
def _load(job):
    p, n, seed = job
    net = _network("uma", p["fc"], p["bw"])
    return ps.run_loads(net, [n], n_drops=1, seed=seed, n_slots=p["slots"], traffic=ps.XRTraffic(p["app"], p["rate"]))[n]


@study("system", "xr", "XR and gaming capacity",
       "How many users of one stream a cell carries: a user is satisfied when more than 99 % of its frames arrive in time (TR 38.838).",
       [choice("app", "Application", "CG", {"CG": "Cloud gaming (15 ms)", "VR": "Virtual reality (10 ms)", "AR": "Augmented reality (10 ms)"}), number("rate", "Stream rate", 30, 1, 200, "Mbit/s"),
        number("fc", "Carrier frequency", 3.5, 0.5, 100, "GHz"), choice("bw", "Bandwidth", 100, {20: "20 MHz", 40: "40 MHz", 100: "100 MHz"}), numbers("loads", "Users per cell", "2, 4, 6, 8", 1, 60, most=12),
        whole("slots", "Slots", 300, 100, 100000), whole("drops", "User drops", 2, 1, 10000), SEED], memory=1.2)
def xr(p, ctx):
    loads = sorted({int(v) for v in p["loads"]})
    res = ctx.map(_load, [(p, n, p["seed"] + 1000 * d) for n in loads for d in range(p["drops"])], text="Simulating the network", weight=lambda j: j[1])
    ks = [ps.kpis(sum(res[i * p["drops"]:(i + 1) * p["drops"]], [])) for i in range(len(loads))]
    cap = ps.xr_capacity(loads, [k.satisfied_ues for k in ks])
    lim = "" if cap < loads[-1] else "at least "
    return dict(kpis=[("Capacity", f"{lim}{fmt(cap)} users per cell" if np.isfinite(cap) and cap > 0 else f"below {loads[0]} users per cell")],
                charts=[lines("Satisfied users", "Users per cell", "%", [("Satisfied users", loads, [100 * k.satisfied_ues for k in ks]), ("Target", loads, [90] * len(loads), "dash")], ylim=[0, 100]),
                        lines("Frame delay", "ms", "Share below (%)", [(f"{n} users per cell", 1e3 * np.asarray(k.cdf("delay", 100)[0]), 100 * np.asarray(k.cdf("delay", 100)[1])) for n, k in zip(loads, ks)])],
                tables=[table("Loads", ["Users per cell", "Satisfied (%)", "Frames in time (%)", "Resources used (%)"], [[n, 100 * k.satisfied_ues, 100 * k.files["within_pdb"], 100 * k.resource_utilization] for n, k in zip(loads, ks)])])


# --------------------------------------------------------------------------- #
def _mu(job):
    from propagon.antenna import AntennaArray
    from propagon.system.fading import NetworkChannel
    p, users, seed = job
    if p["ports"] == 32:
        from propagon.system.imt2020 import bs_array_imt2020
        from propagon.system.imt2020_se import _layout
        bs = bs_array_imt2020(_layout("DenseUrban-A-32T"))[0]
    else:
        bs = AntennaArray(2, p["ports"] // 2, "X", "3gpp", v_spacing=0.8, h_spacing=0.5, electrical_tilt=102.0)
    net = ps.Network.hexagonal(isd=200, n_rings=1, wrap_around=True, fc=p["fc"] * 1e9, power_dbm=44, antenna=bs, bandwidth=20e6)
    lb = ps.link_budget(net, net.drop_ues(per_cell=p["per_cell"], seed=seed), seed=seed)
    ue = AntennaArray(1, 2, "VH", "omni", h_spacing=0.5)
    ch = NetworkChannel(lb, n_sites=3, ue_antenna=ue, seed=seed, cache=True)
    r = ps.MUMIMOSimulation(lb, n_slots=p["slots"], seed=seed, ue_antenna=ue, channel=ch, csi=p["csi"], max_users=1 if users == "su" else None).run()
    s = r.summary()
    return np.asarray(r.throughput_bps()) / 1e6, s["cell_throughput_mbps"], s["initial_bler"], np.asarray(r.mimo["layers_hist"], float), np.asarray(r.mimo["users_hist"], float)


@study("system", "mumimo", "Multi-user MIMO",
       "Several users on the same resources, separated by the precoder, against one user at a time on the same channels (dense urban, 21 cells, 20 MHz TDD).",
       [choice("ports", "Base station ports", 16, [8, 16, 32]), number("fc", "Carrier frequency", 3.5, 0.5, 30, "GHz"), whole("per_cell", "Users per cell", 5, 1, 30), choice("csi", "Channel knowledge", "srs", {"srs": "From uplink sounding", "ideal": "Ideal"}),
        whole("slots", "Slots", 60, 20, 10000), whole("drops", "User drops", 2, 1, 1000), SEED], memory=2.0)
def mumimo(p, ctx):
    names = {"su": "One user at a time", "mu": "Multi-user MIMO"}
    res = ctx.map(_mu, [(p, u, p["seed"] + d) for u in names for d in range(p["drops"])], text="Simulating the network")
    rows, tp, lay = [], [], []
    for i, n in enumerate(names.values()):
        part = res[i * p["drops"]:(i + 1) * p["drops"]]
        t = np.concatenate([r[0] for r in part])
        h, u = (sum(np.pad(r[j], (0, 40 - r[j].size)) for r in part) for j in (3, 4))
        rows.append([n, np.mean([r[1] for r in part]), np.percentile(t, 5), np.median(t), np.arange(40) @ h / max(h.sum(), 1), np.arange(40) @ u / max(u.sum(), 1), np.mean([r[2] for r in part])])
        tp.append((n, t))
        lay.append((n, 100 * h / max(h.sum(), 1)))
    top = 1 + max(int(np.flatnonzero(v).max()) for _, v in lay)
    return dict(kpis=[("Gain in cell throughput", f"{rows[1][1] / max(rows[0][1], 1e-9):.2f} times"), ("Cell throughput", f"{fmt(rows[1][1])} Mbit/s")],
                charts=[cdf("User throughput", "Mbit/s", tp), bars("Layers on a resource block group", "Share (%)", range(top), [(n, v[:top]) for n, v in lay])],
                tables=[table("Results", ["", "Cell (Mbit/s)", "User 5 % (Mbit/s)", "User median (Mbit/s)", "Mean layers", "Mean users", "First error rate"], rows)])


# --------------------------------------------------------------------------- #
CF = {"UL P-MMSE": ("uplink", "P-MMSE", {}), "UL LP-MMSE": ("uplink", "LP-MMSE", dict(distributed=True, lsfd="n-opt")), "UL MR": ("uplink", "MR", dict(distributed=True, lsfd="n-opt")),
      "UL small": None, "DL P-MMSE": ("downlink", "P-MMSE", {}), "DL LP-MMSE": ("downlink", "LP-MMSE", dict(distributed=True)), "DL MR": ("downlink", "MR", dict(distributed=True))}
CF_NAMES = {"P-MMSE": "Centralized (P-MMSE)", "LP-MMSE": "Distributed (LP-MMSE)", "MR": "Distributed (maximum ratio)", "small": "Small cells"}


def _cellfree(job):
    from propagon.system.cellfree import CellFreeEvaluation, cellfree_network
    p, seed = job
    n_ap, n_ant = (int(v) for v in p["aps"].split("x"))
    net = cellfree_network(n_ap=n_ap, n_ant=n_ant, n_ue=p["users"], tau_p=min(p["pilots"], p["users"]), ap_layout=p["layout"], seed=seed)
    ev = CellFreeEvaluation(net, n_real=p["real"], seed=seed + 1000)
    return {k: np.asarray(ev.cellular_uplink() if v is None else getattr(ev, v[0])(v[1], **v[2])) for k, v in CF.items()}, float(net.info["mean_serving_aps"])


@study("system", "cellfree", "Cell-free massive MIMO",
       "Many access points that serve every user together, against small cells on the same access points.",
       [choice("aps", "Access points", "100x4", {"100x4": "100 with 4 antennas", "400x1": "400 with 1 antenna", "36x4": "36 with 4 antennas", "64x2": "64 with 2 antennas"}), whole("users", "Users", 40, 2, 100),
        whole("pilots", "Pilots", 10, 1, 100), choice("layout", "Positions", "grid", {"grid": "Grid", "random": "Random"}), whole("real", "Channel realizations", 100, 10, 2000), whole("drops", "User drops", 6, 1, 10000), SEED], memory=1.5)
def cellfree(p, ctx):
    res = ctx.map(_cellfree, [(p, p["seed"] + k) for k in range(p["drops"])], text="Computing spectral efficiency")
    v = {k: np.concatenate([r[0][k] for r in res]) for k in CF}
    name = lambda k: CF_NAMES[k.split(" ")[1]]                                         # noqa: E731
    p10 = lambda k: float(np.percentile(v[k], 10))                                     # noqa: E731
    return dict(kpis=[("Access points per user", fmt(np.mean([r[1] for r in res]))), ("Gain of the weakest 10 % over small cells", f"{100 * (p10('UL LP-MMSE') / max(p10('UL small'), 1e-9) - 1):.0f} %")],
                charts=[cdf(f"{'Uplink' if d == 'UL' else 'Downlink'} spectral efficiency", "bit/s/Hz", [(name(k), v[k]) for k in v if k.startswith(d)]) for d in ("UL", "DL")],
                tables=[table("Spectral efficiency (bit/s/Hz)", ["", "Mean", "Median", "Weakest 10 %"], [[("Uplink, " if k[0] == "U" else "Downlink, ") + name(k)[0].lower() + name(k)[1:], v[k].mean(), np.median(v[k]), p10(k)] for k in v])])


# --------------------------------------------------------------------------- #
def _mobile(job):
    p, what, v, n, seed = job
    M = ps.mobility
    if p["case"] == "nr":
        net = ps.Network.preset("38.901-UMa", fc=3.5e9)
        hos = {f"Set {k}": M.Handover.set_36839(k, rsrp_period=0.02) for k in range(1, 6)}
        r = M.MobilitySimulation(net, hos, propagation=M.NetworkPropagation(net, seed=seed, n_sinusoids=64), speed_kmh=v, duration=p["duration"], n_ues=n, fading="EVA", beams=M.Beams(), seed=seed).run()
        return [dict(hof=q.hof_rate(), pp=q.pingpong_rate(), rlf=q.rlf_per_ue_s(), bsw=q.beam_switch_per_ue_s(), bf=q.beam_failure_per_ue_s(), rec=q.bfr_success_rate()) for q in r.values()]
    return M.calibrate_36839(p["case"], n_ues=n, duration=p["duration"], seed=seed, **({"speeds": (v,)} if p["case"] == "hotspot" else {})).rows


@study("system", "mobility", "Mobility and handover",
       "Users that move through the network: handover failures, ping-pongs and link failures for the five parameter sets of TR 36.839, next to the 3GPP companies.",
       [choice("case", "Case", "hotspot", {"hotspot": "Macro and pico hotspot, against 3GPP", "nr": "NR urban macro, 8 beams per cell"}), several("speeds", "Speeds", [30, 60], {3: "3 km/h", 30: "30 km/h", 60: "60 km/h", 120: "120 km/h"}),
        whole("ues", "Users", 24, 2, 1000), number("duration", "Duration", 60, 10, 3600, "s"), SEED], memory=0.8)
def mobility(p, ctx):
    sets = [f"Set {k}" for k in range(1, 6)]
    if p["case"] == "hotspot":
        rows = ctx.map(_mobile, [(p, None, v, p["ues"], p["seed"]) for v in p["speeds"]], text="Moving users")
        ch, tab, good, tot = [], [], 0, 0
        for v, rr in zip(p["speeds"], rows):
            for m, t in (("HOF rate overall %", "Handover failures"), ("ping-pong rate %", "Ping-pongs")):
                q = [r for r in rr if r["metric"] == m]
                ch.append(bars(f"{t} at {v} km/h", "%", sets[:len(q)], [("Propagon", [r["propagon"] for r in q]), ("3GPP mean", [r["average"] for r in q])]))
                for s, r in zip(sets, q):
                    ok = r["min"] - 1e-9 <= r["propagon"] <= r["max"] + 1e-9
                    good, tot = good + ok, tot + 1
                    tab.append([v, s, t, r["propagon"], r["average"], r["min"], r["max"]])
        return dict(kpis=[("Inside the range of the companies", f"{good} of {tot}")], charts=ch,
                    tables=[table("Against TR 36.839", ["km/h", "Parameters", "Measure (%)", "Propagon", "Companies, mean", "Lowest", "Highest"], tab)], notes=["Rates need many handovers: with few users or a short time they scatter."])
    parts = _split(p["ues"], ctx.cores)
    res = ctx.map(_mobile, [(p, None, v, n, p["seed"] + 100 * j) for v in p["speeds"] for j, n in enumerate(parts)], text="Moving users")
    mean = {v: [{k: float(np.nansum([r[s][k] * n for r, n in zip(res[i * len(parts):], parts)]) / sum(n for r, n in zip(res[i * len(parts):], parts) if r[s][k] == r[s][k]) if any(r[s][k] == r[s][k] for r in res[i * len(parts):(i + 1) * len(parts)]) else np.nan)
                 for k in res[0][0]} for s in range(5)] for i, v in enumerate(p["speeds"])}
    ch = [bars(t, y, sets, [(f"{v} km/h", [m[k] for m in mean[v]]) for v in p["speeds"]]) for k, t, y in (("hof", "Handover failures", "%"), ("pp", "Ping-pongs", "%"), ("bsw", "Beam switches", "Per user and second"), ("rlf", "Radio link failures", "Per user and second"))]
    return dict(charts=ch, tables=[table("Results", ["km/h", "Parameters", "Handover failures (%)", "Ping-pongs (%)", "Link failures (/s)", "Beam switches (/s)", "Beam failures (/s)", "Beams recovered (%)"], [[v, s, *m.values()] for v in p["speeds"] for s, m in zip(sets, mean[v])])])


# --------------------------------------------------------------------------- #
FRAMES = {"tdd": "TDD, DDDSU", "sbfd2": "Full duplex, XXXXU", "sbfd4": "Full duplex, XXXXX", "dynamic": "Dynamic TDD, DFFFU"}


def _duplex(job):
    from propagon.system import duplex_sim as D
    p, frame, seed = job
    sc = D.sbfd_scenario("UMa-FR1", per_cell=p["per_cell"], seed=seed)
    dl, ul = D.SBFD_LOADS["UMa-FR1"][p["load"]]
    pk = D.ftp3_traffic(len(sc["lb"].ues), p["slots"] * 0.5e-3, dl * 20 / p["per_cell"], ul * 20 / p["per_cell"], seed=seed + 1)
    f = D.FrameConfig.tdd() if frame == "tdd" else D.FrameConfig.dynamic("DFFFU") if frame == "dynamic" else D.FrameConfig.sbfd(int(frame[-1]))
    r = D.DuplexSimulation(frame=f, cli={"all": D.CLIConfig(), "none": D.CLIConfig.none()}[p["cli"]], flex_group=p["coord"], traffic=pk, n_slots=p["slots"], seed=seed + 2, samples_per_rbg=1, **sc).run()
    s = r.summary()
    return {d: (s[d]["average_upt_mbps"]["mean"], np.asarray(r.latency(d)["packet"]) * 1e3, s[d]["ru_type2"], s[d]["unfinished_rate"]) for d in ("DL", "UL")}


@study("system", "duplex", "Full duplex and dynamic TDD",
       "Uplink and downlink at the same time in the base station (SBFD, TR 38.858), with self-interference and interference between base stations and between users.",
       [several("frames", "Frames", ["tdd", "sbfd2", "dynamic"], FRAMES), choice("load", "Load", "medium", {"low": "Low", "medium": "Medium", "high": "High"}), choice("cli", "Cross-link interference", "all", {"all": "With", "none": "Without"}),
        choice("coord", "Dynamic TDD decided by", "cell", {"cell": "Each cell", "site": "Each site", "network": "The network"}), whole("per_cell", "Users per cell", 4, 1, 20), whole("slots", "Slots", 600, 100, 100000), whole("drops", "User drops", 1, 1, 1000), SEED], memory=1.5)
def duplex(p, ctx):
    n = p["drops"]
    res = ctx.map(_duplex, [(p, f, p["seed"] + 10 * d) for f in p["frames"] for d in range(n)], text="Simulating the network")
    part = {f: res[i * n:(i + 1) * n] for i, f in enumerate(p["frames"])}
    get = lambda f, d, i: float(np.nanmean([r[d][i] if r[d][i] is not None else np.nan for r in part[f]]))  # noqa: E731
    lat = lambda f, d: np.concatenate([r[d][1] for r in part[f]])                      # noqa: E731
    return dict(charts=[bars("Throughput while data waits", "Mbit/s", [FRAMES[f] for f in part], [("Downlink", [get(f, "DL", 0) for f in part]), ("Uplink", [get(f, "UL", 0) for f in part])])] +
                [cdf(f"{'Uplink' if d == 'UL' else 'Downlink'} packet delay", "ms", [(FRAMES[f], lat(f, d)) for f in part]) for d in ("UL", "DL")],
                tables=[table("Results", ["Frame", "Direction", "Throughput (Mbit/s)", "Median delay (ms)", "Resources used", "Unfinished packets"],
                              [[FRAMES[f], {"DL": "Downlink", "UL": "Uplink"}[d], get(f, d, 0), np.median(lat(f, d)) if lat(f, d).size else np.nan, get(f, d, 2), get(f, d, 3)] for f in part for d in ("DL", "UL")])])


# --------------------------------------------------------------------------- #
def _nes(job):
    from propagon.system import energy as E
    p, txru, off = job
    r = E.nes_run(p["load"], txru=txru, offset_db=off, n_slots=p["slots"], seed=p["seed"], per_cell=p["per_cell"], rate=E.NES_LOADS[p["load"]] * 10 / p["per_cell"])
    m = E.PowerModel(category=p["category"])
    e = {s: E.energy(r["activity"], r["kinds"], m, E.CommonSignals(float(s))) for s in (20, 40, 80, 160)}
    return dict(ru=float(r["ru"]), upt=r.get("upt_mean", np.nan) / 1e6, lat=r.get("latency_mean", np.nan) * 1e3, power={s: float(v.mean_power.mean()) for s, v in e.items()}, shares=e[20].shares()["time"])


@study("system", "energy", "Energy savings",
       "The power a network draws and what it saves with fewer antennas, less power or rarer synchronization signals (TR 38.864: 21 cells, 4 GHz, 100 MHz).",
       [choice("load", "Load", "light", {"very_low": "Very low", "low": "Low", "light": "Light", "medium": "Medium"}), several("txru", "Antenna ports switched on", [64, 32, 16], {64: "64", 48: "48", 32: "32", 16: "16", 8: "8"}),
        number("offset", "Power reduction", 0, 0, 12, "dB"), choice("category", "Base station power model", 1, {1: "Category 1", 2: "Category 2"}), whole("per_cell", "Users per cell", 5, 1, 20), whole("slots", "Slots", 600, 100, 100000), SEED], memory=2.0)
def energy(p, ctx):
    runs = [(64, 0.0)] + [(t, -p["offset"]) for t in sorted(p["txru"], reverse=True) if (t, p["offset"]) != (64, 0)]
    res = ctx.map(_nes, [(p, t, o) for t, o in runs], text="Simulating the network")
    base = res[0]
    name = lambda t, o: f"{t} ports" + (f", {o:g} dB" if o else "")                    # noqa: E731
    lab = [name(*r) for r in runs]
    sv = lambda r, s: 100 * (1 - r["power"][s] / base["power"][20])                    # noqa: E731
    st = {"active_dl": "Sending", "active_ul": "Receiving", "micro_sleep": "Micro sleep", "light_sleep": "Light sleep", "deep_sleep": "Deep sleep"}
    return dict(kpis=[("Resources used", f"{100 * base['ru']:.1f} %"), ("Best saving", f"{max(sv(r, s) for r in res for s in r['power']):.0f} %")],
                charts=[bars("Energy saved", "%", lab, [(f"Signals every {s} ms", [sv(r, s) for r in res]) for s in (20, 40, 80, 160)], note="Against 64 ports at full power with signals every 20 ms."),
                        bars("Time in each state", "%", lab, [(n, [100 * float(r["shares"].get(k, 0)) for r in res]) for k, n in st.items()]), bars("User throughput", "Mbit/s", lab, [("Mean", [r["upt"] for r in res])])],
                tables=[table("Results", ["", "Resources used", "Relative power", "Saved (%)", "User throughput (Mbit/s)", "Delay (ms)"], [[n, r["ru"], r["power"][20], sv(r, 20), r["upt"], r["lat"]] for n, r in zip(lab, res)])])


# --------------------------------------------------------------------------- #
SAT = {9: "600 km, S band, one frequency", 10: "600 km, S band, three frequencies", 14: "1200 km, S band, one frequency", 15: "1200 km, S band, three frequencies",
       6: "600 km, Ka band, one frequency", 7: "600 km, Ka band, three frequencies", 1: "Geostationary, Ka band, one frequency", 2: "Geostationary, Ka band, three frequencies"}


def _satellite(job):
    from propagon.system import satellite as S
    p, case = job
    sim = S.SatelliteSimulation(S.SatelliteConfig(case=case, resource_utilization=p["ru"] / 100, interference=p["interference"], n_slots=p["slots"]), seed=p["seed"])
    r = sim.run()
    m = sim.sinr_map(61, aspect=1.5)
    ref = [float(v) for v in S.reference_38821_sls(case, p["ru"])]
    s = r.summary()
    return dict(served=np.asarray(r.served_mbps), geo=np.asarray(r.geometry_sinr_db), s=s, ref=ref, map=(np.asarray(m["sinr_db"]), np.asarray(m["x_km"]), np.asarray(m["y_km"]), np.asarray(m["beam_km"])))


@study("system", "satellites", "Satellite network",
       "One satellite with 19 beams and 10 users per beam, slot by slot with the round trip of space, next to the results in TR 38.821.",
       [several("cases", "Cases", [9, 10], SAT), choice("ru", "Resources used", 20, {20: "20 %", 50: "50 %"}), choice("interference", "Interference", "load", {"load": "As loaded", "full": "Every beam always on"}), whole("slots", "Slots", 20000, 2000, 1000000), SEED], memory=1.0)
def satellites(p, ctx):
    res = ctx.map(_satellite, [(p, c) for c in p["cases"]], text="Simulating the beams")
    ch = [cdf("User throughput", "Mbit/s", [(SAT[c], r["served"]) for c, r in zip(p["cases"], res)]), cdf("SINR", "dB", [(SAT[c], r["geo"]) for c, r in zip(p["cases"], res)])]
    for c, r in zip(p["cases"], res):
        z, x, y, b = r["map"]
        b = b[(np.abs(b[:, 0]) <= np.abs(x).max()) & (np.abs(b[:, 1]) <= np.abs(y).max())]
        ch.append(heat(f"SINR on the ground: {SAT[c]}", "x (km)", "y (km)", z, x, y, "dB", [("Beam centres", b[:, 0], b[:, 1])]))
    q = lambda r: [float(np.percentile(r["served"], v)) for v in (5, 50, 95)]           # noqa: E731
    return dict(charts=ch, tables=[table("Throughput against TR 38.821 (Mbit/s)", ["Case", "5 %", "3GPP 5 %", "Median", "3GPP median", "95 %", "3GPP 95 %"], [[SAT[c], *(v for pair in zip(q(r), r["ref"]) for v in pair)] for c, r in zip(p["cases"], res)])])


# --------------------------------------------------------------------------- #
def _drones(job):
    from propagon.system import sensing as S
    p, idx = job
    sim = S.SensingSimulation(dataclasses.replace(S.BASELINE_1, power_dbm=p["power"], trp_selection=p["trps"]), seed=p["seed"])
    return [sim.run_drop(k, keep=(k == 0)) for k in idx]


@study("system", "drones", "Drone detection",
       "Base stations as radars: finding small drones over a city from the echoes of the 5G signal (TR 38.765: 21 cells at 4 GHz, 100 MHz).",
       [choice("power", "Transmit power", 52.0, {52.0: "52 dBm", 37.0: "37 dBm"}), choice("trps", "Receivers per drone", "single", {"single": "One", "multiple": "Nine", "all": "All 21"}), whole("drops", "Drone drops", 8, 1, 10000), SEED], memory=1.5)
def drones(p, ctx):
    from propagon.system import sensing as S
    parts = [list(range(p["drops"]))[i::min(p["drops"], 2 * ctx.cores)] for i in range(min(p["drops"], 2 * ctx.cores))]
    res = ctx.map(_drones, [(p, i) for i in parts], text="Processing echoes", weight=lambda j: len(j[1]))
    d = {k: r for i, rr in zip(parts, res) for k, r in zip(i, rr)}
    drops = [d[k] for k in sorted(d)]
    out = S.SensingResult(dataclasses.replace(S.BASELINE_1, power_dbm=p["power"], trp_selection=p["trps"]), drops, [])
    sim = S.SensingSimulation(dataclasses.replace(S.BASELINE_1, power_dbm=p["power"], trp_selection=p["trps"]), seed=p["seed"])
    a = drops[0]
    T = np.array([t.position for t in a.targets]).reshape(-1, 3)
    O = np.array([o.position for o in a.objects]).reshape(-1, 3)
    hit, seen = sorted({j for _, j in a.pairs}), {i for i, _ in a.pairs}
    miss, false = [j for j in range(len(T)) if j not in hit], [i for i in range(len(O)) if i not in seen]
    ox, oy = _outlines([sim.net.cell_polygon(c) for c in S.centre_cells(sim.net)])
    n_t, n_m = sum(x.n_targets for x in drops), sum(x.n_missed for x in drops)
    err = [("Horizontal position", out._cat("h_err")), ("Height", out._cat("v_err"))]
    return dict(kpis=[("Drones found", f"{n_t - n_m} of {n_t}"), ("False detections", sum(x.n_false for x in drops)), ("Median position error", f"{fmt(np.median(err[0][1])) if len(err[0][1]) else '–'} m")],
                charts=[lines("First drop, from above", "x (m)", "y (m)", [("Sectors", ox, oy, "frame"), ("Found", T[hit, 0], T[hit, 1], "dots"), ("Missed", T[miss, 0], T[miss, 1], "dots"), ("False", O[false, 0], O[false, 1], "dots")], equal=True),
                        cdf("Position error", "m", err), cdf("Velocity error", "m/s", [("Velocity", out._cat("vel_err"))])])


# --------------------------------------------------------------------------- #
IMT30 = {"InH-7GHz-64T": "Indoor hotspot, 7 GHz, 64 ports", "Rural-4GHz-128T": "Rural, 4 GHz, 128 ports", "DenseUrban-4GHz-128T": "Dense urban, 4 GHz, 128 ports", "DenseUrban-7GHz-128T": "Dense urban, 7 GHz, 128 ports"}


def _imt30(job):
    from propagon.system import imt2030 as I
    name, p = job
    r = I.evaluate_imt2030(name, drops=1, n_slots=p["slots"], warmup=max(5, p["slots"] // 3), ues_per_trxp=p["ues"], seed=p["seed"])
    return dict(avg=float(r.avg), p5=float(r.p5)), np.asarray(r.user_se), float(r.info["mean_layers"])


@study("system", "imt2030", "6G scorecard",
       "A 6G candidate against the IMT-2030 requirements in TR 38.914: spectral efficiency, peak rate and capacity.",
       [several("cases", "Cases", ["InH-7GHz-64T"], IMT30), choice("layers", "Peak layers", 12, [4, 8, 12, 16]), choice("qm", "Peak modulation", 10, {8: "256QAM", 10: "1024QAM", 12: "4096QAM"}), choice("bw", "Peak bandwidth", 100, {20: "20 MHz", 50: "50 MHz", 100: "100 MHz"}),
        whole("ues", "Users per station", 10, 2, 20), whole("slots", "Slots", 60, 20, 10000), SEED], memory=8.0)
def imt2030(p, ctx):
    from propagon.system import imt2030 as I
    if any("128T" in c for c in p["cases"]) and _memory() < 12:
        raise ValueError("the 128-port cases need about 8 GB for themselves. Choose the 64-port case on this computer")
    res = ctx.map(_imt30, [(c, p) for c in p["cases"]], text="Simulating the network")
    pk = {d: dict(I.peak_rate(p["layers"] if d == "DL" else min(p["layers"], 4), p["qm"], p["bw"] * 1e6, 30e3, d), label=f"{p['layers'] if d == 'DL' else min(p['layers'], 4)} layers, {2 ** p['qm']}QAM, {p['bw']:g} MHz") for d in ("DL", "UL")}
    rows = I.scorecard(se={c: r[0] for c, r in zip(p["cases"], res)}, peak=pk)
    judged = [r for r in rows if r["met"] is not None]
    return dict(kpis=[("Requirements met", f"{sum(bool(r['met']) for r in judged)} of {len(judged)}"), ("Peak downlink rate", f"{pk['DL']['rate_gbps']:.1f} Gbit/s")],
                charts=[cdf("User spectral efficiency", "bit/s/Hz", [(IMT30[c], r[1]) for c, r in zip(p["cases"], res)])],
                tables=[table("Scorecard", ["Measure", "Environment", "Required", "Propagon", "Met", "For"], [[r["kpi"], r["scenario"], r["requirement"], None if r["value"] is None else float(r["value"]), r["met"], r["case"]] for r in rows])])


def _memory():
    from .pool import memory_gb
    return memory_gb()


# --------------------------------------------------------------------------- #
def _calibrate(job):
    case, p, seed = job
    r = ps.calibrate_imt2020(case, drops=1, ues_per_trxp=p["ues"], seed=seed)
    return np.asarray(r.coupling_gain_db), np.asarray(r.geometry_db), {m: {k: np.asarray(r.reference(m)[k]) for k in ("mean", "min", "max")} for m in ("coupling_gain", "geometry")}


@study("system", "calibration", "3GPP calibration",
       "The simulator against the companies of 3GPP on the IMT-2020 evaluation cases (RP-180524): coupling gain and geometry.",
       [choice("case", "Case", "UMa-URLLC-A", {"InH-A-12": "Indoor hotspot, 4 GHz, 12 stations", "InH-A-36": "Indoor hotspot, 4 GHz, 36 stations", "DenseUrban-A": "Dense urban, 4 GHz", "Rural-A": "Rural, 700 MHz", "Rural-B": "Rural, 4 GHz", "Rural-C": "Rural, large cells", "UMa-mMTC-A": "Massive IoT, 500 m", "UMa-mMTC-B": "Massive IoT, 1732 m", "UMa-URLLC-A": "Low latency, 4 GHz", "UMa-URLLC-B": "Low latency, 700 MHz"}),
        whole("ues", "Users per station", 10, 1, 100), whole("drops", "User drops", 4, 1, 1000), SEED], memory=1.5)
def calibration(p, ctx):
    res = ctx.map(_calibrate, [(p["case"], p, p["seed"] + k) for k in range(p["drops"])], text="Dropping users")
    ch, kp, q = [], [], np.arange(101)
    for i, (m, t) in enumerate((("coupling_gain", "Coupling gain"), ("geometry", "Geometry"))):
        v, ref = np.concatenate([r[i] for r in res]), res[0][2][m]
        x = np.percentile(v, q)
        kp += [(f"{t}, median error", f"{x[50] - ref['mean'][50]:+.2f} dB")]
        ch.append(lines(t, "dB", "Share below (%)", [("Propagon", x, q), ("3GPP mean", ref["mean"], q, "dash"), ("Lowest company", ref["min"], q, "dash"), ("Highest company", ref["max"], q, "dash")]))
    return dict(kpis=kp, charts=ch)


# --------------------------------------------------------------------------- #
def _city(p, ctx):
    """Scene, sites (one entry per cell) and site positions of the ray-traced network."""
    from propagon.antenna import AntennaArray
    from propagon.coverage import Site
    if p["map"] == "mine":
        from propagon.config import _scene
        s = ctx.setup or {}
        if "scene" not in s or not s.get("transmitters"):
            raise ValueError("the Channel workspace has no map with transmitters")
        sc = _scene(s, ctx.base or ".")
        xy = [tuple(float(v) for v in t["position"]) for t in s["transmitters"]]
    else:
        n, pitch = 6, 80.0
        sc = pg.city_grid(n, n, seed=p["seed"])
        c = (np.arange(n - 1) - (n - 2) / 2) * pitch
        xy = [(c[1], c[1], 30.0), (c[-2], c[1], 30.0), ((c[1] + c[-2]) / 2, c[-2], 30.0)][:p["sites"]]
    ant, S = AntennaArray(2, 2, "X", "3gpp"), []
    for k, q in enumerate(xy):
        S += Site.tri_sector(tuple(map(float, q)), p["power"], ant, downtilt_deg=10, name=f"site{k + 1}")
    return sc, S, xy


@study("system", "city", "Ray-traced city network",
       "A network in a real or made-up city: every site traced to every user, the scheduler on the traced channels, and the statistical model on the same sites next to it.",
       [choice("map", "City", "grid", {"grid": "Street grid", "mine": "The map and transmitters of the Channel workspace"}), choice("sites", "Sites", 3, [1, 2, 3], when={"map": ["grid"]}), whole("users", "Users on the streets", 40, 3, 2000), number("fc", "Carrier frequency", 3.5, 0.5, 100, "GHz"),
        number("power", "Power per sector", 40, 0, 60, "dBm"), whole("depth", "Reflections", 2, 0, 5), choice("mode", "Power sharing", "equal", {"equal": "Equal", "fair": "Fair"}), whole("slots", "Slots", 200, 50, 20000), number("step", "Map step", 12, 2, 100, "m"), SEED], memory=3.0)
def city(p, ctx):
    from propagon.radiomap import MapSurface
    from propagon.system.batched import BatchedSimulation
    from propagon.system.rtnet import RTNetworkChannel, network_map, rt_link_budget, rt_users
    sc, S, xy = _city(p, ctx)
    net = ps.Network.from_sites(S, fc=p["fc"] * 1e9, bandwidth=20e6, scenario="UMi")
    pts = np.array([q[:2] for q in xy])
    lo, hi = pts.min(0) - 180, pts.max(0) + 180
    area = ((lo[0], hi[0]), (lo[1], hi[1]))
    ues = rt_users(sc, n=p["users"], area=area, seed=p["seed"] + 7, min_distance_to=[(*q, 0.0) for q in pts], min_distance=15)
    rt = pg.RayTracer(sc, max_depth=p["depth"], diffraction=True)
    ctx.progress(0.05, "Tracing rays to every user")
    lb = rt_link_budget(net, ues, tracer=rt, seed=p["seed"])
    ctx.progress(0.4, "Simulating the traced network")
    links = min(6, net.n_cells)
    r = BatchedSimulation([lb], channels=[RTNetworkChannel(lb, n_sites=min(3, len(xy)))], n_slots=p["slots"], power_control=p["mode"], sim_kw=dict(n_links=links)).run()
    ctx.progress(0.6, "Simulating the statistical model")
    r38 = ps.SystemSimulation(ps.link_budget(net, ues, seed=p["seed"]), n_slots=p["slots"], n_links=links, seed=p["seed"]).run()
    ctx.progress(0.75, "Tracing the map")
    if np.prod((hi - lo) / p["step"]) > 40000:
        raise ValueError("the map would have more than 40,000 points. Take a larger map step")
    xs, ys = (np.arange(a + p["step"] / 2, b, p["step"]) for a, b in area)
    X, Y = np.meshgrid(xs, ys)
    P = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 1.5)]
    nm = network_map(net, MapSurface(P, np.tile([0.0, 0.0, 1.0], (len(P), 1)), np.full(len(P), p["step"] ** 2), sc.inside(P) < 0, kind="grid", shape=X.shape, u=xs, v=ys), tracer=rt)
    a, b = r.results()[0].summary(), r38.summary()
    row = lambda n, s: [n, s["cell_throughput_mbps"], s["user_throughput_mbps"]["mean"], s["user_throughput_mbps"]["p5"], s["initial_bler"], s["mean_mcs"]]  # noqa: E731
    return dict(kpis=[("Cell throughput", f"{fmt(a['cell_throughput_mbps'])} Mbit/s"), ("Users in line of sight", f"{100 * float(lb.los[np.arange(len(ues)), lb.serving].mean()):.0f} %"), ("Cells", net.n_cells)],
                charts=[heat("SINR map", "x (m)", "y (m)", nm.grid(nm.sinr_db), xs, ys, "dB", [("Sites", pts[:, 0], pts[:, 1]), ("Users", ues.position[:, 0], ues.position[:, 1])]),
                        cdf("User throughput", "Mbit/s", [("Ray traced", r.delivered_bits[0] / (p["slots"] * r.slot_s) / 1e6), ("TR 38.901 urban micro", r38.throughput_bps() / 1e6)])],
                tables=[table("Results", ["Channel", "Cell (Mbit/s)", "User mean (Mbit/s)", "User 5 % (Mbit/s)", "First error rate", "Mean MCS"], [row("Ray traced", a), row("TR 38.901 urban micro", b)])])


# --------------------------------------------------------------------------- #
def _ppp(job):
    from propagon.system import stochastic as st
    T, lam, a, sh, n, lattice, seed = job
    return np.asarray(st.ppp_coverage_mc(np.array(T), lam, a, None, sh, n, lattice="hex" if lattice == "hex" else "ppp", seed=seed)) if lattice == "hex" else np.asarray(st.ppp_coverage_mc(np.array(T), lam, a, None, sh, n, seed=seed))


@study("system", "random", "Random networks",
       "Base stations at random places: the coverage of a Poisson network in closed form and by simulation, next to a regular grid.",
       [number("density", "Base stations per km²", 5, 0.1, 1000), number("alpha", "Path loss exponent", 4, 2.2, 6), number("shadow", "Shadowing", 0, 0, 12, "dB"), whole("drops", "Network drops", 20000, 1000, 10000000), SEED])
def random(p, ctx):
    from propagon.system import stochastic as st
    T = list(np.arange(-10.0, 21.0))
    parts = _split(p["drops"], max(1, p["drops"] // 2000))
    res = ctx.map(_ppp, [(T, p["density"], p["alpha"], p["shadow"], n, lat, p["seed"] + 2 * i + (lat == "hex")) for lat in ("ppp", "hex") for i, n in enumerate(parts)], text="Dropping networks")
    k = len(parts)
    mc, hx = np.average(res[:k], axis=0, weights=parts), np.average(res[k:], axis=0, weights=parts)
    cf = np.asarray(st.ppp_coverage(np.array(T), p["density"], p["alpha"], None, shadow_db=p["shadow"]))
    side = 1000 * math.sqrt(40 / p["density"])
    bs = st.ppp_points(p["density"], side, np.random.default_rng(p["seed"]))
    return dict(kpis=[("Largest difference from the closed form", f"{100 * np.nanmax(np.abs(cf - mc)):.2f} points"), ("Covered at 0 dB", f"{100 * mc[10]:.0f} % random, {100 * hx[10]:.0f} % grid")],
                charts=[lines("Coverage", "SIR threshold (dB)", "Share of users covered (%)", [("Random, simulated", T, 100 * mc, "dots"), ("Random, closed form", T, 100 * cf), ("Hexagonal grid", T, 100 * hx, "dash")]),
                        lines("One random network", "x (m)", "y (m)", [("Base stations", bs[:, 0], bs[:, 1], "dots")], equal=True)])


# --------------------------------------------------------------------------- #
@study("system", "planning", "Network planning",
       "Neighbour lists, physical cell identities and a frequency plan for an urban macro network, against one shared channel and the usual sector pattern.",
       [choice("rings", "Network", 1, {1: "21 cells", 2: "57 cells"}), number("isd", "Distance between sites", 500, 100, 5000, "m"), choice("channels", "Channels", 3, [2, 3, 4]), whole("per_cell", "Users per cell", 10, 4, 100), whole("steps", "Search steps", 20000, 500, 1000000), SEED])
def planning(p, ctx):
    from propagon.system import planning as pn
    net = ps.Network.hexagonal(isd=p["isd"], n_rings=p["rings"], sectors=3)
    lb = ps.link_budget(net, net.drop_ues(per_cell=p["per_cell"], seed=p["seed"]), seed=p["seed"])
    ctx.progress(0.2, "Planning identities")
    nb = pn.neighbour_relations(lb)
    pci = pn.plan_pci(nb, net.site_of_cell, [c.azimuth for c in net.cells], seed=p["seed"])
    ctx.progress(0.4, "Planning frequencies")
    fp = pn.plan_frequencies(lb, p["channels"], anneal_steps=p["steps"], seed=p["seed"])
    sec = np.array([k % p["channels"] for k in range(net.n_cells)])
    cases = {"One shared channel": lb, "This plan": dataclasses.replace(lb, network=fp.network), "Sector pattern": dataclasses.replace(lb, network=pn._with_channels(net, sec, 20e6))}
    s = {k: np.asarray(v.sinr_db()) for k, v in cases.items()}
    xy = np.array([c.position[:2] + p["isd"] * 0.12 * np.array([math.cos(math.radians(c.azimuth)), math.sin(math.radians(c.azimuth))]) for c in net.cells])
    conf = lambda c: sum(int(v) for v in c.values()) if isinstance(c, dict) else c      # noqa: E731
    return dict(kpis=[("Identity conflicts", f"{conf(pci.conflicts)} planned, {conf(pci.random_conflicts)} at random")],
                charts=[cdf("SINR", "dB", list(s.items())), lines("Channel of each sector", "x (m)", "y (m)", [(f"Channel {k + 1}", xy[fp.channel == k, 0], xy[fp.channel == k, 1], "dots") for k in range(p["channels"])], equal=True)],
                tables=[table("SINR (dB)", ["", "5 %", "Median"], [[k, np.percentile(v, 5), np.median(v)] for k, v in s.items()]),
                        table("Cells", ["Cell", "x (m)", "y (m)", "Direction (°)", "Channel", "Identity"], [[i, round(float(c.position[0])), round(float(c.position[1])), round(float(c.azimuth)), int(fp.channel[i]) + 1, int(pci.pci[i])] for i, c in enumerate(net.cells)])],
                notes=["Each channel has the full bandwidth here: a plan with more channels needs more spectrum."])


# --------------------------------------------------------------------------- #
def _aggregate(job):
    from propagon.system import carriers as C
    p, kind, seed = job
    if p["mode"] == "ca":
        net = ps.Network.hexagonal(isd=200, n_rings=1, sectors=3, h_bs=10, scenario="UMi", fc=3.5e9, bandwidth=20e6, power_dbm=44)
        cars = [dict(fc=3.5e9), dict(fc=2.1e9)]
        ues = net.drop_ues(per_cell=p["per_cell"], seed=seed)
        r = C.carrier_aggregation(net, ues, cars[:1] if kind == "One carrier" else cars, ca_share=p["share"] / 100, joint=kind != "Two carriers, separate schedulers", n_slots=p["slots"], seed=seed)
        return np.asarray(r.throughput_bps) / 1e6
    mac = ps.Network.hexagonal(isd=500, n_rings=1, sectors=3, fc=2.1e9, scenario="UMa")
    sc = mac.add_small_cells(per_cell=2, fc=3.5e9, power_dbm=30, seed=seed)
    dc = C.dual_connectivity(mac, ps.Network([c for c in sc.cells if c.layer == "micro"], mac.area, mac.wrap, mac.ue_rule), mac.drop_ues(per_cell=p["per_cell"], seed=seed + 1), n_slots=p["slots"], seed=seed)
    return [np.asarray(v) / 1e6 for v in (dc.mcg, dc.best_layer, dc.dc)]


@study("system", "carriers", "Several carriers",
       "Carrier aggregation of 3.5 and 2.1 GHz, or dual connectivity of macro and small cells, against one connection.",
       [choice("mode", "Method", "ca", {"ca": "Carrier aggregation", "dc": "Dual connectivity"}), number("share", "Users that can aggregate", 100, 0, 100, "%", when={"mode": ["ca"]}), whole("per_cell", "Users per cell", 5, 1, 40), whole("slots", "Slots", 100, 20, 100000), whole("drops", "User drops", 2, 1, 1000), SEED], memory=1.0)
def carriers(p, ctx):
    kinds = ["One carrier", "Two carriers, joint scheduler", "Two carriers, separate schedulers"] if p["mode"] == "ca" else [None]
    res = ctx.map(_aggregate, [(p, k, p["seed"] + 10 * d) for k in kinds for d in range(p["drops"])], text="Simulating the network")
    if p["mode"] == "ca":
        v = {k: np.concatenate(res[i * p["drops"]:(i + 1) * p["drops"]]) for i, k in enumerate(kinds)}
    else:
        v = {k: np.concatenate([r[i] for r in res]) for i, k in enumerate(("Macro only", "Better of the two", "Both together"))}
    n = list(v)
    return dict(kpis=[("Gain of the median user", f"{np.median(v[n[1 if p['mode'] == 'ca' else 2]]) / max(np.median(v[n[0]]), 1e-9):.2f} times")], charts=[cdf("User throughput", "Mbit/s", list(v.items()))],
                tables=[table("User throughput (Mbit/s)", ["", "Mean", "5 %", "Median"], [[k, x.mean(), np.percentile(x, 5), np.median(x)] for k, x in v.items()])])


# --------------------------------------------------------------------------- #
def _side(job):
    from propagon.system import sidelink as sl
    p, scheme, seed = job
    r = sl.simulate_sidelink(sl.SidelinkConfig(scheme=scheme, active_share=p["active"] / 100, period_ms=p["period"], pdb_ms=p["period"]), duration_s=p["duration"], warmup_s=1.0, seed=seed)
    return np.asarray(r.edges), np.nan_to_num(np.asarray(r.prr)) * r.n, np.asarray(r.n)


@study("system", "sidelink", "Vehicle to vehicle",
       "Cars on a motorway that broadcast without a base station (NR sidelink mode 2, TR 37.885): packets received against distance.",
       [number("active", "Cars that transmit", 50, 1, 100, "%"), choice("period", "Time between packets", 50, {20: "20 ms", 50: "50 ms", 100: "100 ms"}), number("duration", "Duration", 3, 1.5, 600, "s"), whole("drops", "Traffic drops", 4, 1, 1000), SEED], memory=1.0)
def sidelink(p, ctx):
    names = {"sensing": "Listening before choosing", "random": "Random choice"}
    res = ctx.map(_side, [(p, s, p["seed"] + d) for s in names for d in range(p["drops"])], text="Sending packets")
    ser, kp = [], []
    for i, n in enumerate(names.values()):
        part = res[i * p["drops"]:(i + 1) * p["drops"]]
        x = part[0][0][:-1] + np.diff(part[0][0]) / 2
        y = np.sum([r[1] for r in part], 0) / np.maximum(np.sum([r[2] for r in part], 0), 1)
        ser.append((n, x, 100 * y))
        kp.append((f"{n}: received at 300 m", f"{100 * float(np.interp(300, x, y)):.1f} %"))
    return dict(kpis=kp, charts=[lines("Packets received", "Distance (m)", "%", ser)])


# --------------------------------------------------------------------------- #
def _edge(job):
    from propagon.system import mec
    p, kind = job
    net = ps.Network.hexagonal(isd=200, n_rings=1, sectors=3, h_bs=10, scenario="UMi", fc=3.5e9, bandwidth=100e6, power_dbm=44)
    lb = ps.link_budget(net, net.drop_ues(per_cell=p["per_cell"], seed=p["seed"]), seed=p["seed"])
    tk = mec.Tasks(rate_hz=p["rate"], bits=1e3 * p["kbits"], f_server_hz=1e9 * p["server"], backhaul_ms=p["backhaul"])
    r = mec.simulate_offloading(lb, tk, mec.plan_offloading(lb, tk).offload if kind == "plan" else kind, duration_s=p["duration"], seed=p["seed"] + 1)
    return np.asarray(r.latency_s) * 1e3, float(r.summary()["edge_share"])


@study("system", "edge", "Edge computing",
       "Tasks computed on the phone or on a server at the base station: the delay of each choice and of the best plan (21 urban micro cells, 100 MHz).",
       [number("rate", "Tasks per second and user", 2, 0.1, 100), number("kbits", "Task size", 200, 1, 10000, "kbit"), number("server", "Server speed", 20, 1, 1000, "GHz"), number("backhaul", "Backhaul delay", 2, 0, 200, "ms"), whole("per_cell", "Users per cell", 5, 1, 60), number("duration", "Duration", 20, 5, 3600, "s"), SEED])
def edge(p, ctx):
    names = {"local": "On the phone", "edge": "All on the server", "plan": "Best plan"}
    res = dict(zip(names.values(), ctx.map(_edge, [(p, k) for k in names], text="Computing tasks")))
    fin = {k: v[0][np.isfinite(v[0])] for k, v in res.items()}
    return dict(charts=[cdf("Task delay", "ms", list(fin.items()))], tables=[table("Task delay (ms)", ["", "Mean", "Median", "95 %", "On the server (%)"], [[k, v.mean(), np.median(v), np.percentile(v, 95), 100 * res[k][1]] for k, v in fin.items()])])


# --------------------------------------------------------------------------- #
@study("system", "beamai", "AI beam prediction",
       "A small network trained here that finds the best of 32 beams from a few measured ones (TR 38.843), against choosing the best measured beam.",
       [choice("set_b", "Beams measured", 8, [4, 8]), whole("train", "Training users", 1500, 500, 200000), whole("epochs", "Training rounds", 30, 5, 500), SEED], memory=1.0)
def beamai(p, ctx):
    from propagon.system import ai_ran as A
    ctx.progress(0.1, "Making channels and training")
    r, model = A.bm_case1(n_train=p["train"], n_test=max(200, p["train"] // 4), set_b=p["set_b"], hidden=(128, 128), epochs=p["epochs"], seed=p["seed"], chunk=min(p["train"], 2000))
    rows = A.compare_38843(r)
    hist = model.history
    names = {"top1": "Best beam found (%)", "top2/1": "Best beam among the first two (%)", "rsrp_diff_db": "Mean power lost (dB)"}
    return dict(kpis=[("Fewer beam measurements", f"{100 * r.rs_overhead_reduction:.0f} %")], charts=[lines("Training", "Round", "Best beam found (%)", [("New users", np.arange(1, len(hist) + 1), [h["val_top1"] for h in hist])])],
                tables=[table("AI against measuring", ["Measure", "AI", "Best measured beam"], [[names.get(k, k), float(v), float(r.nonai[k]) if k in r.nonai else np.nan] for k, v in r.ai.items()]),
                        table("Against the companies in TR 38.843", ["Measure", "Propagon", "Lowest", "Median", "Highest", "Inside"], [[q["kpi"], q["value"], q["min"], q["median"], q["max"], bool(q["within"])] for q in rows])])
