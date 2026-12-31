"""How many users can one cell serve?"""
from __future__ import annotations

import math

import numpy as np

from .core import Setting, SettingError, crossing, fmt, lines, study, table
from .estimate import mean
from .radio import BAND, CHANNEL, PLACE, PLACES, SHARE, channel, channel_text, equip, hexagons, phone, subcarrier


def one(job):
    """Users of one repeat at several loads. The users of a small load are among those of a large one."""
    from ..system import XRTraffic, kpis, run_loads
    p, loads, seed = job
    net = equip(hexagons(p, p["place"], p["spacing_m"], channel(p), speed_kmh=(3.0, 3.0, 30.0)), p)
    scs = subcarrier(p)
    share = SHARE[p["duplex"], "DL"]                     # the simulated slots are all downlink: the stream is scaled up instead
    res = run_loads(net, loads, n_drops=1, seed=seed, n_slots=int(p["seconds"] * scs / 15e3 * 1000), scs=scs, samples_per_rbg=1,
                    ue_antenna=phone(p["phone_antennas"]),
                    traffic=XRTraffic("CG", p["stream_mbps"] / share, fps=p["frames_per_second"], pdb_ms=p["delay_ms"]))
    out = {}
    for n, r in res.items():
        k = kpis(r)
        d = np.concatenate([(q.packets["done"] - q.packets["t"]) for q in r]) * 1e3
        out[n] = dict(ok=100 * k.satisfied_ues, used=100 * k.resource_utilization, delay=np.where(np.isfinite(d), d, np.inf))
    return out


@study("users", "How many users can one cell serve?",
       "Gives every user the same stream and adds users until too many of them get their data late.",
       [PLACE, CHANNEL, Setting("spacing_m", 500.0, "Distance between neighbouring sites", "m", 50, 10000),
        Setting("stream_mbps", 25.0, "Rate of the stream of one user", "Mbit/s", 0.05, 500),
        Setting("frames_per_second", 60.0, "Frames of the stream per second", lo=5, hi=240),
        Setting("delay_ms", 15.0, "A frame that needs longer than this is late", "ms", 3, 1000),
        Setting("users_per_cell", [2, 4, 6, 8, 12], "Users in a cell to try, rising", lo=1, hi=80),
        Setting("target_share", 90.0, "Share of the users that must be satisfied: 99 % of their frames arrive in time", "%", 1, 100),
        Setting("seconds", 0.25, "Length of one simulation", "s", 0.1, 60), *BAND[1:]],
       quick=dict(seconds=0.15, users_per_cell=[2, 6, 12]), memory=2.0, minutes=3)
def users(p, ctx):
    channel(p)
    loads = p["users_per_cell"]
    if sorted(set(loads)) != loads or len(loads) < 2:
        raise SettingError("users_per_cell must have at least two numbers, from the smallest up")
    res = ctx.map(one, [(p, loads, s) for s in ctx.seeds], text="Simulating the network")
    ok = [mean([r[n]["ok"] for r in res]).within(0, 100) for n in loads]
    used = [mean([r[n]["used"] for r in res]).within(0, 100) for n in loads]
    x = crossing(loads, [v.value for v in ok], p["target_share"])
    stream = f"a stream of {fmt(p['stream_mbps'])} Mbit/s with at most {fmt(p['delay_ms'])} ms of delay"
    if x == -math.inf:
        text = f"Fewer than {loads[0]}, the smallest number you tried: there, {ok[0].text('%')} of the users are satisfied with {stream}, and you asked for {fmt(p['target_share'])} %."
        cap = f"below {loads[0]}"
    elif x == math.inf:
        text = f"At least {loads[-1]}, the largest number you tried: {ok[-1].text('%')} of the users are still satisfied with {stream}. Try more users to find the limit."
        cap = f"at least {loads[-1]}"
    else:
        cap = str(math.floor(x + 1e-9))
        text = f"About {cap} users in a cell can have {stream}. With more, less than {fmt(p['target_share'])} % of them get their frames in time."
    at = 0 if x == -math.inf else len(loads) - 1 if x == math.inf else int(np.searchsorted(loads, x + 1e-9, "right")) - 1
    kpi = [("Users per cell", cap)]
    if x != -math.inf:
        n = loads[at] if x == math.inf else math.floor(x)
        kpi += [("Users per site", f"{'at least ' if x == math.inf else ''}{3 * n}"),
                ("Data of a full cell", f"{'at least ' if x == math.inf else ''}{fmt(n * p['stream_mbps'])} Mbit/s")]
    delays = []
    grid = np.linspace(0, 2 * p["delay_ms"], 61)
    for n in loads:
        d = np.concatenate([r[n]["delay"] for r in res])
        delays.append((f"{n} users", grid, [100 * np.mean(d <= g) for g in grid]))
    return dict(answer=text, kpis=kpi,
                charts=[lines("Satisfied users", "Users per cell", "Share of users (%)",
                              [("Satisfied", loads, [v.value for v in ok], "line", [v.low for v in ok], [v.high for v in ok]),
                               ("Target", loads, [p["target_share"]] * len(loads), "dash")], ylim=[0, 100]),
                        lines("How fast frames arrive", "Time after they were sent (ms)", "Share of frames (%)", delays[:8], ylim=[0, 100])],
                tables=[table("Every number of users", ["Users per cell", "Satisfied (%)", "Resources in use (%)", "Data of the cell (Mbit/s)"],
                              [[n, a, b, n * p["stream_mbps"]] for n, a, b in zip(loads, ok, used)])],
                assumptions=[f"The network covers {PLACES[p['place']]['name']}, {fmt(p['spacing_m'])} m apart, with three sectors each. Neighbouring cells carry the same load.",
                             channel_text(p),
                             "Every user gets the same downlink stream, with frames of varying size and arrival as 3GPP TR 38.838 describes for gaming and virtual reality.",
                             "A user is satisfied when 99 % of the frames arrive in time (TR 38.838).",
                             "In TDD, the downlink has 74 % of the time. The simulation gives it all the time and a stream that is larger by the same factor, so the "
                             "wait for a downlink slot, up to 1 ms, is left out.",
                             "One user at a time gets a piece of spectrum."],
                limits=["Users who browse or chat need far less than their peak rate, so a cell serves many more of them.",
                        "The uplink is not checked. For video calls or uploads look at the study spacing."],
                data=dict(users_per_cell=x, loads=loads, satisfied=ok, used=used))
