"""How far apart can base stations be?"""
from __future__ import annotations

import math

import numpy as np

from .band import reached
from .core import Setting, SettingError, crossing, fmt, lines, study, table
from .estimate import mean
from .radio import BAND, BAND_ASSUMPTIONS, BAND_LIMITS, CHANNEL, PLACE, PLACES, SLOTS, channel, channel_text, hexagons, rates


def per_cell(p, d):
    """Active users in a cell when the sites are ``d`` metres apart: a site covers a hexagon with three cells."""
    return max(1, round(p["active_users_per_km2"] * math.sqrt(3) / 2 * (d / 1000) ** 2 / 3))


def one(job):
    p, d, direction, seed = job
    return rates(hexagons(p, p["place"], d, channel(p)), p, direction, per_cell(p, d), p["slots"], seed)


@study("spacing", "How far apart can base stations be?",
       "Simulates the same network with its sites closer together and further apart, and finds where too few users get the rate you need.",
       [PLACE, CHANNEL, Setting("spacings_m", [250.0, 500.0, 750.0, 1000.0, 1500.0], "Distances between neighbouring sites to try, rising", "m", 50, 10000),
        Setting("active_users_per_km2", 20.0, "Users that send or receive at the same moment, in one square kilometre", lo=0.01, hi=2000),
        Setting("target_down_mbps", 10.0, "Rate a user needs in the downlink", "Mbit/s", 0.01, 10000),
        Setting("target_up_mbps", 1.0, "Rate a user needs in the uplink", "Mbit/s", 0.01, 10000),
        Setting("target_share", 90.0, "Share of the users that should get both rates", "%", 1, 100), SLOTS, *BAND[1:]],
       quick=dict(slots=60, spacings_m=[300.0, 600.0, 1200.0]), repeats=8, memory=1.5, minutes=5)
def spacing(p, ctx):
    channel(p)
    ds = p["spacings_m"]
    if sorted(set(ds)) != ds or len(ds) < 2:
        raise SettingError("spacings_m must have at least two distances, from the smallest up")
    if per_cell(p, ds[-1]) > 100:
        raise SettingError(f"at {ds[-1]:g} m a cell would have {per_cell(p, ds[-1])} active users at once. Take fewer users or a shorter distance")
    res = iter(ctx.map(one, [(p, d, w, s) for d in ds for w in ("DL", "UL") for s in ctx.seeds], text="Simulating the network",
                       weight=lambda j: 3 + per_cell(p, j[1])))
    share, down, up, d5, u5 = [], [], [], [], []
    for _ in ds:
        a, b = ([next(res) for _ in ctx.seeds] for _ in range(2))
        share.append([reached(x, y, p) for x, y in zip(a, b)])
        down.append(mean([100 * np.mean(x["rate"] >= p["target_down_mbps"]) for x in a]).within(0, 100))
        up.append(mean([100 * np.mean(x["rate"] >= p["target_up_mbps"]) for x in b]).within(0, 100))
        d5.append(mean([np.percentile(x["rate"], 5) for x in a]).within(0))
        u5.append(mean([np.percentile(x["rate"], 5) for x in b]).within(0))
    both = [mean(s).within(0, 100) for s in share]
    x = crossing(ds, [v.value for v in both], p["target_share"])
    need = f"{fmt(p['target_share'])} % of the users get {fmt(p['target_down_mbps'])} Mbit/s down and {fmt(p['target_up_mbps'])} Mbit/s up"
    at = 0 if x == -math.inf else min(len(ds) - 1, int(np.searchsorted(ds, x)))
    weak = "uplink" if up[at].value < down[at].value else "downlink"
    round10 = lambda v: fmt(10 * math.floor(v / 10))
    if x == -math.inf:
        text = (f"Closer than {fmt(ds[0])} m, the smallest distance you tried: there, {both[0].text('%')} of the users get both rates, and you asked "
                f"for {fmt(p['target_share'])} %. The {weak} is what is missing.")
    elif x == math.inf:
        text = f"At least {fmt(ds[-1])} m, the largest distance you tried: there, {both[-1].text('%')} of the users still get both rates."
    else:
        text = f"Up to about {round10(x)} m. At that distance {need}. The {weak} is what limits it."
        # the distance of every repeat on its own, for the uncertainty of the crossing
        each = [crossing(ds, [s[k] for s in share], p["target_share"]) for k in range(ctx.repeats)]
        if np.all(np.isfinite(each)):
            v = mean(each).within(ds[0], ds[-1])
            if v.known:
                text += f" Repeated with other users, the answer lies between {round10(v.low)} and {round10(v.high)} m."
    y = lambda v: [q.value for q in v]
    ser = lambda n, v: (n, ds, y(v), "line", [q.low for q in v], [q.high for q in v])
    sites = lambda d: 1 / (math.sqrt(3) / 2 * (d / 1000) ** 2)
    k = [("Largest distance", f"{round10(x)} m" if math.isfinite(x) else ("above " if x > 0 else "below ") + f"{fmt(ds[-1] if x > 0 else ds[0])} m")]
    if math.isfinite(x):
        k += [("Sites for 10 km²", f"{math.ceil(10 * sites(x))}"), ("What limits it", weak.capitalize())]
    return dict(answer=text, kpis=k,
                charts=[lines("Users who get the rates", "Distance between sites (m)", "Share of users (%)",
                              [ser("Both", both), ser("Downlink", down), ser("Uplink", up), ("Target", ds, [p["target_share"]] * len(ds), "dash")], ylim=[0, 100]),
                        lines("Rate that 95 % of the users exceed", "Distance between sites (m)", "Mbit/s", [ser("Downlink", d5), ser("Uplink", u5)])],
                tables=[table("Every distance", ["Distance (m)", "Sites per km²", "Active users per cell", "Both rates (% of users)", "Enough down (%)", "Enough up (%)"],
                              [[d, sites(d), per_cell(p, d), a, b, c] for d, a, b, c in zip(ds, both, down, up)])],
                assumptions=[f"The network covers {PLACES[p['place']]['name']}, in a regular pattern of hexagons with three sectors per site.",
                             "The number of users per square kilometre stays the same, so a larger cell shares its capacity among more of them.",
                             "The tilt of the antennas follows the distance between the sites.", channel_text(p), *BAND_ASSUMPTIONS],
                limits=list(BAND_LIMITS), data=dict(spacing_m=x, limited_by=weak, distances_m=ds, both=both, down=down, up=up))
