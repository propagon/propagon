"""Is a network outside enough for the people inside?"""
from __future__ import annotations

import numpy as np

from .band import reached
from .core import Setting, bars, fmt, lines, study, table
from .estimate import mean
from .radio import BAND, CHANNEL, PLACE, PLACES, SHARE, SLOTS, channel, channel_text, equip, hexagons, phone, rates, subcarrier

WALLS = {"old": 0.0, "modern": 1.0}
TEXT = {"old": "older buildings (plain glass, concrete)", "modern": "modern buildings (coated glass, concrete)"}


def outside(job):
    p, wall, direction, seed = job
    return rates(hexagons(p, p["place"], p["spacing_m"], channel(p), indoor=1.0, in_car=0.0, high_loss=WALLS[wall]), p, direction, p["active_users"], p["slots"], seed)


def grid(k, length, width):
    """``k`` points spread evenly over the floor, in the rows and columns that suit its shape best."""
    pairs = [(a, k // a) for a in range(1, k + 1) if k % a == 0]
    a, b = min(pairs, key=lambda q: max(length / q[0], width / q[1]))
    return [((i + 0.5) / a * length - length / 2, (j + 0.5) / b * width - width / 2) for j in range(b) for i in range(a)]


def inside(job):
    from ..system import Cell, DropRule, Network, SystemSimulation, link_budget
    from ..system.imt2020 import bs_array_imt2020
    p, k, direction, seed = job
    fc = p["frequency_ghz"] * 1e9
    ant = bs_array_imt2020(dict(bs=(1, 2, 2), spacing=(0.5, 0.5), txru=(1, 2), fc=fc, element="ceiling", beams=None, tilt=90.0, name="ceiling"))[0]
    sc = {"open": "InH-Office-Open", "rooms": "InH-Office-Mixed"}[p["floor"]]
    cells = [Cell([x, y, 3.0], i, 0.0, 90.0, ant, p["indoor_power_dbm"], fc, p["bandwidth_mhz"] * 1e6, sc, "indoor", 5.0, f"indoor-{i + 1}")
             for i, (x, y) in enumerate(grid(k, p["length_m"], p["width_m"]))]
    net = Network(cells, ("rect", (-p["length_m"] / 2, p["length_m"] / 2), (-p["width_m"] / 2, p["width_m"] / 2)), None,
                  DropRule(indoor=0.0, min_distance=0.0, h_ut=1.0, floors=(1, 1)))
    equip(net, p)
    ues = net.drop_ues(n=p["active_on_floor"], seed=seed)
    # a floor holds few users: many short drops tell more than one long one
    lb = link_budget(net, ues, seed=seed)
    r = SystemSimulation(lb, direction=direction, n_slots=p["slots"], seed=seed, scs=subcarrier(p), samples_per_rbg=1,
                         ue_antenna=phone(p["phone_antennas"]), p_max_dbm=p["phone_power_dbm"]).run()
    return dict(rate=r.throughput_bps() / 1e6 * SHARE[p["duplex"], direction], indoor=np.ones(len(ues), bool))


@study("indoor", "Is a network outside enough for the people inside?",
       "Puts all users into buildings of two kinds and simulates the network outside, then one with small cells on the ceiling.",
       [PLACE, CHANNEL, Setting("spacing_m", 500.0, "Distance between neighbouring sites outside", "m", 50, 10000),
        Setting("active_users", 5, "Users of an outdoor cell that send or receive at the same moment", lo=1, hi=60),
        Setting("target_down_mbps", 10.0, "Rate a user needs in the downlink", "Mbit/s", 0.01, 10000),
        Setting("target_up_mbps", 1.0, "Rate a user needs in the uplink", "Mbit/s", 0.01, 10000),
        Setting("target_share", 90.0, "Share of the users that should get both rates", "%", 1, 100),
        Setting("floor", "rooms", "The floor for the small cells", options=("rooms", "open")),
        Setting("length_m", 120.0, "Length of the floor", "m", 10, 500), Setting("width_m", 50.0, "Width of the floor", "m", 5, 500),
        Setting("active_on_floor", 10, "Users on the floor that send or receive at the same moment", lo=1, hi=200),
        Setting("small_cells", [1, 2, 3, 4, 6], "Numbers of small cells on the floor to try, rising", lo=1, hi=60),
        Setting("indoor_power_dbm", 24.0, "Transmit power of a small cell", "dBm", 0, 40), SLOTS, *BAND[1:]],
       quick=dict(slots=60, active_users=3, small_cells=[1, 2, 4]), repeats=4, memory=1.5, minutes=2)
def indoor(p, ctx):
    channel(p)
    ks, drops = p["small_cells"], 4                      # floors per repeat
    jobs = [(p, w, d, s) for w in WALLS for d in ("DL", "UL") for s in ctx.seeds]
    out = iter(ctx.map(outside, jobs, 0, 0.6, "Simulating the network outside"))
    share, rows, by = {}, [], {}
    for w in WALLS:
        a, b = ([next(out) for _ in ctx.seeds] for _ in range(2))
        share[w] = mean([reached(x, y, p) for x, y in zip(a, b)]).within(0, 100)
        by[w] = (mean([100 * np.mean(x["rate"] >= p["target_down_mbps"]) for x in a]).within(0, 100),
                 mean([100 * np.mean(x["rate"] >= p["target_up_mbps"]) for x in b]).within(0, 100))
        rows.append([TEXT[w].capitalize(), share[w], *by[w], mean([np.median(x["rate"]) for x in a]).within(0), mean([np.median(x["rate"]) for x in b]).within(0)])
    jobs = [(p, k, d, s + 100 * j) for k in ks for d in ("DL", "UL") for s in ctx.seeds for j in range(drops)]
    res = iter(ctx.map(inside, jobs, 0.6, 1.0, "Simulating small cells inside", weight=lambda j: 1 + j[1]))
    small, rows2 = [], []
    for k in ks:
        a, b = ([[next(res) for _ in range(drops)] for _ in ctx.seeds] for _ in range(2))
        small.append(mean([np.mean([reached(x, y, p) for x, y in zip(q, r)]) for q, r in zip(a, b)]).within(0, 100))
        med = [mean([np.median(np.concatenate([x["rate"] for x in q])) for q in v]).within(0) for v in (a, b)]
        rows2.append([k, small[-1], *med])
    n = next((k for k, v in zip(ks, small) if v.value >= p["target_share"]), None)
    need = f"{fmt(p['target_down_mbps'])} Mbit/s down and {fmt(p['target_up_mbps'])} Mbit/s up"
    good = {w: share[w].value >= p["target_share"] for w in WALLS}
    s = {w: f"{share[w].text('%')} of the people in {TEXT[w]}" for w in WALLS}
    if all(good.values()):
        text = f"Yes. The network outside gives {s['old']} and {s['modern']} {need}. You need nothing inside."
    elif good["old"]:
        text = f"In older buildings yes, in modern ones no. The network outside gives {s['old']} {need}, but only {s['modern']}."
    else:
        text = f"No. The network outside gives {s['old']} and {s['modern']} {need}, and you asked for {fmt(p['target_share'])} %."
    size = f"{fmt(p['length_m'])} by {fmt(p['width_m'])} m"
    if not all(good.values()):
        text += (f" Inside, {n} small cell{'' if n == 1 else 's'} on a floor of {size} {'is' if n == 1 else 'are'} enough." if n else
                 f" Inside, even {ks[-1]} small cells on a floor of {size} do not reach the target.")
    return dict(answer=text, kpis=[("Older buildings, from outside", f"{fmt(share['old'].value)} % of the users"), ("Modern buildings, from outside", f"{fmt(share['modern'].value)} % of the users"),
                                   ("Small cells per floor", str(n) if n else f"more than {ks[-1]}")],
                charts=[bars("Served from outside", "Share of users (%)", ["Older buildings", "Modern buildings"],
                             [("Both rates", [share[w] for w in WALLS]), ("Downlink", [by[w][0] for w in WALLS]), ("Uplink", [by[w][1] for w in WALLS])], target=p["target_share"]),
                        lines("Served by small cells inside", "Small cells on the floor", "Share of users (%)",
                              [("Both rates", ks, [v.value for v in small], "line", [v.low for v in small], [v.high for v in small]),
                               ("Target", ks, [p["target_share"]] * len(ks), "dash")], ylim=[0, 100])],
                tables=[table("From outside", ["Buildings", "Both rates (% of users)", "Enough down (%)", "Enough up (%)", "Median down (Mbit/s)", "Median up (Mbit/s)"], rows),
                        table("Small cells inside", ["Small cells", "Both rates (% of users)", "Median down (Mbit/s)", "Median up (Mbit/s)"], rows2)],
                assumptions=[f"The network outside covers {PLACES[p['place']]['name']}, {fmt(p['spacing_m'])} m apart, with three sectors each. {p['active_users']} users share a cell at the same moment, all of them indoors, on all floors.",
                             "Outside: " + channel_text(p),
                             "Walls and windows are the two building types of 3GPP TR 38.901: low loss (plain glass) and high loss (glass with a metal coating).",
                             f"The floor inside is the office of TR 38.901 {'with open space' if p['floor'] == 'open' else 'with walls and rooms'}. {p['active_on_floor']} users share it at the same moment.",
                             "Small cells have four antennas, hang on the ceiling at 3 m and use the same band. The network outside does not disturb them.",
                             "One user at a time gets a piece of spectrum."],
                limits=["One building can be far from the average of its kind. Measure the loss of yours before you buy equipment.",
                        "Neighbouring floors with small cells of their own are not simulated.", "Repeaters and wireless networks of other kinds (Wi-Fi) are not compared."],
                data=dict(outside=share, small_cells=n, small=small, numbers=ks))
