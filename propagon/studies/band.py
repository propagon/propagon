"""Which frequency band should I use?"""
from __future__ import annotations

import numpy as np

from .core import Rows, Setting, bars, fmt, listing, study, table
from .estimate import mean
from .radio import BAND, BAND_ASSUMPTIONS, BAND_LIMITS, BANDS, CHANNEL, PLACE, PLACES, SLOTS, channel, channel_text, hexagons, rates


def one(job):
    p, b, direction, seed = job
    return rates(hexagons(b, p["place"], p["spacing_m"], channel(p)), b, direction, p["active_users"], p["slots"], seed)


def reached(down, up, p, who=None):
    """Share of the users (%) with both rates, of one repeat."""
    ok = (down["rate"] >= p["target_down_mbps"]) & (up["rate"] >= p["target_up_mbps"])
    ok = ok if who is None else ok[down["indoor"] == who]
    return 100 * float(ok.mean()) if ok.size else np.nan


@study("band", "Which frequency band should I use?",
       "Simulates the same users on the same sites once per band, down and up, and counts who gets the rate you need.",
       [PLACE, CHANNEL, Setting("spacing_m", 500.0, "Distance between neighbouring sites", "m", 50, 10000),
        Setting("active_users", 5, "Users of a cell that send or receive at the same moment", lo=1, hi=60),
        Setting("target_down_mbps", 10.0, "Rate a user needs in the downlink", "Mbit/s", 0.01, 10000),
        Setting("target_up_mbps", 1.0, "Rate a user needs in the uplink", "Mbit/s", 0.01, 10000),
        Setting("target_share", 90.0, "Share of the users that should get both rates", "%", 1, 100), SLOTS],
       [Rows("bands", "The bands to compare. Add your own or take some out.", BAND, BANDS)],
       quick=dict(slots=60, active_users=3), memory=1.5, minutes=3)
def band(p, ctx):
    channel(p)
    jobs = [(p, b, d, s) for b in p["bands"] for d in ("DL", "UL") for s in ctx.seeds]
    res = iter(ctx.map(one, jobs, text="Simulating the network", weight=lambda j: 1 + j[1]["port_rows"] * j[1]["port_columns"] / 16))
    out = []
    for b in p["bands"]:
        down, up = ([next(res) for _ in ctx.seeds] for _ in range(2))
        pct = lambda runs, q: mean([np.percentile(r["rate"], q) for r in runs]).within(0)
        out.append(dict(name=b["name"], share=mean([reached(d, u, p) for d, u in zip(down, up)]).within(0, 100),
                        indoor=mean([reached(d, u, p, True) for d, u in zip(down, up)]).within(0, 100),
                        outdoor=mean([reached(d, u, p, False) for d, u in zip(down, up)]).within(0, 100),
                        down=pct(down, 50), up=pct(up, 50), down5=pct(down, 5), up5=pct(up, 5),
                        only_down=mean([100 * np.mean(d["rate"] >= p["target_down_mbps"]) for d in down]).within(0, 100),
                        only_up=mean([100 * np.mean(u["rate"] >= p["target_up_mbps"]) for u in up]).within(0, 100)))
    good = [o for o in out if o["share"].value >= p["target_share"]]
    best = max(good, key=lambda o: o["down"].value) if good else max(out, key=lambda o: o["share"].value)
    need = f"{fmt(p['target_down_mbps'])} Mbit/s down and {fmt(p['target_up_mbps'])} Mbit/s up"
    if good:
        text = (f"Use {best['name']}. {best['share'].text('%')} of the users get {need}, and half of them get more than "
                f"{fmt(best['down'].value)} Mbit/s down.")
        if best["share"].known and best["share"].low < p["target_share"]:
            text += f" That is a close call: the lower end of this range is below the {fmt(p['target_share'])} % you asked for."
        rest = [o["name"] for o in good if o is not best]
        if rest:
            text += f" {listing(rest)} also {'reaches' if len(rest) == 1 else 'reach'} your target, with lower rates."
    else:
        weak = "uplink" if best["only_up"].value < best["only_down"].value else "downlink"
        close = best["share"].known and best["share"].high >= p["target_share"]
        text = (("The answer is too close to call. " if close else f"No band reaches your target on sites {fmt(p['spacing_m'])} m apart. ") + f"{best['name']} comes closest: "
                f"{best['share'].text('%')} of the users get {need}, and you asked for {fmt(p['target_share'])} %. The {weak} is what is "
                "missing. " + ("More repeats narrow the range down." if close else "Move the sites closer together, or accept a lower rate."))
    names = [o["name"] for o in out]
    get = lambda k: [o[k] for o in out]
    charts = [bars("Users who get both rates", "Share of users (%)", names, [("Users", get("share"))], target=p["target_share"]),
              bars("Users who get both rates, indoors and outdoors", "Share of users (%)", names, [("Indoors", get("indoor")), ("Outdoors", get("outdoor"))]),
              bars("Downlink rate", "Mbit/s", names, [("Half of the users get more", get("down")), ("95 % of the users get more", get("down5"))]),
              bars("Uplink rate", "Mbit/s", names, [("Half of the users get more", get("up")), ("95 % of the users get more", get("up5"))])]
    rows = [[o["name"], o["share"], o["only_down"], o["only_up"], o["down"], o["down5"], o["up"], o["up5"]] for o in out]
    return dict(answer=text, kpis=[(o["name"], f"{fmt(o['share'].value)} % get both rates") for o in out], charts=charts,
                tables=[table("Every band", ["Band", "Both rates (% of users)", "Enough down (%)", "Enough up (%)", "Median down (Mbit/s)",
                                             "Down, 5 % (Mbit/s)", "Median up (Mbit/s)", "Up, 5 % (Mbit/s)"], rows)],
                assumptions=[f"The network covers {PLACES[p['place']]['name']}, {fmt(p['spacing_m'])} m apart, with three sectors each. "
                             f"{p['active_users']} users share a cell at the same moment.", channel_text(p), *BAND_ASSUMPTIONS,
                             "Power, bandwidth and antennas of the bands are typical values. The setup file has them, and your own equipment may differ."],
                limits=[*BAND_LIMITS, "Real networks use several bands together. A user then gets the best of them, and often the sum."],
                data=dict(best=best["name"], reached=bool(good), bands=out))
