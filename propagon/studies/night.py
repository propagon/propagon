"""How much energy can the network save when few people use it?"""
from __future__ import annotations

import numpy as np

from .core import Setting, SettingError, bars, fmt, lines, listing, study, table
from .estimate import mean

PERIODS = (20, 160)
LOADS = (0.0, 0.1, 0.35, 0.7, 1.0)                        # of the busiest hour


def one(job):
    from ..system import energy as E
    p, load, ports, rate, seed = job
    r = E.nes_run("zero" if load == 0 else "light", txru=ports, n_slots=p["slots"], seed=seed, per_cell=5, rate=rate * load * 2)
    m = E.PowerModel(category=int(p["power_model"][-1]))
    full = float(m.p_dl())
    return dict(power={s: float(E.energy(r["activity"], r["kinds"], m, E.CommonSignals(float(s))).mean_power.mean()) / full for s in PERIODS},
                used=100 * float(r["ru"]), rate=r.get("upt_p5", np.nan) / 1e6)


def busy_rate(used):
    """Files per second and user that keep ``used`` % of the resources busy in the reference network."""
    from ..system.energy import NES_LOADS, NES_RU
    k = list(NES_LOADS)
    x, y = [0.0] + [100 * NES_RU[q] for q in k], [0.0] + [NES_LOADS[q] for q in k]
    return float(np.interp(used, x, y))


@study("night", "How much energy can the network save when few people use it?",
       "Follows the load of a day and switches off antennas and rare signals in every hour as far as the users do not notice.",
       [Setting("load_percent", [25, 15, 10, 7, 6, 8, 15, 30, 45, 55, 60, 65, 70, 70, 70, 72, 78, 85, 92, 98, 100, 90, 65, 40],
                "Traffic of each hour from midnight, in % of the busiest hour. Put in the counters of your own network", lo=0, hi=100),
        Setting("busy_use_percent", 40.0, "Share of the resources in use in the busiest hour", "%", 1, 42),
        Setting("rate_mbps", 100.0, "95 % of the users must still download at least this fast", "Mbit/s", 0, 1000),
        Setting("ports", [64, 32, 16], "Transceivers that can stay on, all of them first", lo=8, hi=64),
        Setting("sparse_signals", True, "Let base stations without traffic send their synchronization signals every 160 ms instead of 20 ms"),
        Setting("power_model", "category 1", "Base station type of TR 38.864: 1 needs 50 ms to wake up from deep sleep, 2 needs 10 s", options=("category 1", "category 2")),
        Setting("cell_kw", 0.0, "Power that one cell draws when it sends at full load, for a result in kWh. 0: only percentages", "kW", 0, 50),
        Setting("slots", 600, "Length of one simulation, in slots of 0.5 ms", lo=200, hi=100000)],
       quick=dict(slots=300), repeats=4, memory=2.0, minutes=3)
def night(p, ctx):
    day, ports = p["load_percent"], p["ports"]
    if len(day) != 24:
        raise SettingError(f"load_percent needs 24 values, one per hour, not {len(day)}")
    if any(t not in (64, 48, 32, 16, 8) for t in ports) or ports[0] != 64 or len(set(ports)) < len(ports):
        raise SettingError("ports must start with 64, followed by any of 48, 32, 16 and 8")
    rate = busy_rate(p["busy_use_percent"])
    jobs = [(p, x, t, rate, s) for t in ports for x in LOADS for s in ctx.seeds]
    res = iter(ctx.map(one, jobs, text="Simulating the network", weight=lambda j: 0.2 + j[1]))
    runs = {(t, x): [next(res) for _ in ctx.seeds] for t in ports for x in LOADS}
    periods = PERIODS if p["sparse_signals"] else PERIODS[:1]
    x = np.array(day) / 100.0

    def at(t, k, f):
        """Value ``f`` of repeat ``k`` in every hour, between the simulated loads."""
        y = np.array([f(runs[t, q][k]) for q in LOADS])
        g = np.isfinite(y)
        return np.interp(x, np.array(LOADS)[g], y[g])
    speed = {t: np.mean([at(t, k, lambda r: r["rate"]) for k in range(ctx.repeats)], axis=0) for t in ports}
    power = {(t, s): np.array([at(t, k, lambda r, s=s: r["power"][s]) for k in range(ctx.repeats)]) for t in ports for s in periods}
    ways = list(power)
    pick = []
    for h in range(24):
        ok = [w for w in ways if speed[w[0]][h] >= p["rate_mbps"]] or [w for w in ways if w[0] == 64]
        pick.append(min(ok, key=lambda w: power[w][:, h].mean()))
    base = power[64, PERIODS[0]]                         # (repeats, 24)
    best = np.stack([power[w][:, h] for h, w in enumerate(pick)], 1)
    low = np.argsort(x, kind="stable")[:6]               # the six quietest hours
    save = mean(100 * (1 - best.sum(1) / base.sum(1))).within(hi=100)
    quiet = mean(100 * (1 - best[:, low].sum(1) / base[:, low].sum(1))).within(hi=100)
    only = {}
    for name, use in (("Fewer transceivers", [w for w in ways if w[1] == PERIODS[0]]), ("Rare signals", [w for w in ways if w[0] == 64])):
        c = np.stack([power[min([w for w in use if speed[w[0]][h] >= p["rate_mbps"]] or [(64, PERIODS[0])], key=lambda w: power[w][:, h].mean())][:, h] for h in range(24)], 1)
        only[name] = mean(100 * (1 - c.sum(1) / base.sum(1)))
    short = speed[64].min() < p["rate_mbps"]
    text = f"About {save.text('%')} over a day, and {quiet.text('%')} in the six quietest hours."
    few = [h for h in range(24) if pick[h][0] < 64]
    if few:
        text += f" {'In all hours' if len(few) == 24 else f'In {len(few)} of 24 hours'} fewer than 64 transceivers are enough for {fmt(p['rate_mbps'])} Mbit/s."
    if short:
        text += f" In the busiest hours, even all 64 transceivers give the weakest users less than {fmt(p['rate_mbps'])} Mbit/s, and all of them stay on."
    k = [("Saved over a day", f"{fmt(save.value)} %"), ("Saved in the six quietest hours", f"{fmt(quiet.value)} %")]
    if p["cell_kw"] > 0:
        kwh = p["cell_kw"] * float((base - best).sum(1).mean())
        k.append(("Saved per cell", f"{fmt(kwh)} kWh a day"))
        text += f" That is {fmt(kwh)} kWh per cell and day."
    hours = [f"{h}:00" for h in range(24)]
    now = np.array([speed[w[0]][h] for h, w in enumerate(pick)])
    name = lambda w: f"{w[0]} transceivers" + (", rare signals" if w[1] != PERIODS[0] else "")
    return dict(answer=text, kpis=k,
                charts=[lines("Power of a cell over the day", "Hour", "Share of the power at full load (%)",
                              [("Everything on", range(24), 100 * base.mean(0), "step"), ("With savings", range(24), 100 * best.mean(0), "step")]),
                        lines("Download speed that 95 % of the users exceed", "Hour", "Mbit/s", [("Everything on", range(24), speed[64], "step"), ("With savings", range(24), now, "step"),
                                                                                                ("Needed", range(24), [p["rate_mbps"]] * 24, "dash")]),
                        bars("What each measure saves over a day", "%", [*only, "Both"], [("Saved", [*only.values(), save])])],
                tables=[table("Every hour", ["Hour", "Traffic (% of the busiest hour)", "What stays on", "Saved (%)", "Speed, 5 % (Mbit/s)"],
                              [[hours[h], day[h], name(pick[h]), 100 * (1 - best[:, h].mean() / base[:, h].mean()), now[h]] for h in range(24)]),
                        table("The simulated loads", ["Transceivers", "Traffic (% of the busiest hour)", "Resources in use (%)", "Power (% of full load)", "Power with rare signals (%)", "Speed, 5 % (Mbit/s)"],
                              [[t, 100 * q, mean([r["used"] for r in runs[t, q]]).within(0, 100), *(100 * np.mean([r["power"][s] for r in runs[t, q]]) for s in PERIODS),
                                np.mean([r["rate"] for r in runs[t, q]])] for t in ports for q in LOADS])],
                assumptions=["The network is the urban macro reference of 3GPP TR 38.864: 21 cells 500 m apart, 4 GHz, 100 MHz, 64 transceivers, and downloads of 0.5 MB.",
                             f"Power follows the base station model of TR 38.864, {p['power_model']}, with its sleep states and wake-up times. It is relative to a cell that sends at full load.",
                             "The daily traffic is a made-up curve of a residential area with its peak in the evening, unless you put in your own.",
                             f"Every hour uses the cheapest of these: {listing([name(w) for w in ways])}."],
                limits=["Cooling, transmission lines to the site and other bands on the same site are not counted.",
                        "With rare signals, a phone needs longer to find the cell when it is switched on, and phones of today may expect a signal every 20 ms.",
                        "Coverage at the cell edge can shrink with fewer transceivers. The simulated users are on 500 m sites. Check larger cells with the study spacing."],
                data=dict(saved_percent=save, quiet_percent=quiet, hours=[name(w) for w in pick], power=best.mean(0), power_all_on=base.mean(0)))
