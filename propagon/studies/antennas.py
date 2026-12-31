"""How many antennas does a base station need?"""
from __future__ import annotations

import numpy as np

from .core import Rows, Setting, bars, fmt, lines, study, table
from .estimate import difference, mean
from .radio import CHANNEL, PLACE, PLACES, SHARE, channel, channel_text, down_tilt, panel, phone, subcarrier


def one(job):
    from ..system import DropRule, MUMIMOSimulation, Network, link_budget
    p, a, seed = job
    q = PLACES[p["place"]]
    b = dict(a, frequency_ghz=p["frequency_ghz"], bandwidth_mhz=20.0)                  # 20 MHz are simulated, see the assumptions
    psd = 10 * np.log10(20.0 / p["bandwidth_mhz"])
    net = Network.hexagonal(isd=p["spacing_m"], n_rings=1, wrap_around=True, h_bs=q["h_bs"], scenario=channel(p), fc=p["frequency_ghz"] * 1e9,
                            bandwidth=20e6, power_dbm=p["power_dbm"] + psd, antenna=panel(b, down_tilt(q["h_bs"], p["spacing_m"])),
                            ue_rule=DropRule(**q["rule"]))
    net.ue_noise_figure_db = 7.0
    lb = link_budget(net, net.drop_ues(per_cell=p["active_users"], seed=seed), seed=seed)
    r = MUMIMOSimulation(lb, n_slots=p["slots"], seed=seed, scs=subcarrier(b), ue_antenna=phone(p["phone_antennas"]), samples_per_rbg=1).run()
    # the simulation has data in four of the five slots of DDDSU; in the special slot only 10 of 14 symbols are downlink
    rate = r.throughput_bps() / 1e6 * p["bandwidth_mhz"] / 20.0 * SHARE["tdd", "DL"] / 0.8
    h = np.asarray(r.mimo["users_hist"], float)
    return dict(cell=float(rate.sum() / net.n_cells), p5=float(np.percentile(rate, 5)), median=float(np.median(rate)),
                together=float(np.arange(h.size) @ h / max(h.sum(), 1)))


PANELS = (dict(name="4", rows=8, columns=2, port_rows=1, port_columns=2), dict(name="8", rows=8, columns=4, port_rows=1, port_columns=4),
          dict(name="16", rows=8, columns=8, port_rows=1, port_columns=8), dict(name="32", rows=8, columns=8, port_rows=2, port_columns=8),
          dict(name="64", rows=8, columns=8, port_rows=4, port_columns=8))


@study("antennas", "How many antennas does a base station need?",
       "Gives the same network larger and larger antenna panels, serves several users at once with them, and shows what each step brings.",
       [PLACE, CHANNEL, Setting("spacing_m", 500.0, "Distance between neighbouring sites", "m", 50, 10000),
        Setting("active_users", 8, "Users of a cell that receive at the same moment", lo=1, hi=60),
        Setting("frequency_ghz", 3.5, "Carrier frequency", "GHz", 0.5, 10), Setting("bandwidth_mhz", 100.0, "Bandwidth", "MHz", 20, 400),
        Setting("power_dbm", 53.0, "Transmit power of a sector, the same for every panel", "dBm", 0, 65),
        Setting("phone_antennas", 4, "Antennas of the phone", lo=1, hi=8),
        Setting("worth_percent", 15.0, "A larger panel is worth it when a cell carries at least this much more", "%", 0, 200),
        Setting("slots", 80, "Length of one simulation, in slots of 0.5 ms", lo=40, hi=20000)],
       [Rows("panels", "The panels to compare, from the smallest to the largest.",
             (Setting("name", "32", "Name in the report"), Setting("rows", 8, "Antenna rows", lo=1, hi=32), Setting("columns", 8, "Antenna columns", lo=1, hi=32),
              Setting("port_rows", 2, "Groups of rows with their own transceiver", lo=1, hi=32),
              Setting("port_columns", 8, "Groups of columns with their own transceiver. Transceivers: port_rows x port_columns x 2", lo=1, hi=32)), PANELS)],
       quick=dict(slots=40, active_users=5), memory=2.0, minutes=3)
def antennas(p, ctx):
    channel(p)
    a = p["panels"]
    trx = [2 * q["port_rows"] * q["port_columns"] for q in a]
    res = iter(ctx.map(one, [(p, q, s) for q in a for s in ctx.seeds], text="Simulating the network",
                       weight=lambda j: 1 + 2 * j[1]["port_rows"] * j[1]["port_columns"] / 16))
    runs = [[next(res) for _ in ctx.seeds] for _ in a]
    cell = [[r["cell"] for r in q] for q in runs]
    c = [mean(v).within(0) for v in cell]
    gain = [None] + [difference([100 * y / x for x, y in zip(cell[i - 1], cell[i])], [100.0] * ctx.repeats) for i in range(1, len(a))]
    i = 0
    for j in range(1, len(a)):                           # go on to a larger panel only if it carries enough more than the one chosen so far
        if c[j].value >= c[i].value * (1 + p["worth_percent"] / 100):
            i = j
    text = f"{trx[i]} transceivers. A cell then carries {c[i].text('Mbit/s')}"
    text += f", {fmt(c[i].value / c[0].value)} times as much as with {trx[0]}." if i else "."
    if i + 1 < len(a):
        j = max(range(i + 1, len(a)), key=lambda k: c[k].value)
        d = difference([100 * y / x for x, y in zip(cell[i], cell[j])], [100.0] * ctx.repeats)
        text += (f" The step to {trx[j]} would add {d.text('%')}, less than the {fmt(p['worth_percent'])} % you asked for." if d.value > 0 else
                 f" {trx[j]} would add nothing.")
    else:
        text += " That is the largest panel you tried, and every step up to it is worth it." if i else ""
    p5, med = ([mean([r[k] for r in q]).within(0) for q in runs] for k in ("p5", "median"))
    tog = [mean([r["together"] for r in q]).within(0) for q in runs]
    names = [str(t) for t in trx]
    return dict(answer=text, kpis=[("Transceivers", str(trx[i])), ("A cell carries", f"{fmt(c[i].value)} Mbit/s"), ("Users served at once", fmt(tog[i].value))],
                charts=[bars("What a cell carries", "Mbit/s", names, [("Cell", c)]),
                        bars("Rate of a user", "Mbit/s", names, [("Half of the users get more", med), ("95 % of the users get more", p5)]),
                        lines("Users served on the same spectrum", "Transceivers", "Users at once", [("Mean", trx, [t.value for t in tog])])],
                tables=[table("Every panel", ["Name", "Transceivers", "Antenna elements", "Cell (Mbit/s)", "More than the one before (%)", "Median user (Mbit/s)", "User, 5 % (Mbit/s)", "Users at once"],
                              [[q["name"], t, 2 * q["rows"] * q["columns"], x, g if g is not None else "", m, e, u] for q, t, x, g, m, e, u in zip(a, trx, c, gain, med, p5, tog)])],
                assumptions=[f"The network covers {PLACES[p['place']]['name']}, {fmt(p['spacing_m'])} m apart, with three sectors each. {p['active_users']} users per cell always have data waiting.",
                             "Every panel sends the same total power. The base station learns the channels from sounding signals of the phones, with their noise and delay (TDD, slots DDDSU).",
                             "20 MHz of the carrier are simulated with their share of the power, and the rates are scaled to the whole bandwidth.",
                             channel_text(p)],
                limits=["With few active users there is nobody to serve at the same time, and large panels gain less. Set active_users to what your busy hour has.",
                        "A larger panel costs more, weighs more and draws more power. The study does not count that.",
                        "Coverage at the edge gains too: compare the rates of the weakest 5 %."],
                data=dict(transceivers=trx[i], cell_mbps=c, gain_percent=gain[1:], panels=trx))
