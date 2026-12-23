"""Studies of phones, apps and protocols, on ``propagon.stack`` and ``propagon.oran``."""
from __future__ import annotations

import base64
import math
import tempfile
from pathlib import Path

import numpy as np

from propagon import stack as st
from propagon.system import FTPModel3, Packets, PeriodicTraffic, XRTraffic

from . import bars, cdf, choice, fmt, lines, number, numbers, several, study, table, whole

SEED = whole("seed", "Random seed", 1)
PATTERNS = {"DDDSU": "TDD, mostly downlink (DDDSU)", "DSUUD": "TDD, more uplink (DSUUD)", "DUDU": "TDD, half and half (DUDU)", "FDD": "FDD"}
CONTROLS = {"cubic": "CUBIC (most servers)", "reno": "Reno (the classic)", "bbr": "BBR", "l4s": "L4S (low delay)"}
QUEUES = {"none": "No limit", "limit": "500 kB, then packets are dropped", "codel": "CoDel", "l4s": "L4S marks"}
PAGE = dict(main=30_000, objects=[20_000] * 20)    # bytes: 430 kB in 21 parts


def _capture(name, write, *args) -> dict:
    """A capture for Wireshark, as a file of the result."""
    with tempfile.TemporaryDirectory() as d:
        write(Path(d) / name, *args)
        return dict(name=name, data=base64.b64encode((Path(d) / name).read_bytes()).decode())


def _queue(kind):
    return {"none": None, "limit": st.QueueConfig(limit=500_000), "codel": st.QueueConfig(aqm="codel"), "l4s": st.QueueConfig(aqm="l4s")}[kind]


def _cell(apps, seconds, mbps, km=500.0, **kw):
    """One cell that carries ``mbps`` Mbit/s in the downlink and half of it in the uplink, where a tenth of the blocks has to be repeated."""
    bits = mbps * 1e6 * 0.5e-3 / 17 / (53 / 70) * 1.11      # 17 groups, 53 of 70 symbols, 1.11 transmissions
    return st.ProtocolBench(apps=apps, duration=seconds, dl_bits=bits, ul_bits=bits / 2, scheduler="qos", internet=st.Internet(km), **kw).run()


def _packets(times, n_bytes, name, direction, users=0):
    n = len(times)
    return Packets(np.broadcast_to(users, n).astype(int), np.asarray(times, float), np.full(n, 8.0 * n_bytes), np.full(n, np.inf), np.zeros(n, int), [name], direction)


def _drive(speed_kmh, seconds, isd, side=30.0):
    """Received power (dBm, every 10 ms) from two base stations beside a road, from 100 m after the first one."""
    x = 100 + speed_kmh / 3.6 * np.arange(round(100 * seconds)) / 100
    return x, np.stack([15 - 128.1 - 37.6 * np.log10(np.hypot(x - c, side) / 1000) for c in (0, isd)], 1)


# --------------------------------------------------------------------------- #
def _latency(job):
    pattern, way, grant, scs, bler, n, seed = job
    pk = Packets(np.zeros(n, int), np.sort(np.random.default_rng(seed).uniform(0, n / 100, n)), np.full(n, 800.0), np.full(n, np.inf), np.zeros(n, int), ["x"], way)
    r = st.ProtocolBench(pk, {"x": 85}, pattern=pattern, duration=n / 100 + 0.1, bler=bler, scs_khz=scs, seed=seed, stack=dict(grant=grant)).run().packets(way)
    return 1e3 * (r["done"] - r["t"])


@study("system", "latency", "Delay of the radio link",
       "How long one small packet takes between phone and base station through every protocol layer, next to the formula of the ITU evaluation (TR 37.910).",
       [several("patterns", "Slots", ["FDD", "DDDSU", "DUDU"], PATTERNS), choice("scs", "Subcarrier spacing", 30, {15: "15 kHz", 30: "30 kHz"}), number("bler", "Blocks that must be repeated", 0, 0, 50, "%"),
        whole("n", "Packets", 2000, 100, 100000), SEED])
def latency(p, ctx):
    ways = [("DL", "configured", "Downlink"), ("UL", "configured", "Uplink, resources reserved"), ("UL", "dynamic", "Uplink, asks first")]
    jobs = [(q, w, g, p["scs"], p["bler"] / 100, p["n"], p["seed"]) for q in p["patterns"] for w, g, _ in ways]
    res = ctx.map(_latency, jobs, text="Sending packets")
    mean = [float(np.nanmean(r)) for r in res]
    rows = [[q, name, m, 1e3 * st.user_plane_latency(w, q, p["scs"], grant=g, p=p["bler"] / 100), float(np.nanpercentile(r, 99))]
            for (q, w, g, name), m, r in zip([(q, *w) for q in p["patterns"] for w in ways], mean, res)]
    best = min(rows, key=lambda r: r[2])
    return dict(kpis=[("Shortest mean delay", f"{fmt(best[2])} ms"), ("With", f"{best[0]}, {best[1].lower()}")],
                charts=[bars("Mean delay", "ms", p["patterns"], [(w[2], mean[i::3]) for i, w in enumerate(ways)]),
                        cdf("Delay of a packet", "ms", [(f"{r[0]}, {r[1].lower()}", v) for r, v in zip(rows, res)][:8])],
                tables=[table("Delays", ["Slots", "Direction", "Simulated (ms)", "Formula (ms)", "99 % within (ms)"], rows)],
                notes=["A phone that asks first may do so every 10 slots here. The formula lets it ask at any time, which makes it shorter."])


# --------------------------------------------------------------------------- #
APPS = {"web": "Web page", "video": "Video", "call": "Phone call", "game": "Cloud game"}


def _quality(job):
    kind, mbps, km, rate, seconds, seed = job
    if kind == "web":
        a = _cell([st.WebPage(**PAGE)], 8.0, mbps, km, seed=seed).apps["web"]
        return a.mos, 1e3 * a.load_time
    if kind == "video":
        a = _cell([st.Video()], seconds, mbps, km, seed=seed).apps["video"]
        return a.average_rate / 1e6, sum(x for _, x in a.stalls)
    if kind == "call":
        q = _cell([st.Call(start=0.2, seed=seed)], seconds, mbps, km, seed=seed).apps["call"].quality("DL", 1.0)
        return q["mos"], 1e3 * q["delay"]
    q = _cell([st.Game(start=0.2, rate=rate * 1e6)], seconds, mbps, km, seed=seed).apps["game"].quality(1.0)
    return q["mos"], 1e3 * (q["up"] + q["down"])


@study("system", "apps", "Apps: web, video, calls and games",
       "What people would say about their apps when the cell gets slower or the server is further away: opinion scores from 1 (bad) to 5 (excellent) by the models of the ITU.",
       [several("apps", "Apps", list(APPS), APPS), choice("vary", "Compare", "speed", {"speed": "Speeds of the cell", "distance": "Distances to the server"}),
        numbers("speeds", "Speeds", "2, 5, 20, 50, 100", 0.5, 1000, "Mbit/s", when={"vary": ["speed"]}, most=12), number("km", "Distance to the server", 500, 0, 20000, "km", when={"vary": ["speed"]}),
        numbers("distances", "Distances", "0, 500, 2000, 5000, 10000", 0, 20000, "km", when={"vary": ["distance"]}, most=12), number("mbps", "Speed of the cell", 50, 0.5, 1000, "Mbit/s", when={"vary": ["distance"]}),
        number("rate", "Stream of the game", 10, 1, 100, "Mbit/s"), whole("seconds", "Simulated time", 5, 3, 600, "s"), SEED])
def apps(p, ctx):
    speed = p["vary"] == "speed"
    x = sorted(p["speeds"] if speed else p["distances"])
    jobs = [(a, v, p["km"], p["rate"], p["seconds"], p["seed"]) if speed else (a, p["mbps"], v, p["rate"], p["seconds"], p["seed"]) for a in p["apps"] for v in x]
    res = np.array(ctx.map(_quality, jobs, text="Running the apps", weight=lambda j: 1 + (min(j[1], 100) if j[0] == "video" else 5)), float).reshape(len(p["apps"]), len(x), 2)
    label = "Speed of the cell (Mbit/s)" if speed else "Distance to the server (km)"
    scored = [i for i, a in enumerate(p["apps"]) if a != "video"]
    charts = []
    if scored:
        charts += [lines("Opinion score", label, "Score, 1 to 5", [(APPS[p["apps"][i]], x, res[i, :, 0]) for i in scored], ylim=[1, 5]),
                   lines("Waiting time", label, "ms", [({"web": "Until the web page is complete", "call": "Mouth to ear", "game": "From the player's move to the picture"}[p["apps"][i]], x, res[i, :, 1]) for i in scored])]
    if "video" in p["apps"]:
        charts.append(lines("Video quality", label, "Mbit/s", [("Mean rate of the video", x, res[p["apps"].index("video"), :, 0])]))
    unit = "Mbit/s" if speed else "km"
    head = {"web": ["Web score", "Page complete (ms)"], "video": ["Video (Mbit/s)", "Video stops (s)"], "call": ["Call score", "Call delay (ms)"], "game": ["Game score", "Game delay (ms)"]}
    kpis = []
    for i in scored:
        good = [v for v, s in zip(x, res[i, :, 0]) if s >= 3.6]
        name = APPS[p["apps"][i]]
        kpis.append((f"{name} is good", ("from " if speed else "up to ") + f"{fmt(min(good) if speed else max(good))} {unit}" if good else "never here"))
    if not kpis:
        kpis = [("Best video", f"{fmt(np.nanmax(res[0, :, 0]))} Mbit/s")]
    return dict(kpis=kpis, charts=charts, tables=[table("Results", [f"{'Speed' if speed else 'Distance'} ({unit})", *(h for a in p["apps"] for h in head[a])], [[v, *res[:, k].ravel()] for k, v in enumerate(x)])],
                notes=["Good: a score of 3.6 or more. Each app has the cell to itself." if scored else "The video has the cell to itself."])


# --------------------------------------------------------------------------- #
@study("system", "webpage", "A web page, step by step",
       "What happens between the click and the complete page: looking up the name, connecting, the keys, and every part of the page. The IP packets can be opened in Wireshark.",
       [number("mbps", "Speed of the cell", 50, 0.5, 1000, "Mbit/s"), number("km", "Distance to the server", 500, 0, 20000, "km"), choice("http", "HTTP", 2, {2: "HTTP/2, one connection", 1: "HTTP/1.1, up to six connections"}),
        whole("main", "Size of the page itself", 30, 1, 5000, "kB"), whole("parts", "Parts embedded in it", 20, 1, 200), whole("size", "Size of a part", 20, 1, 5000, "kB"), choice("idle", "The phone", "on", {"on": "Is connected already", "idle": "Has to connect first"}), SEED])
def webpage(p, ctx):
    page = st.WebPage(start=1.0 if p["idle"] == "idle" else 0.0, http=p["http"], main=1000 * p["main"], objects=[1000 * p["size"]] * p["parts"])
    seconds = page.start + min(60.0, 3.0 + 1.5 * 8e-3 * (p["main"] + p["parts"] * p["size"]) / p["mbps"] + 10 * p["km"] / 1e5)
    r = _cell([page], seconds, p["mbps"], p["km"], stack=dict(capture=True), control=st.ControlConfig() if p["idle"] == "idle" else None, seed=p["seed"])
    a, rows = r.apps["web"], r.apps["web"].rows
    ms = [{k: 1e3 * v if isinstance(v, float) else v for k, v in x.items()} for x in rows]
    first = ms[0]
    done = np.sort([x["done"] for x in ms if x["done"] is not None])
    if not len(done):
        raise ValueError(f"The page did not arrive within {seconds - page.start:.0f} s. Take a faster cell or a smaller page")
    steps = [("Name found", first["found"]), ("Connected", first["open"]), ("Keys agreed", first["secure"]), ("First byte", first["first"]), ("Page itself", first["done"]), ("Everything", done[-1])]
    return dict(kpis=[("Page complete", f"{fmt(1e3 * a.load_time)} ms" if math.isfinite(a.load_time) else "not in time"), ("Opinion score", f"{a.mos:.1f} of 5"), ("Parts", len(ms))],
                charts=[bars("Time after the click", "ms", [s[0] for s in steps], [("Time after the click", [s[1] for s in steps])]),
                        lines("Parts that have arrived", "Time after the click (ms)", "Parts", [("Complete", np.r_[0, done], np.arange(len(done) + 1), "step")])],
                tables=[table("Every part", ["Part", "Asked for (ms)", "First byte (ms)", "Complete (ms)"], [[i + 1, x["request"], x["first"], x["done"]] for i, x in enumerate(ms)])],
                files=[_capture("web_page.pcap", st.write_ip_pcap, r.driver)])


# --------------------------------------------------------------------------- #
def _neighbour(job):
    control, queue, shared, mbps, km, rate, seconds, seed = job
    q = st.bearer_for(9, queue=_queue(queue))
    a = [st.Call(qos=q if shared else 1, start=0.5, seed=seed), st.Game(qos=q if shared else 7, start=0.5, rate=rate * 1e6), st.Ping(qos=q, interval=0.05, start=0.5)]
    if control:
        a.append(st.Download(qos=q, tcp=st.TcpConfig(control), start=1.0))
    r = _cell(a, seconds, mbps, km, seed=seed).apps
    call, game = r["call"].quality("DL", 2.0), r["game"].quality(2.0)
    ping = 1e3 * np.asarray(r["ping"].rtt, float)
    return dict(call=call["mos"], game=game["mos"], call_ms=1e3 * call["delay"], game_ms=1e3 * (game["up"] + game["down"]), ping=ping, t=0.5 + 0.05 * np.arange(len(ping)),
                mbps=r["download"].goodput(2.0, seconds) / 1e6 if control else 0.0)


@study("system", "queues", "A download next to a call and a game",
       "A large download fills the queue in front of the radio, and calls and games have to wait in it. Compare the ways to send and to manage the queue.",
       [several("controls", "The download uses", ["cubic", "bbr"], CONTROLS), several("queues", "Queue in the base station", ["none", "codel"], QUEUES), choice("shared", "Call and game", "shared", {"shared": "Share the queue of the download", "own": "Have their own priority"}),
        number("mbps", "Speed of the cell", 30, 2, 1000, "Mbit/s"), number("rate", "Stream of the game", 10, 1, 100, "Mbit/s"), number("km", "Distance to the server", 500, 0, 20000, "km"), whole("seconds", "Simulated time", 8, 4, 600, "s"), SEED])
def queues(p, ctx):
    cases = [(None, "none", "No download")] + [(c, q, f"{CONTROLS[c].split(' (')[0]}, {QUEUES[q].split(',')[0][0].lower() + QUEUES[q].split(',')[0][1:] if q == 'none' else QUEUES[q].split(',')[0]}") for c in p["controls"] for q in p["queues"]]
    res = ctx.map(_neighbour, [(c, q, p["shared"] == "shared", p["mbps"], p["km"], p["rate"], p["seconds"], p["seed"]) for c, q, _ in cases], text="Running the apps")
    names = [c[2] for c in cases]
    best = max(range(1, len(cases)), key=lambda i: min(res[i]["call"], res[i]["game"]))
    return dict(kpis=[("Best for call and game", names[best]), ("Call and game score", f"{res[best]['call']:.1f} and {res[best]['game']:.1f} of 5"), ("Download then", f"{fmt(res[best]['mbps'])} Mbit/s")],
                charts=[bars("Opinion score", "Score, 1 to 5", names, [("Call", [r["call"] for r in res]), ("Game", [r["game"] for r in res])]),
                        lines("Round trip through the queue", "Time (s)", "ms", [(n, r["t"], r["ping"]) for n, r in zip(names, res)][:8])],
                tables=[table("Results", ["Case", "Call score", "Call delay (ms)", "Game score", "Game delay (ms)", "Download (Mbit/s)"], [[n, r["call"], r["call_ms"], r["game"], r["game_ms"], r["mbps"]] for n, r in zip(names, res)])],
                notes=["L4S needs both sides: the download has to use it and the queue has to mark packets."] if ("l4s" in p["controls"]) != ("l4s" in p["queues"]) else [])


# --------------------------------------------------------------------------- #
@study("system", "connect", "How a phone connects",
       "A sleeping phone gets a message: every signal between phone and network, from the paging to the first data, encoded as on the air. The signals can be opened in Wireshark.",
       [choice("pattern", "Slots", "DDDSU", PATTERNS), number("cycle", "The phone listens every", 1.28, 0.32, 2.56, "s"), number("network", "Work of the base station per signal", 3, 0, 100, "ms"), number("core", "Way to the core network", 10, 0, 500, "ms"), SEED])
def connect(p, ctx):
    cycle = min((0.32, 0.64, 1.28, 2.56), key=lambda c: abs(c - p["cycle"]))
    r = st.ProtocolBench(_packets([0.5], 200, "chat", "DL"), {"chat": 9}, duration=6.0, pattern=p["pattern"], seed=p["seed"],
                         control=st.ControlConfig(paging_cycle=cycle, network=p["network"] / 1e3, core=p["core"] / 1e3)).run()
    m, got = r.messages(), r.packets("DL")
    t = [1e3 * (s.sent - 0.5) for s in m]
    done = 1e3 * float(got["done"][0] - 0.5)
    up = [s.direction != "DL" for s in m]
    return dict(kpis=[("The message arrives after", f"{fmt(done)} ms" if math.isfinite(done) else "not in 5 s"), ("Of that, waiting for the paging", f"{fmt(t[0])} ms"), ("Signals", len(m))],
                charts=[lines("Size of the signals", "Time after the message was sent (ms)", "Bytes", [(n, [v for v, u in zip(t, up) if u == k], [len(s.data) for s, u in zip(m, up) if u == k], "dots") for n, k in (("From the network", False), ("From the phone", True))])],
                tables=[table("Signals", ["Time (ms)", "From", "Signal", "Bytes"], [[v, "Phone" if u else "Network", s.name, len(s.data)] for v, u, s in zip(t, up, m)])],
                notes=[f"Phones can listen every 0.32, 0.64, 1.28 or 2.56 s; {cycle:g} s was used."] if abs(cycle - p["cycle"]) > 1e-9 else [],
                files=[_capture("connections.pcap", st.write_rrc_pcap, r.driver)])


# --------------------------------------------------------------------------- #
def _sleep(job):
    cycle, on, wait, gap, seconds, seed = job
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(1.0, 1.0 + seconds, max(1, rng.poisson(seconds / gap))))
    traffic = Packets.concat([_packets(t, 1000, "chat", "DL"), _packets([0.1], 100, "start", "UL")])
    drx = st.DrxConfig(cycle / 1e3, on / 1e3, wait / 1e3) if cycle else None
    r = st.ProtocolBench(traffic, {"chat": 9, "start": 9}, duration=seconds + 1.5, seed=seed, control=st.ControlConfig(drx=drx, inactivity=math.inf)).run()
    d, slot = r.packets("DL"), r.driver.clock.slot_s
    return st.PowerModel().evaluate(r.driver.activity[0][round(1 / slot):round((1 + seconds) / slot)], slot).power, 1e3 * (d["done"] - d["t"])


@study("system", "sleep", "Battery and sleep of a phone",
       "A connected phone sleeps between short moments of listening. Longer sleep saves battery and makes messages later (power model of TR 38.840).",
       [numbers("cycles", "Sleep cycles", "20, 40, 80, 160, 320", 10, 10240, "ms", most=12), number("on", "Listens for", 8, 1, 1000, "ms"), number("wait", "Stays awake after data for", 40, 1, 2000, "ms"), number("gap", "A message about every", 1, 0.05, 600, "s"),
        whole("seconds", "Simulated time", 30, 5, 3600, "s"), SEED])
def sleep(p, ctx):
    cycles = sorted({float(c) for c in p["cycles"]})
    allowed = (10, 20, 32, 40, 60, 64, 70, 80, 128, 160, 256, 320, 512, 640, 1024, 1280, 2048, 2560, 5120, 10240)      # TS 38.331, drx-LongCycle
    if bad := [c for c in cycles if c not in allowed]:
        raise ValueError(f"5G has no sleep cycle of {bad[0]:g} ms. Take one of {', '.join(map(str, allowed))}")
    if p["on"] >= cycles[0]:
        raise ValueError("The phone must listen for less than its shortest sleep cycle")
    res = ctx.map(_sleep, [(c, p["on"], p["wait"], p["gap"], p["seconds"], p["seed"]) for c in (0, *cycles)], text="Watching the phone")
    awake, power = res[0][0], [r[0] for r in res[1:]]
    delay = [float(np.nanmean(r[1])) for r in res]
    names = ["Always awake", *(f"{c:g} ms" for c in cycles)]
    saved = [100 * (1 - q / awake) for q in power]
    return dict(kpis=[("Most battery saved", f"{fmt(max(saved))} %"), ("With a cycle of", names[1 + int(np.argmax(saved))]), ("Mean delay then", f"{fmt(delay[1 + int(np.argmax(saved))])} ms")],
                charts=[bars("Power of the radio part", "Relative to deep sleep = 1", names, [("Power", [awake, *power])]), cdf("Delay of a message", "ms", [(n, r[1]) for n, r in zip(names, res)][:8])],
                tables=[table("Results", ["Sleep cycle", "Power", "Saved (%)", "Mean delay (ms)", "95 % within (ms)"], [[n, r[0], s, d, float(np.nanpercentile(r[1], 95))] for n, r, s, d in zip(names, res, [0.0, *saved], delay)])])


# --------------------------------------------------------------------------- #
def _handover(job):
    speed, seconds, isd, offset, ttt, dedicated, prbs, seed = job
    x, level = _drive(speed, seconds, isd)
    cells = [st.NrCell(pci=10, identity=0x100, prbs=prbs), st.NrCell(pci=20, identity=0x200, prbs=prbs)]
    r = st.DriveTest(cells, duration=seconds, traces=[st.RadioTrace(level)], seed=seed, apps=[st.Call(start=0.5, seed=seed), st.Download(start=0.5)],
                     control=st.ControlConfig(inactivity=math.inf, offset_db=offset, ttt=ttt / 1e3, dedicated=dedicated)).run()
    t, rate = r.apps["download"].rate(0.1)
    q = [r.apps["call"].quality(d, 1.0) for d in ("DL", "UL")]
    return dict(moves=[(m.kind, m.left, 1e3 * m.interruption if m.arrived is not None else math.nan) for m in r.moves()], t=t, rate=np.asarray(rate) / 1e6, mos=min(a["mos"] for a in q), lost=100 * max(a["lost"] + a["late"] for a in q),
                mbps=r.apps["download"].goodput(1.0) / 1e6)


@study("system", "drive", "Driving during a call and a download",
       "A car passes from one base station to the next while its phone is in a call and downloads: the handover with its real signals, or the lost connection when the network waits too long.",
       [number("speed", "Speed", 90, 3, 500, "km/h"), number("isd", "Distance between the base stations", 500, 100, 5000, "m"), number("offset", "The next cell must be stronger by", 3, -10, 15, "dB"),
        choice("ttt", "For at least", 160, {40: "40 ms", 80: "80 ms", 160: "160 ms", 320: "320 ms", 640: "640 ms", 1280: "1.28 s", 2560: "2.56 s", 5120: "5.12 s"}), choice("dedicated", "Access to the next cell", "own", {"own": "Reserved for the phone", "shared": "Shared with others"}),
        choice("prbs", "Bandwidth", 51, {51: "20 MHz", 106: "40 MHz", 273: "100 MHz"}), SEED])
def drive(p, ctx):
    seconds = max(4.0, (p["isd"] - 100) / (p["speed"] / 3.6))
    if seconds > 600:
        raise ValueError("The drive would take more than 10 minutes. Take a higher speed or a shorter distance")
    ctx.progress(0.1, "Driving")
    r = _handover((p["speed"], seconds, p["isd"], p["offset"], p["ttt"], p["dedicated"] == "own", p["prbs"], p["seed"]))
    x, level = _drive(p["speed"], seconds, p["isd"])
    step = max(1, len(x) // 300)
    t = np.arange(len(x)) / 100
    names = {"handover": "Handover", "reestablishment": "Lost, connected again"}
    first = r["moves"][0] if r["moves"] else None
    return dict(kpis=[(names.get(first[0], first[0]) if first else "Change of cell", (f"{fmt(first[2])} ms without data" if math.isfinite(first[2]) else "no cell found") if first else "none"), ("Call score", f"{r['mos']:.1f} of 5"), ("Download", f"{fmt(r['mbps'])} Mbit/s")],
                charts=[lines("Speed of the download", "Time (s)", "Mbit/s", [("Download", r["t"], r["rate"])]), lines("Received power", "Time (s)", "dBm", [(f"Base station {k + 1}", t[::step], level[::step, k]) for k in (0, 1)])],
                tables=[table("Changes of cell", ["What", "Time (s)", "Without data (ms)"], [[names.get(k, k), a, b if math.isfinite(b) else "not back"] for k, a, b in r["moves"]] or [["None", "", ""]])],
                notes=[f"{r['lost']:.1f} % of the speech was lost or came too late in the worse direction."])


# --------------------------------------------------------------------------- #
def _rush(job):
    n, barring, over, seed = job
    r = st.RachLoad.nr(barring=barring).run(st.beta_arrivals(n, over, seed), seed)
    s = r.summary()
    return 100 * s["success"], s["delay_ms"]["mean"], s["delay_ms"]["p90"], float(np.mean(r.barred_s)), r.start, np.asarray(r.t), np.asarray(r.attempts, float)


@study("system", "rush", "Many devices connect at once",
       "Thousands of meters or phones wake up together, after a power cut for example: how many get through the random access of a 5G cell, and what holding some of them back does.",
       [numbers("devices", "Devices", "5000, 10000, 20000, 30000", 10, 200000, most=10), number("over", "They wake up within", 10, 0.5, 600, "s"), choice("bar", "Hold devices back", "both", {"none": "No", "bar": "Yes", "both": "Compare both"}),
        choice("factor", "Share that may try", 0.5, {0.05: "5 %", 0.1: "10 %", 0.2: "20 %", 0.3: "30 %", 0.5: "50 %", 0.7: "70 %", 0.9: "90 %"}, when={"bar": ["bar", "both"]}), choice("wait", "The others wait about", 4, {4: "4 s", 8: "8 s", 16: "16 s", 32: "32 s", 64: "64 s"}, when={"bar": ["bar", "both"]}), SEED])
def rush(p, ctx):
    n = sorted({int(v) for v in p["devices"]})
    ways = [(None, "Everybody at once")] * (p["bar"] != "bar") + [((p["factor"], float(p["wait"])), "Held back")] * (p["bar"] != "none")
    res = ctx.map(_rush, [(k, b, p["over"], p["seed"]) for b, _ in ways for k in n], text="Devices are waking up", weight=lambda j: j[0])
    by = [res[i * len(n):(i + 1) * len(n)] for i in range(len(ways))]
    end = max(float(r[5][-1]) if len(r[5]) else 1.0 for r in (b[-1] for b in by))
    edges = np.linspace(0, max(end, 1e-3), 61)
    return dict(kpis=[(f"{w[1]}: {n[-1]:,} devices", f"{fmt(b[-1][0])} % get through") for w, b in zip(ways, by)],
                charts=[lines("Devices that get through", "Devices", "%", [(w[1], n, [r[0] for r in b]) for w, b in zip(ways, by)], ylim=[0, 100]),
                        lines(f"Attempts per second with {n[-1]:,} devices", "Time (s)", "Attempts per second", [(w[1], (edges[1:] + edges[:-1]) / 2, np.histogram(b[-1][5], edges, weights=b[-1][6])[0] / np.diff(edges)) for w, b in zip(ways, by)])],
                tables=[table("Results", ["Devices", "Case", "Get through (%)", "Mean delay (ms)", "90 % within (ms)", "Held back (s)"], [[k, w[1], *r[:4]] for w, b in zip(ways, by) for k, r in zip(n, b)])])


# --------------------------------------------------------------------------- #
def _slices(job):
    from propagon.oran import Label, Monitor, Ric, SliceAssurance
    rule, want, mbps, seconds, seed = job
    volume, S = "DRB.MacSduTransmittedVolumeDL", [st.Slice(2, i + 1) for i in range(len(want))]
    seen = Monitor({volume: [Label(slice=s) for s in S]}, every=0.5)
    guard = [SliceAssurance({s: w * 1e6 for s, w in zip(S, want)}, rule)] if rule else []
    bits = mbps * 1e6 * 0.5e-3 / 17 / (53 / 70) * 1.11
    r = st.ProtocolBench(apps=[st.Download(user=u, qos=(9, s)) for u, s in enumerate(S)], n_users=len(S), duration=seconds, dl_bits=bits, seed=seed, ric=Ric([seen, *guard])).run()
    del r
    series = [seen.series(volume, slice=s) for s in S]
    return [(np.asarray(t, float), np.asarray(v, float) / 0.5 / 1e3) for t, v in series]


@study("system", "slices", "Network slices with promised speeds",
       "Customers with a promised speed share one cell. A control program (an O-RAN xApp) watches the cell over the E2 interface and moves radio resources to keep the promises.",
       [numbers("want", "Promised speeds", "15, 10, 5", 0.1, 1000, "Mbit/s", most=6), number("mbps", "Speed of the cell", 25, 1, 1000, "Mbit/s"), several("rules", "Control program", ["none", "soft", "strict"], {"none": "None", "soft": "As little speed missing as possible", "strict": "As many promises kept as possible"}),
        whole("seconds", "Simulated time", 8, 4, 600, "s"), SEED])
def slices(p, ctx):
    names = {"none": "No program", "soft": "Least missing", "strict": "Most kept"}
    res = ctx.map(_slices, [(None if r == "none" else r, p["want"], p["mbps"], p["seconds"], p["seed"]) for r in p["rules"]], text="Sharing the cell")
    who = [f"Customer {i + 1}" for i in range(len(p["want"]))]
    got = [[float(np.nanmean(v[len(v) // 2:])) for _, v in r] for r in res]
    kept = [sum(g > 0.95 * w for g, w in zip(row, p["want"])) for row in got]
    return dict(kpis=[(names[r], f"{k} of {len(who)} promises kept") for r, k in zip(p["rules"], kept)],
                charts=[bars("Speed of every customer", "Mbit/s", who, [("Promised", p["want"]), *((names[r], g) for r, g in zip(p["rules"], got))]),
                        lines(f"Over time: {names[p['rules'][-1]].lower()}", "Time (s)", "Mbit/s", [(w, t, v) for w, (t, v) in zip(who, res[-1])])],
                tables=[table("Results", ["Customer", "Promised (Mbit/s)", *(f"{names[r]} (Mbit/s)" for r in p["rules"])], [[w, a, *(g[i] for g in got)] for i, (w, a) in enumerate(zip(who, p["want"]))])],
                notes=["The promises add up to more than the cell can carry, and the two programs give way differently."] if sum(p["want"]) > p["mbps"] else [])


# --------------------------------------------------------------------------- #
def _network(job):
    from propagon.system.duplex_sim import FrameConfig, sbfd_scenario
    sched, per_cell, files, slots, seed = job
    radio = sbfd_scenario("UMa-FR1", per_cell=per_cell, seed=seed)
    lb = radio.pop("lb")
    n, T = len(lb.ues), slots * 5e-4
    pk = Packets.concat([XRTraffic("VR").arrivals(n, T - 0.05, seed=seed).named("video"), PeriodicTraffic.pose_ul().arrivals(n, T - 0.05, seed=seed + 1).named("pose"), FTPModel3(files).arrivals(n, T - 0.05, seed=seed + 2).named("files")])
    r = st.StackSimulation(lb, pk, dict(video=80, pose=3, files=9), n_slots=slots, frame=FrameConfig.tdd(), scheduler=sched, radio=radio).run()
    return r.flows(0.2 * T)


@study("system", "protocols", "A whole network with every protocol",
       "21 cells whose phones receive virtual reality, send their movements and load files through the complete protocol stack, with and without priorities for the video.",
       [choice("per_cell", "Phones per cell", 3, [1, 2, 3, 5, 10]), number("files", "Files per phone and second", 4, 0.1, 20), whole("slots", "Slots", 800, 400, 100000), SEED], memory=2.0)
def protocols(p, ctx):
    names = {"pf": "Everybody the same", "qos": "Video first"}
    res = ctx.map(_network, [(s, p["per_cell"], p["files"], p["slots"], p["seed"]) for s in names], text="Simulating 21 cells")
    flows = {"video": "Video", "pose": "Movements", "files": "Files"}
    f = dict(zip(names, res))
    return dict(kpis=[(f"Video in time: {names[s].lower()}", f"{fmt(100 * f[s]['video']['in_time'])} %") for s in names],
                charts=[bars("Median delay", "ms", list(flows.values()), [(names[s], [f[s][k]["p50_ms"] for k in flows]) for s in names]), bars("Delay that 95 % stay below", "ms", list(flows.values()), [(names[s], [f[s][k]["p95_ms"] for k in flows]) for s in names])],
                tables=[table("Results", ["Traffic", "Scheduler", "Packets", "Median (ms)", "95 % within (ms)", "Delivered (%)"], [[flows[k], names[s], int(f[s][k]["packets"]), f[s][k]["p50_ms"], f[s][k]["p95_ms"], 100 * f[s][k]["delivered"]] for k in flows for s in names])])
