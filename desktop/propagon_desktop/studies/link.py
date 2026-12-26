"""Studies of the Link workspace: the physical layer, on ``propagon.link``."""
from __future__ import annotations

import math

import numpy as np

import propagon.link as L
from propagon import AntennaArray, cdl

from . import bars, cdf, choice, fmt, heat, lines, number, numbers, several, study, table, whole

TABLES = {"qam64": "64QAM table", "qam256": "256QAM table", "qam64lowse": "Low spectral efficiency table"}
TDL = {f"TDL-{m}": f"TDL-{m} ({'no line of sight' if m in 'ABC' else 'line of sight'})" for m in "ABCDE"}
BANDS = {"5,15": "5 MHz, 15 kHz", "10,30": "10 MHz, 30 kHz", "20,30": "20 MHz, 30 kHz", "50,30": "50 MHz, 30 kHz",
         "100,30": "100 MHz, 30 kHz", "100,120": "100 MHz, 120 kHz", "400,120": "400 MHz, 120 kHz"}
ESTIMATORS = {"perfect": "Perfect channel knowledge", "ls": "Least squares", "lmmse": "LMMSE"}
DETECTORS = {"mmse": "MMSE", "zf": "Zero forcing", "kbest": "K-best", "ml": "Maximum likelihood"}
SEED = whole("seed", "Random seed", 1)


def _carrier(band):
    bw, scs = (float(v) for v in band.split(","))
    return L.Carrier(bandwidth_mhz=bw, scs_khz=scs)


def _tdl(name, ds_ns):
    return cdl.TDL.from_3gpp(name.split("-")[1], delay_spread=ds_ns * 1e-9)


def _crossing(x, y, target=0.1):
    """Where a falling curve reaches ``target``, on a logarithmic scale; ``nan`` when it does not."""
    x, y = np.asarray(x, float), np.maximum(np.asarray(y, float), 1e-6)
    for i in range(1, len(x)):
        if y[i - 1] > target >= y[i]:
            t = (math.log(y[i - 1]) - math.log(target)) / (math.log(y[i - 1]) - math.log(y[i]))
            return float(x[i - 1] + t * (x[i] - x[i - 1]))
    return float(x[0]) if len(x) and y[0] <= target else float("nan")


def _reach(x, y, target=0.1):
    """`_crossing` for a table: in words when the whole curve is below ``target``, because the first point is not the answer."""
    return f"below {x[0]:g}" if len(x) and y[0] <= target else _crossing(x, y, target)


def _db(v):
    return 10 * np.log10(np.maximum(v, 1e-30))


# --------------------------------------------------------------------------- #
def _coded(job):
    p, mcs, snr = job
    c = _carrier(p["band"])
    n_tx, n_rx = p["layers"], p["rx"]
    factory = None
    if p["channel"] != "AWGN":
        model, times = _tdl(p["channel"], p["ds"]), L.channel_times(c, 1)

        def factory(g):
            return model.channel(fc=p["fc"] * 1e9, speed=p["speed"] / 3.6, times=times, n_rx=n_rx, n_tx=n_tx, rng=g)
    pdsch = None
    if factory is not None and (n_tx > 1 or p["estimator"] != "perfect"):
        dmrs = L.DMRSConfig(additional_position=p["dmrs"])
        pdsch = L.SharedChannel(ports=tuple(L.supported_ports(dmrs)[:n_tx]), start_symbol=2, dmrs=dmrs)
    r = L.run_coded(c, mcs, p["table"], [snr], channel_factory=factory, n_blocks=p["blocks"], pdsch=pdsch,
                    rng=np.random.default_rng([p["seed"], mcs]), target_errors=p["errors"],
                    estimator=p["estimator"] if pdsch else "perfect", detector=p["detector"] if pdsch else None)
    return dict(bler=float(r.bler[0]), mbps=float(r.throughput_mbps[0]), blocks=int(r.blocks[0]), tbs=int(r.tbs), qm=r.qm,
                rate=float(r.rate), its=float(r.iterations[0]))


@study("link", "coded", "Error rate and throughput",
       "Transport blocks through the whole 5G NR chain: LDPC, modulation, reference signals, fading channel, "
       "channel estimation, MIMO detection and decoding (TS 38.211, 38.212, 38.214).",
       [choice("band", "Carrier", "20,30", BANDS), choice("table", "MCS table", "qam64", TABLES),
        numbers("mcs", "MCS indices", "4, 9, 15, 22", 0, 28, most=29),
        choice("channel", "Channel", "TDL-C", {"AWGN": "AWGN (no fading)", **TDL}),
        number("ds", "Delay spread", 100, 0, 5000, "ns", when={"channel": list(TDL)}),
        number("speed", "Speed", 3, 0, 1000, "km/h", when={"channel": list(TDL)}),
        number("fc", "Carrier frequency", 3.5, 0.4, 300, "GHz", when={"channel": list(TDL)}),
        choice("layers", "Layers", 1, [1, 2, 4], when={"channel": list(TDL)}),
        choice("rx", "Receive antennas", 2, [1, 2, 4, 8], when={"channel": list(TDL)}),
        choice("estimator", "Channel estimation", "lmmse", ESTIMATORS, when={"channel": list(TDL)}),
        choice("dmrs", "Extra DM-RS positions", 1, [0, 1, 2, 3], when={"channel": list(TDL)}),
        choice("detector", "Detector", "mmse", DETECTORS, when={"channel": list(TDL)}),
        numbers("snr", "SNR", "-4:2:26", -30, 60, "dB"),
        whole("blocks", "Most blocks per point", 100, 1, 1000000),
        whole("errors", "Stop a point after this many errors", 50, 1, 100000), SEED])
def coded(p, ctx):
    if p["channel"] == "AWGN":
        p = dict(p, layers=1, rx=1)
    if p["layers"] > p["rx"]:
        raise ValueError("the receiver needs at least as many antennas as there are layers")
    mcs = sorted({int(m) for m in p["mcs"]})
    top = max(i for i in range(32) if _mcs_ok(i, p["table"]))
    if mcs[-1] > top:
        raise ValueError(f"this MCS table ends at index {top}")
    qm = max(L.mcs(m, p["table"])[0] for m in mcs)
    if p["detector"] == "ml" and qm * p["layers"] > 12:
        raise ValueError("maximum likelihood is too slow for this many layers and bits per symbol. Use K-best, which is close to it")
    snr = sorted(set(p["snr"]))
    jobs = [(p, m, s) for m in mcs for s in snr]
    res = ctx.map(_coded, jobs, text="Simulating transport blocks", weight=lambda j: 1 + L.mcs(j[1], p["table"])[0] * float(L.mcs(j[1], p["table"])[1]))
    rows = [res[i * len(snr):(i + 1) * len(snr)] for i in range(len(mcs))]
    n_rb, scs = _carrier(p["band"]).n_rb, float(p["band"].split(",")[1])
    slot = 1e-3 / (scs / 15)
    best = np.max([[r["mbps"] for r in row] for row in rows], axis=0)
    at10 = [_reach(snr, [r["bler"] for r in row]) for row in rows]
    floor = 0.5 / max(r["blocks"] for row in rows for r in row)
    name = lambda m, row: f"MCS {m} ({_mod(row[0]['qm'])} {row[0]['rate']:.2f})"          # noqa: E731
    return dict(
        kpis=[("Highest throughput", f"{fmt(best.max())} Mbit/s"), ("Resource blocks", n_rb),
              ("Transport blocks simulated", f"{sum(r['blocks'] for row in rows for r in row):,}")],
        charts=[lines("Block error rate", "SNR (dB)", "Block error rate",
                      [(name(m, row), snr, [r["bler"] for r in row]) for m, row in zip(mcs, rows)],
                      log=True, ylim=[floor, 1], note="A line that falls off the bottom had no error in the next point."),
                lines("Throughput", "SNR (dB)", "Throughput (Mbit/s)",
                      [(name(m, row), snr, [r["mbps"] for r in row]) for m, row in zip(mcs, rows)] + [("Best MCS", snr, best, "dash")])],
        tables=[table("MCS", ["MCS", "Modulation", "Code rate", "Block (bits)", "Peak (Mbit/s)", "SNR at 10 % errors (dB)"],
                      [[m, _mod(row[0]["qm"]), row[0]["rate"], row[0]["tbs"], row[0]["tbs"] / slot / 1e6, a]
                       for m, row, a in zip(mcs, rows, at10)]),
                table("Every point", ["MCS", "SNR (dB)", "Blocks", "Block error rate", "Throughput (Mbit/s)", "LDPC iterations"],
                      [[m, s, r["blocks"], r["bler"], r["mbps"], r["its"]] for m, row in zip(mcs, rows) for s, r in zip(snr, row)])])


def _mcs_ok(i, tab):
    try:
        L.mcs(i, tab)
        return True
    except (ValueError, IndexError, KeyError):
        return False


def _mod(qm):
    return {1: "BPSK", 2: "QPSK", 4: "16QAM", 6: "64QAM", 8: "256QAM", 10: "1024QAM"}[qm]


# --------------------------------------------------------------------------- #
def _uncoded(job):
    p, scheme, seed = job
    car = L.Carrier(n_rb=52, scs_khz=30)
    kw = {}
    if p["channel"] != "AWGN":
        model, times = _tdl(p["channel"], p["ds"]), L.channel_times(car, 2, per_sample=2)
        kw = dict(channel_factory=lambda g: model.channel(fc=p["fc"] * 1e9, speed=p["speed"] / 3.6, times=times, rng=g), n_drops=1)
    r = L.run_uncoded(car, scheme, p["snr"], n_slots=2, domain="time", rng=seed, **kw)
    return np.asarray(r.ber), np.asarray(r.reference["awgn" if p["channel"] == "AWGN" else "rayleigh_flat"])


@study("link", "modulation", "Modulation and OFDM",
       "Bit error rate before coding, with the signal passed through the channel sample by sample, next to the exact curves.",
       [several("schemes", "Modulation", ["qpsk", "16qam", "64qam", "256qam"],
                {"qpsk": "QPSK", "16qam": "16QAM", "64qam": "64QAM", "256qam": "256QAM", "1024qam": "1024QAM"}),
        choice("channel", "Channel", "AWGN", {"AWGN": "AWGN (no fading)", **TDL}),
        number("ds", "Delay spread", 100, 0, 5000, "ns", when={"channel": list(TDL)}),
        number("speed", "Speed", 120, 0, 1000, "km/h", when={"channel": list(TDL)}),
        number("fc", "Carrier frequency", 3.5, 0.4, 300, "GHz", when={"channel": list(TDL)}),
        numbers("snr", "SNR", "0:2:36", -20, 60, "dB"), whole("drops", "Channel drops of two slots", 16, 1, 100000), SEED])
def modulation(p, ctx):
    jobs = [(p, s, [p["seed"], i, k]) for i, s in enumerate(p["schemes"]) for k in range(p["drops"])]
    res = ctx.map(_uncoded, jobs, text="Simulating slots")
    series, d = [], p["drops"]
    for i, s in enumerate(p["schemes"]):
        part = res[i * d:(i + 1) * d]
        ber = np.mean([r[0] for r in part], axis=0)
        series += [(s.upper(), p["snr"], ber, "dots"), (f"{s.upper()} exact", p["snr"], np.where(part[0][1] > 1e-7, part[0][1], np.nan), "dash")]
    exact = "AWGN" if p["channel"] == "AWGN" else "flat Rayleigh fading"
    return dict(charts=[lines("Bit error rate before coding", "SNR (dB)", "Bit error rate", series, log=True,
                              note=f"Dashed: exact curves for {exact}.")],
                notes=["Above the dashed curve at high SNR: interference between subcarriers from Doppler, or a delay spread "
                       "beyond the cyclic prefix."] if p["channel"] != "AWGN" else [])


# --------------------------------------------------------------------------- #
CODES = {"ldpc": "5G LDPC", "polar": "5G polar (CRC, list 8)", "turbo": "LTE turbo", "conv": "Convolutional, K = 7"}


def _code_point(job):
    from propagon.link import conv, turbo
    code, k, rate, ebno, blocks, seed = job
    g = np.random.default_rng(seed)
    n = int(round(k / rate))
    u = g.integers(0, 2, (blocks, k)).astype(np.int8)

    def llr(c, r):
        s2 = 1 / (2 * r * 10 ** (ebno / 10))
        return 2 * ((1.0 - 2.0 * c) + g.normal(0, math.sqrt(s2), c.shape)) / s2
    if code == "ldpc":
        b = L.ldpc_block(k, n, 1)
        bad = np.any((b.decode(llr(b.encode(u), k / n), 30)[1] < 0) != u, -1)
    elif code == "polar":
        pc = L.polar_code(k + 11, n)
        cb = L.crc_attach(u, "11")
        y = L.polar_rate_recover(llr(L.polar_rate_match(L.polar_encode(cb, pc), pc), k / n), pc)
        cand, met = L.polar_decode(y, pc, 8)
        out, _ = L.select_path(cand, met, L.crc_check(cand, "11"))
        bad = np.any(out != cb, -1)
    elif code == "turbo":
        tc = turbo.turbo_code(k)
        e = turbo.turbo_rate_match(turbo.turbo_streams(turbo.turbo_encode(u, tc), tc), n, rv=0)
        y = turbo.turbo_codeword(turbo.turbo_rate_recover(llr(e, k / n), tc.k + 4, rv=0))
        bad = np.any(turbo.turbo_decode(y, tc, 8) != u, -1)
    else:
        cc = conv.conv_code(rate, 7)
        bad = np.any(conv.viterbi_decode(llr(conv.conv_encode(u, cc, "zero"), k / (n + 6 / rate)), cc, "zero") != u, -1)
    return int(bad.sum())


@study("link", "codes", "Channel codes",
       "LDPC, polar, turbo and convolutional codes on the same blocks, next to the shortest SNR any code of this length can reach.",
       [several("codes", "Codes", ["ldpc", "polar", "turbo", "conv"], CODES),
        choice("k", "Information bits", 512, [64, 128, 256, 512, 1024]), choice("rate", "Code rate", 0.5, {0.5: "1/2", 1 / 3: "1/3"}),
        numbers("ebno", "Eb/N0", "0:0.5:5", -3, 15, "dB"), whole("blocks", "Blocks per point", 400, 50, 10000000), SEED])
def codes(p, ctx):
    k, rate, step = p["k"], p["rate"], 200
    n = int(round(k / rate))
    if "polar" in p["codes"] and k + 11 > 1013:
        raise ValueError("the polar code takes at most 512 information bits here")
    parts = [min(step, p["blocks"] - i) for i in range(0, p["blocks"], step)]
    jobs = [(c, k, rate, e, b, [p["seed"], j, i]) for c in p["codes"] for i, e in enumerate(p["ebno"]) for j, b in enumerate(parts)]
    res = np.array(ctx.map(_code_point, jobs, text="Decoding", weight=lambda j: {"turbo": 6, "polar": 3}.get(j[0], 1)), float)
    res = res.reshape(len(p["codes"]), len(p["ebno"]), len(parts)).sum(-1) / p["blocks"]
    es = np.asarray(p["ebno"]) + 10 * math.log10(rate)
    na = np.array([float(L.bler_normal_approx(k, n, s)) for s in es])
    series = [(CODES[c], p["ebno"], r) for c, r in zip(p["codes"], res)]
    return dict(charts=[lines("Block error rate", "Eb/N0 (dB)", "Block error rate",
                              series + [("Best possible (normal approximation)", p["ebno"], np.where(na > 0.2 / p["blocks"], na, np.nan), "dash")],
                              log=True, ylim=[0.5 / p["blocks"], 1])],
                tables=[table("Eb/N0 at 1 % block errors", ["Code", "Eb/N0 (dB)", "Loss to the best possible (dB)"],
                              [[CODES[c], _crossing(p["ebno"], r, 0.01), _crossing(p["ebno"], r, 0.01) - _crossing(p["ebno"], na, 0.01)]
                               for c, r in zip(p["codes"], res)])],
                notes=[f"Blocks of {k} bits in {n} coded bits, BPSK over AWGN. Turbo: 8 iterations; LDPC: 30."])


# --------------------------------------------------------------------------- #
def _estimate(job):
    p, seed = job
    c = _carrier(p["band"])
    cfg = L.DMRSConfig(additional_position=p["dmrs"])
    n = p["layers"]
    pdsch = L.SharedChannel(ports=tuple(L.supported_ports(cfg)[:n]), dmrs=cfg, start_symbol=2)
    model, times = _tdl(p["channel"], p["ds"]), L.channel_times(c, 1)
    r = L.run_estimation(c, pdsch, p["snr"], n_drops=1, rng=seed, channel_factory=lambda g: model.channel(
        fc=p["fc"] * 1e9, speed=p["speed"] / 3.6, times=times, n_rx=2, n_tx=n, rng=g))
    H = r.last["H"][7, :, 0, 0]
    return ({m: np.asarray(r.nmse[m]) for m in ("ls", "lmmse")}, _db(np.abs(H) ** 2),
            {m: _db(np.abs(r.last[m].H[7, :, 0, 0]) ** 2) for m in ("ls", "lmmse")})


@study("link", "estimation", "Channel estimation",
       "How well the receiver learns the channel from the DM-RS of one slot: least squares against LMMSE.",
       [choice("band", "Carrier", "10,30", BANDS), choice("channel", "Channel", "TDL-C", TDL),
        number("ds", "Delay spread", 300, 0, 5000, "ns"), number("speed", "Speed", 30, 0, 1000, "km/h"),
        number("fc", "Carrier frequency", 3.5, 0.4, 300, "GHz"), choice("layers", "Layers", 1, [1, 2, 4]),
        choice("dmrs", "Extra DM-RS positions", 1, [0, 1, 2, 3]), numbers("snr", "SNR", "-5:5:35", -20, 60, "dB"),
        whole("drops", "Channel drops", 24, 1, 100000), SEED])
def estimation(p, ctx):
    res = ctx.map(_estimate, [(p, [p["seed"], k]) for k in range(p["drops"])], text="Estimating channels")
    nm = {m: _db(np.mean([r[0][m] for r in res], axis=0)) for m in ("ls", "lmmse")}
    _, true, est = res[0]
    k = np.arange(true.size)
    return dict(charts=[lines("Estimation error", "SNR (dB)", "Error power (dB)", [("Least squares", p["snr"], nm["ls"]), ("LMMSE", p["snr"], nm["lmmse"])],
                              note="Relative to the power of the channel."),
                        lines("One slot of the first drop", "Subcarrier", "Channel gain (dB)",
                              [("Least squares", k, est["ls"]), ("LMMSE", k, est["lmmse"]), ("True channel", k, true, "dash")],
                              note=f"At {p['snr'][-1]:g} dB, middle of the slot.")],
                kpis=[("LMMSE gain at the lowest SNR", f"{fmt(nm['ls'][0] - nm['lmmse'][0])} dB")])


# --------------------------------------------------------------------------- #
def _detect(job):
    n_tx, n_rx, scheme, snr, methods, n, seed = job
    g = np.random.default_rng(seed)
    pts, lab = L.constellation(scheme)
    pts = np.asarray(pts)
    lab = np.asarray(lab).reshape(pts.size, -1)
    H = (g.standard_normal((n, n_rx, n_tx)) + 1j * g.standard_normal((n, n_rx, n_tx))) / math.sqrt(2)
    n0 = n_tx * 10 ** (-snr / 10)
    x = g.integers(pts.size, size=(n, n_tx))
    y = np.einsum("nru,nu->nr", H, pts[x]) + math.sqrt(n0 / 2) * (g.standard_normal((n, n_rx)) + 1j * g.standard_normal((n, n_rx)))
    return [float(np.mean((L.detect(y, H, n0, scheme, m, k=16) < 0) != lab[x])) for m in methods]


@study("link", "mimo", "MIMO detection",
       "Soft detectors on independent Rayleigh fading: bit error rate before coding.",
       [choice("tx", "Layers", 4, [2, 4, 8]), choice("rx", "Receive antennas", 4, [2, 4, 8, 16]),
        choice("scheme", "Modulation", "16qam", {"qpsk": "QPSK", "16qam": "16QAM", "64qam": "64QAM", "256qam": "256QAM"}),
        several("methods", "Detectors", ["zf", "mmse", "kbest"], DETECTORS), numbers("snr", "SNR per receive antenna", "0:3:30", -10, 60, "dB"),
        whole("n", "Channel uses per point", 20000, 1000, 100000000), SEED], memory=0.8)
def mimo(p, ctx):
    if p["rx"] < p["tx"]:
        raise ValueError("the receiver needs at least as many antennas as there are layers")
    bits = {"qpsk": 2, "16qam": 4, "64qam": 6, "256qam": 8}[p["scheme"]]
    if "ml" in p["methods"] and bits * p["tx"] > 12:
        raise ValueError("maximum likelihood would test too many combinations here. Take fewer layers, a smaller modulation, or K-best")
    size = 5000
    parts = [min(size, p["n"] - i) for i in range(0, p["n"], size)]
    jobs = [(p["tx"], p["rx"], p["scheme"], s, p["methods"], n, [p["seed"], i, j]) for i, s in enumerate(p["snr"]) for j, n in enumerate(parts)]
    res = np.array(ctx.map(_detect, jobs, text="Detecting")).reshape(len(p["snr"]), len(parts), -1)
    ber = np.average(res, axis=1, weights=parts)
    return dict(charts=[lines("Bit error rate before coding", "SNR per receive antenna (dB)", "Bit error rate",
                              [(DETECTORS[m], p["snr"], ber[:, i]) for i, m in enumerate(p["methods"])], log=True)])


# --------------------------------------------------------------------------- #
CSI = {"identity": "No precoding", "type1": "Type I, whole band", "type1s": "Type I, per subband", "type2": "Type II",
       "etype2": "Enhanced Type II", "svd": "Ideal (SVD)"}
PORTS = {4: (1, 2), 8: (1, 4), 16: (2, 4), 32: (2, 8)}


def _precoding(job):
    p, seed = job
    car = L.Carrier(scs_khz=30, n_rb=24)
    r, c = PORTS[p["ports"]]
    tx = AntennaArray(rows=r, cols=c, polarization="X", element="3gpp")
    rx = AntennaArray(rows=1, cols=p["ue"] // 2, polarization="X")
    perm = [int(v) for v in L.port_order(tx)]
    ch = cdl.CDL.from_3gpp(p["channel"].split("-")[1], delay_spread=p["ds"] * 1e-9).channel(
        p["fc"] * 1e9, tx_array=tx, rx_array=rx, rng=np.random.default_rng(seed), speed=3 / 3.6, times=L.channel_times(car, 1))
    H = L.frequency_channel(ch, car, 1)[0][6::12][:, :, perm]
    H = H / np.sqrt(np.mean(np.abs(H) ** 2))
    out = []
    for s in p["schemes"]:
        cfg = L.CSIConfig(codebook=s.rstrip("s") if s == "type1s" else s, **({"subband_size": 4} if s in ("type1s", "type2", "etype2") else {}))
        row = []
        for snr in p["snr"]:
            rr = L.select_rank(H, 10 ** (-snr / 10), cfg)
            row.append((rr.report.rate / H.shape[0], rr.rank, rr.report.bits or 0))
        out.append(row)
    return np.array(out, float)


@study("link", "precoding", "Precoding and channel feedback",
       "The codebooks of TS 38.214 on a clustered channel: the rate each reaches and the feedback it costs.",
       [several("schemes", "Feedback", ["identity", "type1", "type1s", "type2", "etype2", "svd"], CSI),
        choice("ports", "Base station ports", 16, [4, 8, 16, 32]), choice("ue", "User antennas", 2, [2, 4]),
        choice("channel", "Channel", "CDL-C", [f"CDL-{m}" for m in "ABCDE"]), number("ds", "Delay spread", 300, 1, 5000, "ns"),
        number("fc", "Carrier frequency", 3.5, 0.4, 100, "GHz"), numbers("snr", "SNR", "0:5:30", -20, 60, "dB", most=20),
        whole("drops", "Channel drops", 24, 1, 100000), SEED])
def precoding(p, ctx):
    if p["ports"] < 8 and {"type2", "etype2"} & set(p["schemes"]):
        p["schemes"] = [s for s in p["schemes"] if s not in ("type2", "etype2")] or ["type1"]
    res = np.mean(ctx.map(_precoding, [(p, [p["seed"], k]) for k in range(p["drops"])], text="Choosing precoders"), axis=0)
    j = int(np.argmin(np.abs(np.asarray(p["snr"]) - 20)))
    return dict(charts=[lines("Spectral efficiency", "SNR (dB)", "bit/s/Hz", [(CSI[s], p["snr"], res[i, :, 0], "dash" if s == "svd" else "line") for i, s in enumerate(p["schemes"])]),
                        bars(f"Feedback at {p['snr'][j]:g} dB", "Bits per report", [CSI[s] for s in p["schemes"] if s != "svd"],
                             [("Bits", [res[i, j, 2] for i, s in enumerate(p["schemes"]) if s != "svd"])])],
                tables=[table(f"At {p['snr'][j]:g} dB", ["Feedback", "bit/s/Hz", "Mean rank", "Bits per report"],
                              [[CSI[s], *res[i, j]] for i, s in enumerate(p["schemes"])])])


# --------------------------------------------------------------------------- #
BEAM = {"p1": "SSB sweep", "p2": "Plus narrow beams", "p3": "Plus user beam refinement", "exhaustive": "Every beam pair", "optimum": "Digital optimum"}


def _beams(job):
    p, seed = job
    g = np.random.default_rng(seed)
    fc = p["fc"] * 1e9
    n = p["panel"]
    gnb, ue = AntennaArray(rows=n, cols=n, polarization="V", element="3gpp"), AntennaArray(rows=1, cols=4, polarization="V")
    ssb = L.grid_beams(gnb, fc, 8, 2, (-60, 60), (90, 120), active=(min(4, n), min(4, n)))
    narrow = L.grid_beams(gnb, fc, 2 * n if n < 16 else 32, max(4, n // 2), (-60, 60), (80, 130))
    ueb = L.grid_beams(ue, fc, 8, 1, (-90, 90))
    m = cdl.CDL.from_3gpp(p["channel"].split("-")[1], p["ds"] * 1e-9).scale_angles(
        mean_aod=float(g.uniform(-50, 50)), mean_zod=float(g.uniform(95, 110)), mean_aoa=float(g.uniform(-60, 60)), mean_zoa=90.0)
    ch = m.channel(fc, tx_array=gnb, rx_array=ue, rng=g)
    return np.array([[L.beam_management(ch, ssb, narrow, ueb, snr_db=s, rng=g).gain_db[k] for k in BEAM] for s in p["snr"]])


@study("link", "beams", "Beam management",
       "Finding the beam at millimetre waves: synchronization blocks, narrow beams, then the user's own beam (TS 38.213, 38.214).",
       [number("fc", "Carrier frequency", 28, 6, 100, "GHz"), choice("panel", "Base station panel", 8, {4: "4 by 4", 8: "8 by 8", 16: "16 by 16"}),
        choice("channel", "Channel", "CDL-C", [f"CDL-{m}" for m in "ABCDE"]), number("ds", "Delay spread", 100, 1, 5000, "ns"),
        numbers("snr", "SNR per antenna pair", "-30:5:0", -50, 40, "dB", most=20), whole("drops", "Channel drops", 48, 1, 100000), SEED])
def beams(p, ctx):
    res = np.array(ctx.map(_beams, [(p, [p["seed"], k]) for k in range(p["drops"])], text="Sweeping beams"))
    mean, j = res.mean(0), len(p["snr"]) // 2
    return dict(charts=[lines("Mean beamforming gain", "SNR per antenna pair (dB)", "Gain (dB)", [(v, p["snr"], mean[:, i], "dash" if i > 2 else "line") for i, v in enumerate(BEAM.values())]),
                        cdf(f"Loss to every beam pair at {p['snr'][j]:g} dB", "Loss (dB)", [(v, res[:, j, 3] - res[:, j, i]) for i, v in enumerate(list(BEAM.values())[:3])])])


# --------------------------------------------------------------------------- #
OLLA = {"off": "No outer loop", "0.1": "Outer loop, 10 % target", "0.3": "Outer loop, 30 % target"}


def _adapt(job):
    from propagon.link import adaptation as A
    p, loop, seed = job
    car = L.Carrier(scs_khz=30, n_rb=24)
    tx = AntennaArray(rows=1, cols=2, polarization="X", element="3gpp")
    rx = AntennaArray(rows=1, cols=1, polarization="X")
    csi = L.CSIConfig(codebook="type1", port_order=tuple(int(x) for x in L.port_order(tx)))
    times = np.arange(p["slots"] + 14) * 1e-3 / 2 ** car.mu
    ch = cdl.CDL.from_3gpp("C", p["ds"] * 1e-9).channel(p["fc"] * 1e9, tx_array=tx, rx_array=rx, rng=np.random.default_rng([*seed, 0]), speed=p["speed"] / 3.6, times=times)
    r = A.run_adaptive(car, ch, p["snr"], p["slots"], csi=csi, csi_period=p["period"], olla=False if loop == "off" else A.OuterLoop(target=float(loop)),
                       genie=loop == "off", rng=np.random.default_rng([*seed, 1]))
    return r.throughput_mbps, r.bler_first, r.residual_bler, r.mean_mcs, r.mean_rank, r.genie_mbps or np.nan, np.asarray(r.trace["mcs"], float), np.asarray(r.trace["delivered"], float), r.slot_ms


@study("link", "adaptation", "Link adaptation and HARQ",
       "The closed loop: the user reports the channel, the base station picks rank, precoder and MCS, HARQ repairs the rest (4 by 2 antennas, 24 resource blocks).",
       [number("snr", "SNR", 15, -10, 40, "dB"), number("speed", "Speed", 30, 0, 500, "km/h"), number("fc", "Carrier frequency", 3.5, 0.4, 100, "GHz"),
        number("ds", "Delay spread", 300, 1, 5000, "ns"), choice("period", "Slots between reports", 10, [5, 10, 20, 40, 80]),
        several("loops", "Rate control", ["off", "0.1", "0.3"], OLLA), whole("slots", "Slots", 200, 50, 20000), whole("drops", "Channel drops", 8, 1, 10000), SEED])
def adaptation(p, ctx):
    jobs = [(p, o, [p["seed"], k]) for o in p["loops"] for k in range(p["drops"])]
    res = ctx.map(_adapt, jobs, text="Running the loop")
    rows, tr_m, tr_t = [], [], []
    genie = np.nan
    for i, o in enumerate(p["loops"]):
        part = res[i * p["drops"]:(i + 1) * p["drops"]]
        m = np.mean([[float(v) for v in r[:6]] for r in part], axis=0)
        if o == "off":
            genie = m[5]
        rows.append([OLLA[o], *m[:5]])
        first = part[0]
        t = np.arange(first[6].size) * first[8]
        w = max(1, first[6].size // 100)
        tr_m.append((OLLA[o], t, np.where(first[6] >= 0, first[6], np.nan), "step"))
        tr_t.append((OLLA[o], t[w - 1:], np.convolve(first[7], np.ones(w) / w, "valid") / first[8] / 1e3))
    out = dict(charts=[bars("Throughput", "Mbit/s", [r[0] for r in rows], [("Throughput", [r[1] for r in rows])]),
                       lines("Chosen MCS, first drop", "Time (ms)", "MCS index", tr_m), lines("Throughput over time, first drop", "Time (ms)", "Mbit/s", tr_t)],
               tables=[table("Mean over the drops", ["Rate control", "Mbit/s", "First-transmission error rate", "Error rate after HARQ", "Mean MCS", "Mean rank"], rows)])
    if np.isfinite(genie):
        out["kpis"] = [("With perfect knowledge of every slot", f"{fmt(genie)} Mbit/s")]
    return out


# --------------------------------------------------------------------------- #
def _harq(job):
    from propagon.link import conformance as V
    p, mode, snr, seed = job
    qm, rate = L.mcs(p["mcs"], "qam64")
    r = V.run_harq(L.Carrier(scs_khz=30, n_rb=12), L.SharedChannel(link="downlink", start_symbol=2, n_symbols=12), qm, float(rate), [snr],
                   channel=p["channel"], n_rx=2, n_tb=p["blocks"], rv_sequence=(0, 0, 0, 0) if mode == "chase" else (0, 2, 3, 1), estimator=p["estimator"], rng=seed)
    return np.asarray(r.bler_after[0]), float(r.transmissions[0])


@study("link", "harq", "HARQ combining",
       "What each retransmission repairs: the same bits again (chase combining) or new parity bits (incremental redundancy).",
       [whole("mcs", "MCS index", 24, 0, 28), choice("channel", "Channel", "TDLC300-100", {"TDLA30-10": "TDL-A 30 ns, 10 Hz", "TDLB100-400": "TDL-B 100 ns, 400 Hz", "TDLC300-100": "TDL-C 300 ns, 100 Hz"}),
        choice("estimator", "Channel estimation", "lmmse", ESTIMATORS), numbers("snr", "SNR", "0:2:20", -20, 50, "dB"), whole("blocks", "Blocks per point", 100, 20, 1000000), SEED])
def harq(p, ctx):
    modes = {"chase": "Chase", "ir": "Incremental redundancy"}
    jobs = [(p, m, s, p["seed"]) for m in modes for s in p["snr"]]
    res = ctx.map(_harq, jobs, text="Sending blocks")
    n = len(p["snr"])
    ch = []
    for i, (m, name) in enumerate(modes.items()):
        b = np.array([r[0] for r in res[i * n:(i + 1) * n]])
        ch.append(lines(name, "SNR (dB)", "Block error rate", [(f"After {k + 1} transmission{'s' if k else ''}", p["snr"], b[:, k]) for k in range(b.shape[1])], log=True, ylim=[0.5 / p["blocks"], 1]))
    ch.append(lines("Transmissions per block", "SNR (dB)", "Mean transmissions", [(name, p["snr"], [r[1] for r in res[i * n:(i + 1) * n]]) for i, name in enumerate(modes.values())]))
    return dict(charts=ch)


# --------------------------------------------------------------------------- #
def _amplifier(job):
    from propagon.link import impairments as I
    name, back, dpd, scheme, seed = job
    fc = 2.1e9 if name.startswith("2.1") else 28e9
    car = L.Carrier(n_rb=51, scs_khz=30, nfft=4096) if fc < 6e9 else L.Carrier(n_rb=66, scs_khz=120, nfft=4096)
    sg, g = L.slot_grid(car, L.SharedChannel()), np.random.default_rng(seed)
    bits = {"qpsk": 2, "16qam": 4, "64qam": 6, "256qam": 8}[scheme]
    ideal = np.concatenate([sg.map(L.modulate(g.integers(0, 2, sg.n_data_re * bits), scheme.upper())[None])[0] for _ in range(2)], axis=1)
    cp, w = int(car.cp_lengths(1)[1]), I.evm_window(car)["w"]
    x = L.ofdm_modulate(ideal, car, window=(cp - w) // 2)
    y = I.PowerAmplifier(name, memory=True, backoff_db=back, dpd=dpd)(x, car.sample_rate)
    a = I.aclr(y, car, fc=fc)
    f, s = L.psd(np.asarray(y).ravel(), car.sample_rate, 1024)
    return float(L.measure_evm(y, car, sg, ideal).evm), float(a["worst_db"]), float(a["limit_db"]), float(I.evm_limit(scheme.upper(), fc=fc)), np.asarray(f) / 1e6, np.asarray(s)


@study("link", "amplifier", "Power amplifier",
       "Distortion of a real power amplifier against its back-off, with and without digital predistortion, measured as TS 38.104 does.",
       [choice("pa", "Amplifier", "28GHz-CMOS", {"2.1GHz-GaN": "GaN, 2.1 GHz", "28GHz-CMOS": "CMOS, 28 GHz", "28GHz-GaN": "GaN, 28 GHz"}),
        choice("scheme", "Modulation", "64qam", {"qpsk": "QPSK", "16qam": "16QAM", "64qam": "64QAM", "256qam": "256QAM"}),
        numbers("back", "Back-off", "2:1:14", 0, 30, "dB"), SEED])
def amplifier(p, ctx):
    jobs = [(p["pa"], b, d, p["scheme"], p["seed"]) for d in (False, True) for b in p["back"]]
    res = ctx.map(_amplifier, jobs, text="Measuring")
    n = len(p["back"])
    lim_a, lim_e = res[0][2], res[0][3]
    part = lambda d, i: [r[i] for r in res[d * n:(d + 1) * n]]                          # noqa: E731
    ok = [b for b, e, a in zip(p["back"], part(1, 0), part(1, 1)) if e <= lim_e and a >= lim_a]
    j = n // 2
    return dict(kpis=[("Back-off that meets both limits, with predistortion", f"{fmt(min(ok))} dB" if ok else "None of these")],
                charts=[lines("Error vector magnitude", "Back-off (dB)", "EVM (%)", [("Amplifier alone", p["back"], part(0, 0)), ("With predistortion", p["back"], part(1, 0)), ("Limit", p["back"], [lim_e] * n, "dash")]),
                        lines("Leakage into the next channel", "Back-off (dB)", "ACLR (dB)", [("Amplifier alone", p["back"], part(0, 1)), ("With predistortion", p["back"], part(1, 1)), ("Limit", p["back"], [lim_a] * n, "dash")]),
                        lines(f"Spectrum at {p['back'][j]:g} dB back-off", "Frequency (MHz)", "dB", [("Amplifier alone", res[j][4], res[j][5]), ("With predistortion", res[n + j][4], res[n + j][5])])])


# --------------------------------------------------------------------------- #
TRACK = {"none": "No tracking", "ptrs": "PT-RS", "cfo+ptrs": "Frequency offset and PT-RS"}


def _impaired(job):
    from propagon.link import impairments as I
    p, mode, snr = job
    car = L.Carrier(n_rb=66, scs_khz=p["scs"])
    pdsch = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=0), ptrs=L.PTRSConfig(time_density=1, frequency_density=2))
    kw = {}
    if mode != "ideal":
        kw = dict(phase_tracking=mode, impairments=L.Impairments(
            fc=p["fc"] * 1e9, tx_phase_noise=p["pn"], rx_phase_noise=p["pn"], pa=I.PowerAmplifier("28GHz-CMOS", backoff_db=p["back"], dpd=True),
            rx_iq=(0.5, 3.0), iq_compensation=True, adc_bits=p["adc"], frequency_error_ppm=p["ppm"]))
    return float(L.run_coded(car, p["mcs"], "qam64", [snr], n_blocks=p["blocks"], pdsch=pdsch, estimator="ls", rng=p["seed"], **kw).bler[0])


@study("link", "impairments", "Hardware impairments",
       "A coded millimetre-wave link with phase noise, power amplifier, IQ imbalance, converter and frequency error, and what tracking recovers.",
       [number("fc", "Carrier frequency", 28, 6, 140, "GHz"), choice("scs", "Subcarrier spacing", 120, {60: "60 kHz", 120: "120 kHz"}),
        choice("pn", "Oscillators", "38.803-ex2", {"38.803-ex1": "TR 38.803, example 1", "38.803-ex2": "TR 38.803, example 2", "38.808-set2": "TR 38.808, set 2"}),
        number("back", "Amplifier back-off", 12, 0, 30, "dB"), whole("adc", "Converter bits", 8, 1, 16), number("ppm", "Frequency error", 0.1, 0, 5, "ppm"),
        whole("mcs", "MCS index", 24, 0, 28), numbers("snr", "SNR", "12:2:30", -10, 60, "dB"), whole("blocks", "Blocks per point", 40, 5, 1000000), SEED])
def impaired(p, ctx):
    modes = {"ideal": "Ideal hardware", **TRACK}
    jobs = [(p, m, s) for m in modes for s in p["snr"]]
    res = np.array(ctx.map(_impaired, jobs, text="Simulating transport blocks", weight=lambda j: 1 if j[1] == "ideal" else 3)).reshape(len(modes), -1)
    return dict(charts=[lines("Block error rate", "SNR (dB)", "Block error rate", [(v, p["snr"], b, "dash" if k == "ideal" else "line") for (k, v), b in zip(modes.items(), res)], log=True, ylim=[0.5 / p["blocks"], 1])],
                tables=[table("SNR at 10 % block errors", ["Receiver", "SNR (dB)"], [[v, _reach(p["snr"], b)] for v, b in zip(modes.values(), res)])])


# --------------------------------------------------------------------------- #
WAVES = {"ofdm": "OFDM", "dfts-ofdm": "DFT-s-OFDM", "otfs": "OTFS", "afdm": "AFDM", "ocdm": "OCDM"}


def _wave(job):
    from propagon.link import waveforms as W
    p, kind, seed = job
    m, n, scs = 32, 8, p["scs"] * 1e3
    ch = W.tdl_channel(p["channel"].split("-")[1], p["ds"] * 1e-9, p["fc"] * 1e9, p["speed"] / 3.6)
    cp = max(1, int(math.ceil(ch.max_delay * m * scs)) + 1) if hasattr(ch, "max_delay") else 4
    w = W.waveform(kind, m, n, scs, min(cp, m // 2), **({"alpha_max": 1, "xi": 1} if kind == "afdm" else {}))
    qm, rate = (float(v) for v in p["mcs"].split(","))
    r = next(iter(W.run_waveforms([w], ch, p["snr"], mcs=(int(qm), rate), n_frames=p["frames"], detector=p["detector"], estimation=p["estimation"], rng=seed).values()))
    lv, cc = W.papr_ccdf(w, {2: "qpsk", 4: "16qam", 6: "64qam"}[int(qm)], 1500, levels_db=np.arange(0, 13, 0.1), rng=1)
    return np.asarray(r.bler), np.asarray(r.throughput), np.asarray(lv), np.asarray(cc), float(r.overhead)


@study("link", "waveforms", "6G waveforms",
       "OFDM against the delay-Doppler and chirp waveforms, coded, at the speed of a train or in low orbit, on frames of 32 subcarriers by 8 symbols.",
       [several("kinds", "Waveforms", ["ofdm", "dfts-ofdm", "otfs", "afdm"], WAVES), choice("channel", "Channel", "TDL-C", TDL),
        number("ds", "Delay spread", 300, 1, 3000, "ns"), number("speed", "Speed", 500, 0, 5000, "km/h"), number("fc", "Carrier frequency", 4, 0.4, 300, "GHz"),
        number("scs", "Subcarrier spacing", 15, 15, 960, "kHz"), choice("mcs", "Modulation and code rate", "4,0.75", {"2,0.5": "QPSK 1/2", "4,0.5": "16QAM 1/2", "4,0.75": "16QAM 3/4", "6,0.75": "64QAM 3/4"}),
        choice("detector", "Receiver", "auto", {"auto": "The usual one for each", "lmmse": "LMMSE for all"}),
        choice("estimation", "Channel knowledge", "perfect", {"perfect": "Perfect", "pilots": "From each waveform's pilots"}),
        numbers("snr", "SNR", "8:2:28", -10, 60, "dB"), whole("frames", "Frames per point", 100, 10, 1000000), SEED])
def waveforms(p, ctx):
    split = max(1, min(p["frames"] // 25, 64))
    q = dict(p, frames=max(1, p["frames"] // split))
    jobs = [(q, k, [p["seed"], j]) for k in p["kinds"] for j in range(split)]
    res = ctx.map(_wave, jobs, text="Sending frames")
    b, t, s = [], [], []
    for i, k in enumerate(p["kinds"]):
        part = res[i * split:(i + 1) * split]
        bl = np.mean([r[0] for r in part], axis=0)
        b.append((WAVES[k], p["snr"], bl))
        t.append((WAVES[k], p["snr"], np.mean([r[1] for r in part], axis=0)))
        s.append((WAVES[k], part[0][2], np.where(part[0][3] > 5e-4, part[0][3], np.nan)))
    return dict(charts=[lines("Block error rate", "SNR (dB)", "Block error rate", b, log=True, ylim=[0.5 / p["frames"], 1]), lines("Throughput", "SNR (dB)", "bit/s/Hz", t),
                        lines("Peak power", "Peak over mean power (dB)", "Share of frames above", s, log=True)],
                kpis=[(f"{WAVES[k]} overhead", f"{100 * res[i * split][4]:.0f} %") for i, k in enumerate(p["kinds"])])


# --------------------------------------------------------------------------- #
@study("link", "sensing", "Sensing with the signal",
       "The communication signal as a radar: the range and velocity of three targets from the echoes of one data frame.",
       [choice("kind", "Waveform", "ofdm", {k: v for k, v in WAVES.items() if k != "ocdm"}), choice("scheme", "Modulation", "16qam", {"qpsk": "QPSK", "16qam": "16QAM", "256qam": "256QAM"}),
        choice("processing", "Processing", "matched", {"matched": "Matched filter", "cyclic": "Cyclic correlation", "reciprocal": "Reciprocal filter"}),
        number("fc", "Carrier frequency", 28, 1, 300, "GHz"), choice("scs", "Subcarrier spacing", 120, {30: "30 kHz", 60: "60 kHz", 120: "120 kHz", 240: "240 kHz"}),
        choice("m", "Subcarriers", 256, [64, 128, 256, 512]), choice("n", "Symbols", 32, [8, 16, 32, 64]), choice("rx", "Receive antennas", 4, [1, 2, 4, 8, 16]),
        number("snr", "Echo SNR per sample, first target", -8, -40, 20, "dB"), SEED])
def sensing(p, ctx):
    from propagon.link import sensing as S, waveforms as W
    fc, g = p["fc"] * 1e9, np.random.default_rng(p["seed"])
    w = W.waveform(p["kind"], p["m"], p["n"], p["scs"] * 1e3)
    targets = [S.RadarTarget(42.0, -15.0, 20.0, p["snr"]), S.RadarTarget(70.0, 8.0, -10.0, p["snr"] - 6), S.RadarTarget(120.0, 30.0, 35.0, p["snr"] - 8)]
    s = w.modulate(S.random_symbols(p["scheme"], w.n, g))
    y = S.radar_echo(w, s, S.radar_paths(targets, fc, n_rx=p["rx"], rng=g), 1.0, rng=g)
    ctx.progress(0.3, "Processing the echo")
    rd = S.range_doppler(w, s, y, p["processing"], 1.0, fc=fc, max_range=200.0)
    ctx.progress(0.6, "Finding targets")
    est = S.estimate_targets(w, s, y, rd, S.detect_targets(rd, 1e-6), fc, 1.0, p_fa=1e-6)
    v = -rd.doppler * 299792458.0 / (2 * fc)
    o = np.argsort(v)
    res = S.sensing_resolution(w, fc)
    rows = [["Target", t.range, t.velocity, t.angle] for t in targets] + [["Found", e.range, e.velocity, e.angle if p["rx"] > 1 else np.nan] for e in sorted(est, key=lambda e: e.range)]
    return dict(kpis=[("Targets found", f"{len(est)} of 3"), ("Range resolution", f"{fmt(res['range_resolution'])} m"), ("Velocity resolution", f"{fmt(res['velocity_resolution'])} m/s"), ("Unambiguous velocity", f"±{fmt(res['max_velocity'])} m/s")],
                charts=[heat("Echo power over the noise", "Velocity (m/s)", "Range (m)", np.maximum(rd.snr_db.T[:, o], -5), v[o], rd.range, "dB", [("Targets", [t.velocity for t in targets], [t.range for t in targets])], equal=False)],
                tables=[table("Targets", ["", "Range (m)", "Velocity (m/s)", "Angle (degrees)"], rows)])


# --------------------------------------------------------------------------- #
RECEIVERS = {"perfect": "Perfect channel", "lmmse": "LMMSE", "ls": "Least squares", "neural": "Neural receiver"}


def _neural(job):
    from propagon.link import neural as N
    p, x, seed = job
    pdsch = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=p["dmrs"]))
    speed, snr = (x, p["snr"]) if p["axis"] == "speed" else (p["speed"], x)
    r = N.evaluate_receivers(N.load_receiver(p["scheme"]), pdsch=pdsch, n=16, model=p["model"], delay_spread=p["ds"] * 1e-9, speed=speed / 3.6, snr_db=snr, rng=seed)
    return [float(r[k]["bmd_rate"]) for k in RECEIVERS]


@study("link", "neural", "Neural receiver",
       "A trained network in place of channel estimation and detection, against the classical receivers.",
       [choice("scheme", "Modulation", "16qam", {"qpsk": "QPSK", "16qam": "16QAM", "64qam": "64QAM"}), choice("axis", "Sweep", "speed", {"speed": "Speed", "snr": "SNR"}),
        numbers("speeds", "Speeds", "3, 30, 60, 120, 250, 350, 500", 0, 1000, "km/h", when={"axis": ["speed"]}), number("snr", "SNR", 15, -10, 40, "dB", when={"axis": ["speed"]}),
        numbers("snrs", "SNR values", "0:3:24", -10, 40, "dB", when={"axis": ["snr"]}), number("speed", "Speed", 120, 0, 1000, "km/h", when={"axis": ["snr"]}),
        choice("model", "Channel", "A", {m: f"TDL-{m}" for m in "ABCDE"}), number("ds", "Delay spread", 100, 1, 2000, "ns"), choice("dmrs", "Extra DM-RS positions", 0, [0, 1]),
        whole("slots", "Slots per point", 48, 16, 1000000), SEED])
def neural(p, ctx):
    xs, parts = p["speeds"] if p["axis"] == "speed" else p["snrs"], max(1, p["slots"] // 16)
    res = np.array(ctx.map(_neural, [(p, x, [p["seed"], i, j]) for i, x in enumerate(xs) for j in range(parts)], text="Receiving slots")).reshape(len(xs), parts, -1).mean(1)
    return dict(charts=[lines("Information per coded bit", "Speed (km/h)" if p["axis"] == "speed" else "SNR (dB)", "Achievable rate (bits per coded bit)", [(v, xs, res[:, i], "dash" if k == "perfect" else "line") for i, (k, v) in enumerate(RECEIVERS.items())])],
                notes=["The network was trained on other channels (TDL-B and TDL-C) than TDL-A."] if p["model"] == "A" else [])


# --------------------------------------------------------------------------- #
def _conform(job):
    kind, table_, i, n, seed = job
    if kind == "nr":
        from propagon.link import conformance as V
        d = V.validate(V.pusch_requirements(table_)[i], n_tb=n, rng=seed)
        q = d.requirement
        return [q.label, q.snr_db, d.simulated_snr_db, d.margin_db, bool(d.passed)]
    from propagon.link import ntn
    d = ntn.validate(ntn.pusch_requirements(table_)[i], n_tb=n, rng=seed)
    q = d.requirement
    return [f"{q.n_rx} Rx {q.channel} {q.frc.name}", q.snr_db, d.simulated_snr_db, d.margin_db, bool(d.passed)]


@study("link", "conformance", "3GPP conformance",
       "The receiver against the performance requirements of the standard: the SNR it needs next to the SNR the specification allows.",
       [choice("table", "Requirements", "nr:8.2.1.2-1", {
           "nr:8.2.1.2-1": "TS 38.104, PUSCH 5 MHz, 15 kHz", "nr:8.2.1.2-4": "TS 38.104, PUSCH 10 MHz, 30 kHz", "nr:8.2.1.2-8": "TS 38.104, Table 8.2.1.2-8",
           "nr:8.2.1.2-15": "TS 38.104, Table 8.2.1.2-15", "nr:8.2.1.2-18": "TS 38.104, Table 8.2.1.2-18", "ntn:8.2.1.2-1": "TS 38.108, satellite PUSCH",
           "ntn:8.2.4.2-1": "TS 38.108, satellite repetition", "ntn:8.2.5.2-1": "TS 38.108, satellite DM-RS bundling"}),
        whole("rows", "Most rows to check", 8, 1, 200), whole("blocks", "Blocks per point", 60, 20, 100000), SEED], memory=0.7)
def conformance(p, ctx):
    from propagon.link import conformance as V, ntn
    kind, name = p["table"].split(":")
    req = V.pusch_requirements(name) if kind == "nr" else ntn.pusch_requirements(name)
    if not req:
        raise ValueError(f"no requirements in table {name}")
    idx = [i for i, r in enumerate(req) if not getattr(r, "frc_mismatch", None)][:p["rows"]]
    rows = ctx.map(_conform, [(kind, name, i, p["blocks"], [p["seed"], i]) for i in idx], text="Checking requirements")
    m = [r[3] for r in rows]
    return dict(kpis=[("Requirements met", f"{sum(r[4] for r in rows)} of {len(rows)}"), ("Median margin", f"{fmt(np.nanmedian(m))} dB")],
                charts=[bars("SNR needed", "SNR (dB)", [str(i + 1) for i in range(len(rows))], [("Specification", [r[1] for r in rows]), ("Propagon receiver", [r[2] for r in rows])])],
                tables=[table("Requirements", ["", "Configuration", "Allowed (dB)", "Needed (dB)", "Margin (dB)", "Met"], [[i + 1, *r] for i, r in enumerate(rows)])],
                notes=["Lower is better. 3GPP adds an implementation margin of a few dB to its requirements."])


# --------------------------------------------------------------------------- #
@study("link", "satellite", "Satellite pass",
       "The Doppler shift and delay of a satellite overhead, and what stays after the user compensates for them.",
       [number("alt", "Altitude", 600, 200, 36000, "km"), number("fc", "Carrier frequency", 2, 0.4, 50, "GHz"), number("max_el", "Highest elevation", 90, 15, 90, "°"), number("min_el", "Lowest elevation", 10, 0, 80, "°"),
        numbers("updates", "Time between corrections", "0.01, 0.1, 1", 0.001, 60, "s", most=6), choice("hold", "Between corrections", "zero", {"zero": "Keep the last value", "linear": "Extrapolate"}),
        number("gnss", "Position error of the user", 0, 0, 10000, "m"), number("ppm", "Frequency error of the user", 0, 0, 10, "ppm"), SEED])
def satellite(p, ctx):
    from propagon.link import ntn
    if p["min_el"] >= p["max_el"]:
        raise ValueError("the lowest elevation must be below the highest")
    k = ntn.service_link(p["alt"] * 1e3, p["fc"] * 1e9, max_elevation_deg=p["max_el"], min_elevation_deg=p["min_el"], step_s=max(0.25, p["alt"] / 1200))
    res, rows = [], []
    for u in p["updates"]:
        q = ntn.precompensate(k, update_interval_s=u, hold=p["hold"], gnss_error_m=p["gnss"], frequency_error_ppm=p["ppm"], rng=p["seed"])
        s = q.summary()
        res.append((f"Every {u:g} s", k.times, np.abs(q.residual_cfo_hz)))
        rows.append([f"Every {u:g} s", s["max_abs_cfo_hz"], s["rms_cfo_hz"], s["max_abs_timing_us"]])
    h = {n: ntn.harq_round_trip(p["alt"] * 1e3, max(p["min_el"], 10.0), payload=n) for n in ("regenerative", "transparent")}
    t = k.times
    return dict(kpis=[("Time in view", f"{(t[-1] - t[0]) / 60:.1f} min"), ("Largest Doppler shift", f"{np.max(np.abs(k.doppler_hz)) / 1e3:.1f} kHz"), ("Round trip to the satellite", f"{k.rtt_s.min() * 1e3:.2f} to {k.rtt_s.max() * 1e3:.2f} ms"),
                      ("HARQ processes needed", f"{h['regenerative']['processes_needed']} (onboard) or {h['transparent']['processes_needed']} (on the ground)")],
                charts=[lines("Doppler shift", "Time from the closest point (s)", "kHz", [("Uplink carrier", t, k.doppler_hz / 1e3)]), lines("Elevation", "Time from the closest point (s)", "Degrees", [("Satellite", t, k.elevation_deg)]),
                        lines("Frequency error after correction", "Time from the closest point (s)", "Hz", res)],
                tables=[table("What stays", ["Corrections", "Largest frequency error (Hz)", "Typical frequency error (Hz)", "Largest timing error (µs)"], rows)])


# --------------------------------------------------------------------------- #
@study("link", "ris", "Reconfigurable surface",
       "A base station, a user behind an obstacle and a reflecting surface: the gain of its settings and how training finds them.",
       [numbers("sizes", "Cells per side", "8, 16, 32, 48, 64", 2, 128, most=10), number("fc", "Carrier frequency", 28, 1, 150, "GHz"), number("loss", "Loss of the direct path", 30, 0, 100, "dB"),
        number("pilot", "Pilot SNR", 0, -40, 40, "dB"), choice("group", "Cells trained together", 4, {1: "1 by 1", 2: "2 by 2", 4: "4 by 4", 8: "8 by 8"}), SEED])
def ris(p, ctx):
    from propagon.link import ris as R
    from propagon.ris import RIS
    car, tx, rx = L.Carrier(n_rb=24, scs_khz=120), np.array([30.0, -20.0, 10.0]), np.array([5.0, 4.0, 1.5])
    out = {k: [] for k in ("Ideal phases", "2-bit phases", "1-bit phases", "Trained", "No surface")}
    pilots = []
    sizes = sorted({int(round(s)) for s in p["sizes"]})
    for i, n in enumerate(sizes):
        ctx.progress(i / len(sizes), f"{n} by {n} cells")
        rc = R.ris_channel(RIS(position=[0, 0, 3.0], rows=n, cols=n, fc=p["fc"] * 1e9), tx, rx, car, direct="los", direct_loss_db=p["loss"], n_rx=2, scale=1.0)
        v = R.configure(rc)
        ref = float(rc.gain_db(np.zeros(rc.n_cells)))
        g = (p["group"],) * 2 if n % p["group"] == 0 else (1, 1)
        ideal = R.ris_channel(RIS(position=[0, 0, 3.0], rows=n, cols=n, fc=p["fc"] * 1e9), tx, rx, car, direct="los", direct_loss_db=p["loss"], n_rx=2)
        e = R.estimate_cascaded(ideal, p["pilot"], kind="dft", group=g, rng=p["seed"])
        pilots.append(int(e.n_symbols))
        for k, x in zip(out, (v, R.configure(rc, bits=2), R.configure(rc, bits=1), e.configure(), None)):
            out[k].append(ref if x is None else float(rc.gain_db(x)))
    return dict(kpis=[("Gain of the largest surface", f"{fmt(out['Ideal phases'][-1] - out['No surface'][-1])} dB")],
                charts=[lines("Path gain", "Cells per side", "dB", [(k, sizes, v, "dash" if k == "No surface" else "line") for k, v in out.items()])],
                tables=[table("Path gain (dB)", ["Cells", *out, "Pilot symbols"], [[f"{n} by {n}", *(v[i] for v in out.values()), pilots[i]] for i, n in enumerate(sizes)])])


# --------------------------------------------------------------------------- #
def _noma(job):
    from propagon.link import noma
    p, sf, users, seed = job
    r = noma.run_uplink_noma(users, p["tbs"], p["snr"], "none" if sf == 1 else "chirp", sf, n_rx=p["rx"], receiver=p["receiver"], n_slots=p["slots"], rng=seed)
    return np.asarray(r.bler), float(r.code_rate)


@study("link", "noma", "Many users on the same resources",
       "Grant-free uplink of TR 38.812: users superposed on six resource blocks, separated by spreading and interference cancellation.",
       [numbers("users", "Users", "4, 8, 12", 1, 24, most=6), numbers("sf", "Spreading factors", "1, 4", 1, 8, most=4), choice("tbs", "Block size", 160, {80: "80 bits", 160: "160 bits", 320: "320 bits", 480: "480 bits"}),
        choice("rx", "Receive antennas", 2, [2, 4]), choice("receiver", "Receiver", "mmse-ic", {"mmse-ic": "MMSE with cancellation", "mmse": "MMSE only"}), numbers("snr", "SNR", "-10:1:2", -30, 40, "dB"), whole("slots", "Slots per point", 30, 10, 1000000), SEED])
def noma(p, ctx):
    pairs = [(int(s), int(u)) for u in p["users"] for s in p["sf"]]
    split = max(1, min(32, p["slots"] // 30))
    q = dict(p, slots=max(1, p["slots"] // split))
    res = ctx.map(_noma, [(q, s, u, [p["seed"], j]) for s, u in pairs for j in range(split)], text="Decoding users", weight=lambda j: j[2])
    ser, rows = [], []
    for i, (s, u) in enumerate(pairs):
        b = np.mean([r[0] for r in res[i * split:(i + 1) * split]], axis=0)
        ser.append((f"{u} users, spreading {s}", p["snr"], b))
        rows.append([u, s, res[i * split][1], _reach(p["snr"], b)])
    return dict(charts=[lines("Block error rate", "SNR (dB)", "Block error rate", ser, log=True)], tables=[table("SNR at 10 % block errors", ["Users", "Spreading", "Code rate", "SNR (dB)"], rows)])


# --------------------------------------------------------------------------- #
FILTERED = {"cp-ofdm": "OFDM", "wola": "Windowed OFDM", "ufmc": "UFMC", "f-ofdm": "Filtered OFDM", "fbmc-phydyas": "FBMC"}


def _filtered(job):
    from propagon.link import multicarrier as M
    kind, guards, scs2 = job
    w = M.multicarrier(kind, 24, 14, 15e3, 128)
    q = scs2 // 15
    inter = [float(_db(M.neighbour_interference(M.multicarrier(kind, 24, 14, 15e3, 128, first=-25 - int(g)), M.multicarrier(kind, 24 // q, 14, 15e3 * q, 128 // q, first=0), 37).mean())) for g in guards]
    return inter, float(w.efficiency), float(M.leakage(w, 1)), float(M.guard_band(w)) / 1e3


@study("link", "filtered", "Neighbours without synchronization",
       "How much two users side by side disturb each other when their clocks or subcarrier spacings differ, for filtered waveforms.",
       [several("kinds", "Waveforms", list(FILTERED), FILTERED), choice("scs2", "Neighbour's subcarrier spacing", 30, {15: "15 kHz", 30: "30 kHz", 60: "60 kHz"}), numbers("guards", "Guard band in subcarriers", "0:1:10", 0, 40)])
def filtered(p, ctx):
    res = ctx.map(_filtered, [(k, p["guards"], p["scs2"]) for k in p["kinds"]], text="Computing interference")
    return dict(charts=[lines("Interference from the neighbour", "Guard band (kHz)", "dB", [(FILTERED[k], 15 * np.asarray(p["guards"]), r[0]) for k, r in zip(p["kinds"], res)])],
                tables=[table("Waveforms", ["Waveform", "Efficiency", "Leakage one subcarrier away (dB)", "Guard band for -45 dB (kHz)"], [[FILTERED[k], *r[1:]] for k, r in zip(p["kinds"], res)])])
