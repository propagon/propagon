"""IMT-2030 requirements that are simulated (Report ITU-R M.2577-0 clause 7.1).

The functions build the test environments of M.2577-0 Table 5 from
:func:`propagon.imt2030.configuration`, simulate them and return ``{requirement
id: dict(value, how, inputs, samples, interval)}`` for
:class:`~propagon.imt2030.Evaluation`:

* :func:`spectral_efficiency`: average and 5th percentile spectral efficiency,
  downlink with the multi-user MIMO simulator of
  :mod:`propagon.system.imt2020_se`, uplink with
  :class:`~propagon.imt2030.UplinkMIMO`;
* :func:`uplink_sinr`: the distribution of the uplink SINR per receive chain,
  the input of the link-level steps;
* :func:`mobility`: median SINR, then the coded link (LDPC, estimated channel,
  HARQ) at the speed of the mobility class;
* :func:`reliability`: 5th percentile SINR, then the error rate of a 32-byte
  packet within 1 ms over many fading states;
* :func:`connection_density`: both methods of clause 7.1.3;
* :func:`composite`: immersive video traffic in both directions, share of
  satisfied users;
* :func:`energy_loaded`: network and device energy at light load;
* :func:`positioning`: round-trip times to the base stations with the
  absolute time of arrival of Table A-18;
* :func:`sensing_uma`: monostatic sensing of small drones.

``interval`` is a 95 % confidence interval: over the drops when there are at
least three, else a bootstrap over users or cells."""
from __future__ import annotations

import math
import time

import numpy as np

from .candidate import Candidate, nr_reference
from .spec import configuration
from .uplink import UplinkMIMO

__all__ = ["ANTENNAS", "case", "interval", "spectral_efficiency", "uplink_sinr", "mobility", "reliability",
           "connection_density", "composite", "energy_loaded", "positioning", "sensing_uma"]

#: Reference antennas per test configuration: base station ``bs`` (M, N, P)
#: elements in ``txru`` (vertical, horizontal) sub-arrays per polarization,
#: ``spacing`` (horizontal, vertical) in wavelengths, ``tilt`` (zenith
#: degrees); phone ``ue`` (M, N, P). They stay within the limits of M.2577-0
#: Table 5 (:func:`case` checks that).
ANTENNAS = {
    "InH-IC/A": dict(bs=(4, 8, 2), txru=(4, 8), spacing=(0.5, 0.5), tilt=90.0, ue=(1, 2, 2)),
    "InH-IC/B": dict(bs=(4, 8, 2), txru=(4, 8), spacing=(0.5, 0.5), tilt=90.0, ue=(1, 2, 2)),
    "DU-IC/A": dict(bs=(16, 8, 2), txru=(4, 8), spacing=(0.5, 0.8), tilt=105.0, ue=(1, 2, 2)),
    "DU-IC/B": dict(bs=(16, 8, 2), txru=(8, 8), spacing=(0.5, 0.8), tilt=105.0, ue=(1, 2, 2)),
    "RU-IC/A": dict(bs=(8, 4, 2), txru=(1, 4), spacing=(0.5, 0.8), tilt=100.0, ue=(1, 1, 2)),
    "RU-IC/B": dict(bs=(16, 8, 2), txru=(4, 8), spacing=(0.5, 0.8), tilt=100.0, ue=(1, 2, 2)),
    "RU-IC/C": dict(bs=(16, 8, 2), txru=(8, 8), spacing=(0.5, 0.8), tilt=100.0, ue=(1, 2, 2)),
    "RU-IC/D": dict(bs=(8, 4, 2), txru=(1, 4), spacing=(0.5, 0.8), tilt=96.0, ue=(1, 1, 2)),
    "UMa-MC/A": dict(bs=(8, 4, 2), txru=(1, 4), spacing=(0.5, 0.8), tilt=99.0, ue=(1, 1, 1)),
    "UMa-MC/B": dict(bs=(8, 4, 2), txru=(1, 4), spacing=(0.5, 0.8), tilt=93.0, ue=(1, 1, 1)),
    "InF-HRLLC/A": dict(bs=(4, 4, 2), txru=(4, 4), spacing=(0.5, 0.5), tilt=90.0, ue=(1, 2, 2)),
    "InF-HRLLC/B": dict(bs=(4, 8, 2), txru=(4, 8), spacing=(0.5, 0.5), tilt=90.0, ue=(1, 2, 2)),
}

_BASE = {"InH-IC": "InH-A-12", "DU-IC": "DenseUrban-A", "RU-IC": "Rural-B", "UMa-MC": "UMa-mMTC-A",
         "InF-HRLLC": "InH-A-12"}
_CHANNEL = {"RU-IC/D": "RMa-LMLC"}
# transmit power control of the uplink: P0 per 15 kHz resource block (dBm) and alpha (evaluator's choice)
_POWER = {"InH-IC": (-60.0, 0.6), "DU-IC": (-80.0, 0.8), "RU-IC": (-80.0, 0.8), "UMa-MC": (-90.0, 0.8),
          "InF-HRLLC": (-60.0, 0.6)}
HALL = (300.0, 150.0, 10.0)                                          # M.2577-0 clause 8.3.5
MARGIN = 0.06            # uplink resources for control channels and sounding (share of the uplink slots)


# --------------------------------------------------------------------------- #
# test environments
# --------------------------------------------------------------------------- #

def case(environment: str, config: str = "A", candidate: Candidate | None = None, speed_kmh: float | None = None) -> dict:
    """The simulation case of a test configuration: layout, carrier, powers,
    noise figures, user drop and speeds of M.2577-0 Table 5 with the
    candidate's antennas (or :data:`ANTENNAS`). ``speed_kmh`` moves every
    user at that speed (mobility evaluation)."""
    from ..system.imt2020 import CASES
    q = configuration(environment, config)
    name = f"{environment}/{config}"
    ant = dict(ANTENNAS.get(name, {}))
    ant.update((candidate or nr_reference()).antennas.get(name, {}))
    if not ant:
        raise ValueError(f"no reference antennas for {name}: this configuration is not bundled, describe the "
                         "antennas in the candidate")
    for k, most, what in ((ant["bs"], q["bs_elements_max"], "base station"), (ant["ue"], q["ue_tx_max"], "phone")):
        if math.prod(k) > most:
            raise ValueError(f"{name}: {math.prod(k)} {what} antenna elements, at most {most} are allowed")
    c = dict(CASES[_BASE[environment]])
    c.update(name=name, fc=q["fc"], h_bs=q["h_bs"], isd=q["isd"], bs_nf=q["bs_nf"], ue_nf=q["ue_nf"],
             beams=None, bandwidth=20e6 if "20" in q["power_dbm"] else 10e6,
             power_dbm=q["power_dbm"].get("20", q["power_dbm"].get("10")), p_max_dbm=q["ue_power_dbm"],
             **{k: ant[k] for k in ("bs", "txru", "spacing", "tilt", "ue")})
    if name in _CHANNEL:
        c["scenario"] = _CHANNEL[name]
    d = dict(c["drop"], h_ut=q["h_ue"])
    if environment not in ("InH-IC", "InF-HRLLC"):
        out = q["outdoor"] + q["in_car"]
        d.update(indoor=q["indoor"], in_car=q["in_car"] / out if out else 0.0, high_loss=q["high_loss"],
                 floors=tuple(q["floors"]))
    d["speed_kmh"] = (float(speed_kmh),) * 3 if speed_kmh else tuple(q["speed_kmh"])
    c["drop"] = d
    c["environment"], c["config"] = environment, config
    if environment == "InF-HRLLC":
        c["scenario"] = "InF-SH-300x150"
    return c


def _network(c: dict):
    from ..system.imt2020 import _port0_array, network_imt2020
    if c["environment"] != "InF-HRLLC":
        return network_imt2020(c)
    from ..system.network import DropRule, Network
    net = Network.indoor(HALL[0], HALL[1], c["isd"], n_x=6, n_y=3, h_bs=c["h_bs"], sectors=1, scenario=c["scenario"],
                         fc=c["fc"], bandwidth=c["bandwidth"], power_dbm=c["power_dbm"], antenna=_port0_array(c),
                         ue_rule=DropRule(**c["drop"]))
    for cell in net.cells:
        cell.downtilt, cell.noise_figure_db = c["downtilt"], c["bs_nf"]
    net.ue_noise_figure_db, net.ue_antenna_gain_db = c["ue_nf"], 0.0
    return net


def _drops(c: dict, drops: int, per_trxp: int, seed: int):
    """Link budgets of independent user drops."""
    from ..system.budget import link_budget
    net = _network(c)
    for j in range(int(drops)):
        rng = np.random.default_rng([int(seed), j])
        yield link_budget(net, net.drop_ues(per_trxp, rng=rng), association="coupling", rng=rng)


def interval(samples, statistic=np.mean, seed: int = 0, level: float = 0.95, draws: int = 400) -> list:
    """Bootstrap confidence interval of ``statistic`` over ``samples``."""
    x = np.asarray(samples, float)
    if x.size < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    v = np.array([statistic(x[rng.integers(0, x.size, x.size)]) for _ in range(draws)])
    a = 50.0 * (1.0 - level)
    return [float(np.percentile(v, a)), float(np.percentile(v, 100 - a))]


def _p5(x):
    return float(np.percentile(x, 5))


# --------------------------------------------------------------------------- #
# spectral efficiency
# --------------------------------------------------------------------------- #

def uplink_factor(dmrs_re_per_prb: float, frame: str = "DDDSU", special=(10, 2, 2), n_prb: int = 51,
                  scs: float = 30e3, bandwidth: float = 20e6, margin: float = MARGIN) -> float:
    """Spectral efficiency per bit and data resource element of the uplink
    slots: demodulation reference signals, ``margin`` for control channels
    and sounding, the unused uplink symbols and half the guard symbols of the
    S slots, guard band and cyclic prefix. The effective bandwidth is that of
    the uplink symbols, as in 3GPP TR 37.910."""
    f = frame.upper()
    used = 14 * f.count("U")
    if not used:
        raise ValueError("the frame has no uplink slot")
    span = used + f.count("S") * (special[2] + special[1] / 2)
    return used / span * (168 - dmrs_re_per_prb) / 168 * (1 - margin) * n_prb * 12 * scs / bandwidth * 14 / 15


def _uplink(c, lb, seed, **kw):
    from ..system.imt2020 import bs_array_imt2020, ue_array_imt2020
    p0, alpha = _POWER[c["environment"]]
    args = dict(p0_dbm=p0, alpha=alpha, p_max_dbm=c["p_max_dbm"], max_rank=min(2, math.prod(c["ue"])))
    args.update(kw)
    return UplinkMIMO(lb, bs_antenna=bs_array_imt2020(c)[0], ue_antenna=ue_array_imt2020(c), seed=seed, **args).run()


def spectral_efficiency(environment: str = "DU-IC", config: str = "A", direction: str = "DL",
                        candidate: Candidate | None = None, drops: int = 1, seed: int = 0, slots: int | None = None,
                        ues_per_trxp: int = 10, **kw) -> dict:
    """Average and 5th percentile user spectral efficiency (clauses 7.1.1 and
    7.1.2), both from the same runs with full buffers and 10 users per TRxP
    over 20 MHz. ``slots``: counted slots per drop (default 300 in the
    downlink, 40 uplink slots). Other keywords go to
    :func:`propagon.system.evaluate_se` or :class:`UplinkMIMO`."""
    cand = candidate or nr_reference()
    c = case(environment, config, cand)
    t0 = time.time()
    if direction == "DL":
        from ..system.imt2020_se import evaluate_se
        s = dict(bandwidth=20e6, n_prb=51, scs=30e3, frame=cand.frame, special=cand.special,
                 calibration=_BASE[environment], power_dbm=c["power_dbm"], bs=c["bs"], spacing=c["spacing"],
                 txru=c["txru"], tilt=c["tilt"], ue=c["ue"], speed_kmh=c["drop"]["speed_kmh"], name=c["name"],
                 fc=c["fc"], h_bs=c["h_bs"], bs_nf=c["bs_nf"], ue_nf=c["ue_nf"],
                 max_layers=min(16, 2 * math.prod(c["txru"])), su_max_rank=min(4, math.prod(c["ue"])),
                 drop={k: v for k, v in c["drop"].items() if k != "speed_kmh"})
        if environment != "InH-IC":
            s["isd"] = c["isd"]
        if environment == "RU-IC" and config == "D":
            s["scenario"] = c["scenario"]
        r = evaluate_se(s, drops=drops, n_slots=slots or 300, seed=seed, ues_per_trxp=ues_per_trxp, release=19, **kw)
        per_drop, user = r.cell_se, r.user_se
        cells = None
        inputs = dict(overhead=r.overhead, mean_layers=r.info["mean_layers"], initial_bler=r.info["initial_bler"])
        how = "System simulation, downlink multi-user MIMO with channel sounding"
    elif direction == "UL":
        per_drop, user, cells, runs = [], [], [], []
        mu = dict(max_layers=min(12, 2 * math.prod(c["txru"])), snapshots=2, slots=(slots or 40) // 2, warmup=30)
        mu.update(kw)
        for j, lb in enumerate(_drops(c, drops, ues_per_trxp, seed)):
            u = _uplink(c, lb, seed + 1000 + j, **mu)
            f = uplink_factor(u.dmrs_re_per_prb, cand.frame, cand.special)
            per_drop.append(float(u.cell_bits.mean() * f))
            cells.append(u.cell_bits * f)
            user.append(u.user_bits * f)
            runs.append(u)
        user, cells, per_drop = np.concatenate(user), np.concatenate(cells), np.array(per_drop)
        inputs = dict(overhead=1 - f / (51 * 12 * 30e3 / 20e6 * 14 / 15), mean_layers=float(np.mean([u.mean_layers for u in runs])),
                      initial_bler=float(np.mean([u.bler for u in runs])),
                      interference_over_noise_db=float(np.mean([u.iot_db for u in runs])))
        how = "System simulation, uplink multi-user MIMO with power control and interference rejection"
    else:
        raise ValueError("direction must be 'DL' or 'UL'")
    inputs.update(configuration=c["name"], fc_ghz=c["fc"] / 1e9, receive_chains=2 * math.prod(c["txru"]), drops=int(drops),
                  users=int(user.size), seconds=round(time.time() - t0, 1), seed=int(seed))
    over = per_drop if len(per_drop) > 2 or cells is None else cells
    env = "RU-IC-D" if (environment, config) == ("RU-IC", "D") else environment
    return {f"average_se/{env}/{direction}": dict(value=float(np.mean(per_drop)), how=how, inputs=inputs,
                                                 interval=interval(over), samples=np.asarray(over).tolist()),
            f"p5_se/{env}/{direction}": dict(value=_p5(user), how=how, inputs=inputs, interval=interval(user, _p5),
                                            samples=np.sort(user).tolist())}


# --------------------------------------------------------------------------- #
# SINR distribution and link-level steps
# --------------------------------------------------------------------------- #

def uplink_sinr(environment: str, config: str = "A", candidate: Candidate | None = None, drops: int = 1,
                seed: int = 0, speed_kmh: float | None = None, **kw) -> dict:
    """Full-buffer uplink simulation with one user per resource block group:
    ``sinr_db`` (sorted, per receive chain, all users), ``prb`` (mean number
    of resource blocks per user), ``iot_db``, ``chains``."""
    c = case(environment, config, candidate, speed_kmh)
    args = dict(max_users=1, max_layers=1, max_rank=1, snapshots=2, slots=10, warmup=20)
    args.update(kw)
    x, prb, iot = [], [], []
    for j, lb in enumerate(_drops(c, drops, 10, seed)):
        u = _uplink(c, lb, seed + 1000 + j, **args)
        on = u.activity > 0
        x.append(u.sinr_rx_db[on])
        prb.append(u.share[on] * u.info["rbg"] * args.get("prb_per_rbg", 4))
        iot.append(u.iot_db)
    return dict(sinr_db=np.sort(np.concatenate(x)), prb=float(np.mean(np.concatenate(prb))), iot_db=float(np.mean(iot)),
                chains=2 * math.prod(c["txru"]), case=c)


#: distance (m) and antenna heights at which distance dependent parameters are read
CENTRE = {"InH-IC": (10.0, 1.5, 3.0), "DU-IC": (100.0, 1.5, 25.0), "RU-IC": (866.0, 1.5, 35.0),
          "UMa-MC": (250.0, 1.5, 25.0), "InF-HRLLC": (25.0, 1.5, 8.0)}
# M.2577-0 Table 7: CDL-i and CDL-iii (no line of sight), CDL-iv and CDL-v (line of sight) are CDL-A, -C, -D, -E of
# TR 38.901 (propagon.imt2030.compare_channel_tables checks them)
_PROFILE = {"InH-IC": ("A", "D"), "InF-HRLLC": ("A", "D"), "DU-IC": ("C", "E"), "RU-IC": ("C", "E"),
            "UMa-MC": ("C", "E")}


def _median_ds(environment: str, fc: float, los: bool) -> float:
    """Median delay spread (s) of the environment (M.2577-0 Table 7: the
    link-level delay spread is the median of Table A-11), from Propagon's
    TR 38.901 scenario."""
    from ..system.budget import resolve_scenario
    sc = resolve_scenario({"InH-IC": "InH", "DU-IC": "UMa", "RU-IC": "RMa", "UMa-MC": "UMa",
                           "InF-HRLLC": "InF-SH-300x150"}[environment], 19)
    c = CENTRE[environment]
    return 10 ** float(sc.params("LOS" if los else "NLOS", fc, c[0], c[1], c[2]).mu["DS"])


def _link_channel(c: dict, times, speed_kmh: float, los: bool, rng):
    """Clustered delay line of the environment from the phone to the base
    station array."""
    from ..cdl import cdl
    from ..system.imt2020 import bs_array_imt2020, ue_array_imt2020
    env = c["environment"]
    model = cdl(_PROFILE[env][int(los)], delay_spread=_median_ds(env, c["fc"], los))
    arr = bs_array_imt2020(dict(c, tilt=90.0, beams=None))[0]
    return model.channel(c["fc"], ue_array_imt2020(c), arr, tx_speed=speed_kmh / 3.6,
                         tx_direction=(float(rng.uniform(0, 360)), 90.0), times=times, rng=rng)


def mobility(environment: str = "RU-IC", speed_kmh: float = 120.0, config: str = "A",
             candidate: Candidate | None = None, los: bool = False, drops: int = 1, seed: int = 0,
             link_slots: int = 60, link_drops: int = 3, max_rank: int = 2, sinr: dict | None = None) -> dict:
    """Mobility (clause 7.1.4). Step 1 and 2: median uplink SINR of the
    full-buffer simulation at ``speed_kmh`` (or pass ``sinr`` of
    :func:`uplink_sinr`). Step 3: a coded 10 MHz uplink at that SINR over
    ``link_drops`` channels of ``link_slots`` slots, with LDPC, channel
    estimation from the reference signals, link adaptation and up to four
    HARQ transmissions. The value is the data rate over the 10 MHz channel
    (every slot an uplink slot); it counts only if fewer than 1 % of the
    packets stay lost. Phase noise is not modelled (carriers up to 7 GHz)."""
    from ..link.adaptation import run_adaptive
    from ..link.dmrs import DMRSConfig, SharedChannel
    from ..link.numerology import Carrier
    from ..link.precoding import CSIConfig
    x = sinr or uplink_sinr(environment, config, candidate, drops, seed, speed_kmh, max_layers=max_rank,
                            max_rank=max_rank)
    c = x["case"]
    snr = float(np.median(x["sinr_db"]))
    doppler = speed_kmh / 3.6 * c["fc"] / 299792458.0
    carrier = Carrier(scs_khz=30, bandwidth_mhz=10)
    ranks = (max_rank,) if doppler < 500 else (1,)                    # high speed: one layer, dense reference signals
    dmrs = DMRSConfig(additional_position=2 if doppler < 200 else 3)
    tables, slot = ("table1", "table2"), 0.5e-3
    rates, lost, blocks = [], 0.0, 0
    for j in range(int(link_drops)):
        rng = np.random.default_rng([int(seed), 77, j])
        t = np.arange(4 * (link_slots + 20)) * slot / 4
        ch = _link_channel(c, t, speed_kmh, los, rng)
        r = run_adaptive(carrier, ch, snr, link_slots, estimator="lmmse", max_rank=ranks[0], cqi_table=tables[1],
                         pdsch=SharedChannel(ports=tuple(range(ranks[0])), dmrs=dmrs), csi=CSIConfig(codebook="svd"),
                         rng=int(rng.integers(1 << 31)))
        rates.append(r.throughput_mbps / 10.0)
        lost += r.residual_bler * r.n_tb
        blocks += r.n_tb
    per = lost / max(blocks, 1)
    v = float(np.mean(rates))
    inputs = dict(configuration=c["name"], speed_kmh=float(speed_kmh), median_sinr_db=snr, residual_error=per,
                  packets=int(blocks), rate_over_10_mhz=v, line_of_sight=bool(los), doppler_hz=doppler,
                  layers=int(ranks[0]), receive_chains=x["chains"], delay_spread_ns=1e9 * _median_ds(environment, c["fc"], los))
    return {f"mobility/{environment}/UL/{speed_kmh:g}": dict(
        value=v if per < 0.01 else 0.0, how="Uplink system simulation, then the coded link at the median SINR",
        inputs=inputs, samples=rates, interval=interval(rates))}


class _Fading:
    """Post-combining SINR of single-layer uplink packets over random states
    of the environment's clustered delay line."""

    def __init__(self, c, n_prb, los=False, states=200, seed=0, scs=30e3, speed_kmh=3.0, diversity_s=0.0):
        rng = np.random.default_rng([int(seed), 99])
        f = (np.arange(n_prb) - (n_prb - 1) / 2) * 12 * scs
        gain = []
        for _ in range(int(states)):
            ch = _link_channel(c, np.array([0.0, diversity_s]), speed_kmh, los, rng)
            h = np.einsum("trnp,pf->trnf", ch.coeff, np.exp(-2j * np.pi * np.outer(np.asarray(ch.delays).reshape(-1), f))) \
                if np.asarray(ch.delays).ndim == 1 else \
                np.einsum("trnp,tpf->trnf", ch.coeff, np.exp(-2j * np.pi * np.asarray(ch.delays)[..., None] * f))
            gain.append((np.abs(h) ** 2).sum(1).max(1))               # combining over the chains, best phone antenna
        g = np.array(gain)                                            # (states, times, PRB), relative to one chain
        norm = np.array([(np.abs(ch.coeff) ** 2).sum(-1).mean()])     # patterns: mean gain of an antenna pair
        self.gain = g / norm
        self.chains = ch.coeff.shape[1]

    def sinr(self, snr_db, estimation_gain):
        """Linear SINR (states, times, PRB) at ``snr_db`` per chain with the
        noise of a least-squares channel estimate."""
        g = 10 ** (snr_db / 10)
        s = g * self.gain
        return s / (1.0 + 1.0 / estimation_gain * (1.0 + self.chains / np.maximum(s, 1e-9) / estimation_gain))
