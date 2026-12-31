"""Can a satellite reach an ordinary phone?"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .core import Rows, Setting, bars, fmt, lines, listing, study, table
from .estimate import mean

BOLTZMANN_DB = -228.6                                     # dBW/K/Hz
SPOTS = {"open country": ("rural", None), "city streets": ("urban", None), "inside, plain glass": ("urban", False),
         "inside, coated glass": ("urban", True)}
SATELLITES = ("LEO-600", "LEO-1200", "GEO")


@lru_cache(maxsize=1)
def _curve():
    """Bits per second and hertz against the SNR (dB) with the codes and block errors of 5G NR, one antenna."""
    from ..system.scale import snapshot_throughput
    snr = np.arange(-10.0, 30.01, 0.25)
    n = 25
    r = snapshot_throughput(np.repeat(10 ** (snr[:, None] / 10), n, 1), n_prb=n, slot_s=1e-3)["rate_bps"] / (n * 180e3)
    return snr, np.maximum.accumulate(r)


def efficiency(snr_db, lowest_db):
    """Below the weakest code, the data are repeated: half the SNR gives half the rate, down to ``lowest_db``."""
    snr, eff = _curve()
    k = int(np.argmax(eff > 0.8 * eff[eff > 0][0]))
    e = np.where(snr_db >= snr[k], np.interp(snr_db, snr[k:], eff[k:]), eff[k] * 10 ** ((snr_db - snr[k]) / 10))
    return np.where(snr_db < lowest_db, 0.0, e)


@lru_cache(maxsize=4)
def _interference(satellite, reuse):
    """Signal over the interference of the other beams, over a beam (TR 38.821 calibration cases, handheld in S band)."""
    from ..ntn_calibration import run_ntn_calibration, tables
    case = next(k for k, c in tables()["cases"].items() if c["orbit"] == satellite and c["set"] == "Set 1" and c["terminal"] == "Handheld"
                and c["reuse_option"] == {1: 1, 3: 2}[reuse])
    return run_ntn_calibration(int(case)).sir


def losses(p, spot, elevation, rng):
    """Loss (dB) between satellite and phone without antennas, for users at random places of the kind ``spot``."""
    from ..ntn_calibration import tables
    from ..scenarios.tr38811 import NTN, building_entry_loss_db, slant_range
    env, coated = SPOTS[spot]
    s, fc, n = NTN(env, latitude_deg=p["latitude_deg"]), p["frequency_ghz"], p["users"]
    h = tables()["satellite"]["Set 1"][p["satellite"]]["altitude_km"] * 1e3
    d3 = float(slant_range(elevation, h))
    d2, up = d3 * np.cos(np.deg2rad(elevation)), d3 * np.sin(np.deg2rad(elevation))      # seen from the user, whose sky angle counts
    los = rng.random(n) < float(s.los_probability(d2, 0.0, up))
    out = np.empty(n)
    for state in (True, False):
        pl, sigma = s.pathloss(d2, d3, up, 0.0, fc, state)
        q = los == state
        out[q] = float(pl) + float(sigma) * rng.standard_normal(int(q.sum()))
    if coated is not None:
        out += building_entry_loss_db(fc, elevation, rng.uniform(0.0, 1.0, n), coated)
    return out


def one(job):
    """The rates of users at one kind of place, down and up, in kbit/s."""
    from ..ntn_calibration import tables
    p, spot, elevation, seed = job
    rng = np.random.default_rng(seed)
    t = tables()
    sat, ue = t["satellite"]["Set 1"][p["satellite"]], t["terminal"]["Handheld"]
    loss = losses(p, spot, elevation, rng) + rng.uniform(0.0, 3.0, p["users"]) - p["extra_gain_db"]     # beam edge: 3 dB down
    share = p["bandwidth_mhz"] * 1e6 / p["active_users"]
    noise = BOLTZMANN_DB + 10 * np.log10(ue["antenna_temperature_k"] + 290 * (10 ** (ue["noise_figure_db"] / 10) - 1))   # dBW/Hz
    snr = sat["DL"]["S"]["eirp_dbw_mhz"] - 60.0 - loss + p["phone_gain_dbi"] - noise
    sir = rng.choice(_interference(p["satellite"], p["reuse"]), p["users"])
    snr = -10 * np.log10(10 ** (-snr / 10) + 10 ** (-sir / 10))
    down = share * efficiency(snr, p["lowest_snr_db"])
    c_n0 = p["phone_power_dbm"] - 30.0 + p["phone_gain_dbi"] - loss + sat["UL"]["S"]["g_over_t_dbk"] - BOLTZMANN_DB       # dBHz
    up = np.zeros(p["users"])
    for prb in range(1, max(1, int(share // 180e3)) + 1):    # the phone picks the bandwidth that suits its power
        b = 180e3 * prb
        up = np.maximum(up, b * efficiency(c_n0 - 10 * np.log10(b), p["lowest_snr_db"]))
    return dict(down=down / 1e3, up=up / 1e3, snr=snr)


SERVICES = (dict(name="Messages", down_kbps=1.0, up_kbps=1.0), dict(name="Voice calls", down_kbps=16.0, up_kbps=16.0),
            dict(name="Web pages", down_kbps=500.0, up_kbps=50.0), dict(name="Video", down_kbps=3000.0, up_kbps=50.0))


@study("satellite", "Can a satellite reach an ordinary phone?",
       "Works out the signal between a satellite and phones at random places, outdoors and inside, and which services it carries.",
       [Setting("satellite", "LEO-600", "Satellite of 3GPP TR 38.821 (set 1): low orbit at 600 or 1200 km, or geostationary", options=SATELLITES),
        Setting("elevation_deg", 60.0, "Height of the satellite in the sky", "degrees", 10, 90),
        Setting("frequency_ghz", 2.0, "Carrier frequency", "GHz", 1, 4), Setting("bandwidth_mhz", 5.0, "Bandwidth of a beam, each direction", "MHz", 1, 30),
        Setting("reuse", 3, "Beams that share a frequency: 1 all of them, 3 every third", lo=1, hi=3),
        Setting("active_users", 10, "Users that share a beam at the same moment", lo=1, hi=5000),
        Setting("extra_gain_db", 0.0, "Antenna of the satellite: this much better than in TR 38.821, both ways", "dB", -20, 40),
        Setting("phone_gain_dbi", 0.0, "Gain of the phone antenna. In a hand it is often -5", "dBi", -15, 10), Setting("phone_power_dbm", 23.0, "Transmit power of the phone", "dBm", 0, 33),
        Setting("lowest_snr_db", -10.0, "Weakest signal a phone can still follow, with its data repeated", "dB", -20, 0),
        Setting("latitude_deg", 45.0, "Latitude of the users. Near the equator the ionosphere makes the signal flicker", "degrees", -90, 90),
        Setting("target_share", 90.0, "A service works at a kind of place when at least this share of the users has it", "%", 1, 100),
        Setting("users", 2000, "Random users per kind of place and repeat", lo=100, hi=1000000)],
       [Rows("services", "The services to check, with the rate each needs.", (Setting("name", "Voice calls", "Name in the report"),
             Setting("down_kbps", 16.0, "Rate to the phone", "kbit/s", 0, 1e6), Setting("up_kbps", 16.0, "Rate from the phone", "kbit/s", 0, 1e6)), SERVICES)],
       quick=dict(users=500), repeats=8, memory=0.5, minutes=0.1)
def satellite(p, ctx):
    from .core import SettingError
    if p["reuse"] == 2:
        raise SettingError("reuse must be 1 or 3")
    if p["satellite"] == "GEO" and p["elevation_deg"] > 85:
        raise SettingError("a geostationary satellite is straight above only at the equator. Take an elevation_deg up to 85")
    angles = sorted({10.0, 20.0, 30.0, 45.0, 60.0, 75.0, 90.0, p["elevation_deg"]})
    jobs = [(p, s, a, seed) for s in SPOTS for a in angles for seed in ctx.seeds]
    ctx.processes = 1                                    # quicker than starting other processes
    res = iter(ctx.map(one, jobs, text="Computing links"))
    runs = {(s, a): [next(res) for _ in ctx.seeds] for s in SPOTS for a in angles}

    def has(s, a, v):
        return mean([100 * np.mean((r["down"] >= v["down_kbps"]) & (r["up"] >= v["up_kbps"])) for r in runs[s, a]]).within(0, 100)
    here = {(s, v["name"]): has(s, p["elevation_deg"], v) for s in SPOTS for v in p["services"]}
    works = {s: [v["name"] for v in p["services"] if here[s, v["name"]].value >= p["target_share"]] for s in SPOTS}
    out, ins = list(SPOTS)[:2], list(SPOTS)[2:]
    lower = lambda n: [w[0].lower() + w[1:] for w in n]
    part = [f"in {s} for {listing(lower(works[s]))}" for s in out if works[s]]
    text = ("Outdoors yes, " + " and ".join(part) + "." if len(part) == 2 else f"Only {part[0]}." if part else
            f"No. Not even outdoors does one of the services work for {fmt(p['target_share'])} % of the users.")
    got = [f"{listing(lower(works[s]))} with {s.split(', ')[1]}" for s in ins if works[s]]
    first = p["services"][0]
    if got:
        text += f" Inside buildings, {' and '.join(got)}."
    else:
        text += (f" Inside buildings no: there, {first['name'].lower()} work for {here[ins[0], first['name']].text('%')} of the users with plain glass "
                 f"and {here[ins[1], first['name']].text('%')} with coated glass.")
    text += f" This is with the satellite {fmt(p['elevation_deg'])} degrees high in the sky."
    med = lambda s, k: mean([np.median(r[k]) for r in runs[s, p["elevation_deg"]]]).within(-math.inf if k == "snr" else 0)
    v0 = next((v for v in p["services"] if v["name"] == "Voice calls"), p["services"][0])
    ch = [bars("Who has each service", "Share of users (%)", [v["name"] for v in p["services"]], [(s[0].upper() + s[1:], [here[s, v["name"]] for v in p["services"]]) for s in SPOTS], target=p["target_share"]),
          lines(f"{v0['name']}, while the satellite passes", "Height of the satellite in the sky (degrees)", "Share of users (%)",
                [(s[0].upper() + s[1:], angles, [has(s, a, v0).value for a in angles]) for s in SPOTS], ylim=[0, 100])]
    return dict(answer=text, kpis=[(f"{v0['name']}, {s}", f"{fmt(here[s, v0['name']].value)} % of the users") for s in SPOTS], charts=ch,
                tables=[table("Kinds of places", ["Place", "Median signal over noise (dB)", "Median down (kbit/s)", "Median up (kbit/s)", *(f"{v['name']} (%)" for v in p["services"])],
                              [[s[0].upper() + s[1:], med(s, "snr"), med(s, "down"), med(s, "up"), *(here[s, v["name"]] for v in p["services"])] for s in SPOTS])],
                assumptions=[f"The satellite is the {p['satellite']} of 3GPP TR 38.821, set 1, in the S band" + (f", with {fmt(p['extra_gain_db'])} dB more antenna gain." if p["extra_gain_db"] else ".") +
                             " Satellites in service today can be much stronger or weaker: set extra_gain_db for them.",
                             "How often buildings or trees are in the way, and what that costs, comes from TR 38.811. The loss of walls and windows is that of Recommendation ITU-R P.2109.",
                             f"{p['active_users']} users share a beam of {fmt(p['bandwidth_mhz'])} MHz. A user can be anywhere in the beam, up to the edge where it is 3 dB weaker.",
                             "Rates follow the codes of 5G NR. Weaker signals are repeated until they get through."],
                limits=["Whether a satellite is in the sky at all depends on the number of satellites. One of them passes in a few minutes.",
                        "The phone and the network must know how to handle the shift in frequency and the delay of the satellite. This is taken for granted.",
                        "Users stand still for the moment that is computed. People who walk a few steps often get out of a shadow."],
                data=dict(share=here and {f"{s}: {v}": x for (s, v), x in here.items()}, works=works))
