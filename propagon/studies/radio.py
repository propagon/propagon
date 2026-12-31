"""What several studies share: places, bands and one simulated drop of a network."""
from __future__ import annotations

import math

import numpy as np

from .core import Setting, SettingError

#: Places: site height, scenario, and where the users are (Report ITU-R M.2412: dense urban and rural eMBB).
PLACES = {
    "city": dict(scenario="UMa", h_bs=25.0, name="a city, with sites on roofs at 25 m",
                 rule=dict(indoor=0.8, in_car=1.0, high_loss=0.2, floors=(4, 8), min_distance=10.0)),
    "streets": dict(scenario="UMi", h_bs=10.0, name="city streets, with sites on poles at 10 m",
                    rule=dict(indoor=0.8, in_car=1.0, high_loss=0.2, floors=(4, 8), min_distance=10.0)),
    "countryside": dict(scenario="RMa", h_bs=35.0, name="the countryside, with masts of 35 m",
                        rule=dict(indoor=0.5, in_car=1.0, high_loss=0.0, floors=(1, 1), min_distance=10.0, d_in_max=10.0)),
}
CHANNEL = Setting("channel_model", "", "Channel model: the name of one of your own (docs/own-models.md) or of any scenario. Empty: that of TR 38.901 for the place")
PLACE = Setting("place", "city", "Kind of place", options=tuple(PLACES))
SLOTS = Setting("slots", 120, "Length of one simulation, in slots of 0.125 to 0.5 ms", lo=40, hi=20000)

#: Columns of a band. Defaults are a 3.5 GHz carrier with a 32-port panel.
BAND = (
    Setting("name", "3.5 GHz", "Name in the report"),
    Setting("frequency_ghz", 3.5, "Carrier frequency", "GHz", 0.5, 100),
    Setting("bandwidth_mhz", 100.0, "Bandwidth, of each direction in FDD", "MHz", 5, 400),
    Setting("duplex", "tdd", "fdd: own spectrum for each direction, tdd: slots DDDSU", options=("fdd", "tdd")),
    Setting("power_dbm", 53.0, "Transmit power of a sector over the whole bandwidth", "dBm", 0, 65),
    Setting("rows", 8, "Antenna rows of a panel", lo=1, hi=32),
    Setting("columns", 8, "Antenna columns of a panel", lo=1, hi=32),
    Setting("port_rows", 2, "Groups of rows with their own transceiver", lo=1, hi=32),
    Setting("port_columns", 8, "Groups of columns with their own transceiver", lo=1, hi=32),
    Setting("phone_antennas", 4, "Antennas of the phone", lo=1, hi=8),
    Setting("phone_gain_dbi", 0.0, "Gain of the phone antennas, with their beam", "dBi", -10, 20),
    Setting("phone_power_dbm", 23.0, "Transmit power of the phone, without the gain", "dBm", 0, 35),
)
LOW = dict(rows=8, columns=2, port_rows=1, port_columns=2, phone_antennas=2)
BANDS = (
    dict(name="700 MHz", frequency_ghz=0.7, bandwidth_mhz=10.0, duplex="fdd", power_dbm=46.0, **LOW),
    dict(name="2.1 GHz", frequency_ghz=2.1, bandwidth_mhz=20.0, duplex="fdd", power_dbm=49.0, **LOW),
    dict(name="3.5 GHz"),
    dict(name="7 GHz", frequency_ghz=7.0, bandwidth_mhz=200.0, rows=16, port_rows=4),
    dict(name="28 GHz", frequency_ghz=28.0, bandwidth_mhz=400.0, power_dbm=40.0, columns=16, port_columns=16,
         phone_antennas=2, phone_gain_dbi=10.0, phone_power_dbm=13.0),
)
# share of the symbols of DDDSU with a special slot of 10 downlink, 2 empty and 2 uplink symbols
SHARE = {("fdd", "DL"): 1.0, ("fdd", "UL"): 1.0, ("tdd", "DL"): (3 * 14 + 10) / 70, ("tdd", "UL"): (14 + 2) / 70}

BAND_ASSUMPTIONS = (
    "In TDD the downlink has 74 % and the uplink 23 % of the time (slots DDDSU). In FDD each direction has its own spectrum.",
    "Every cell sends all the time, so interference is that of the busy hour.",
    "One user at a time gets a piece of spectrum. Serving several users on the same piece can raise the downlink rates of large panels: "
    "the study antennas shows by how much.",
)
BAND_LIMITS = (
    "Hills, large open squares or one tall building can change the result at a real site. The study sites uses a map.",
    "Prices, licences and which phones know a band are not part of it.",
)


def channel(p) -> str:
    """The scenario of the network: the channel model of the settings, or that of the place."""
    from ..scenarios import get_scenario
    name = p.get("channel_model")
    if not name:
        return PLACES[p["place"]]["scenario"]
    try:
        if name.lower().endswith((".json", ".conf")):
            raise ValueError("a file of parameters cannot be used here")
        get_scenario(name)
    except ValueError as e:
        raise SettingError(f"channel_model {name}: {str(e).split(';')[0]}. A model of your own needs its file: --models FILE") from None
    return name


def channel_text(p) -> str:
    """What the report says about the channel."""
    name = channel(p)
    if not p.get("channel_model"):
        return "Path loss, walls and fading are those of 3GPP TR 38.901, and the users are placed as in Report ITU-R M.2412. No map is used."
    from ..scenarios import get_scenario
    source = getattr(get_scenario(name), "source", "")
    return (f"Path loss and fading are those of the channel model {name}" + (f" ({source})" if source else "") +
            ". What it does not say comes from the standard model it is based on. The users are placed as in Report ITU-R M.2412. No map is used.")


def panel(b: dict, tilt: float):
    """Base station panel of a band row: ports of vertical element groups with the electrical tilt."""
    from ..system.imt2020 import bs_array_imt2020
    for a, k in (("rows", "port_rows"), ("columns", "port_columns")):
        if b[a] % b[k]:
            raise SettingError(f"{b.get('name', 'the panel')}: {k} ({b[k]}) must divide {a} ({b[a]})")
    return bs_array_imt2020(dict(bs=(b["rows"], b["columns"], 2), spacing=(0.5, 0.8), txru=(b["port_rows"], b["port_columns"]),
                                 fc=b["frequency_ghz"] * 1e9, element="sector", beams=None, tilt=tilt, name=b.get("name", "panel")))[0]


def phone(n: int):
    from ..antenna import AntennaArray
    return AntennaArray(1, max(1, n // 2), "VH" if n > 1 else "V", "omni", h_spacing=0.5)


def down_tilt(h_bs: float, spacing: float) -> float:
    """Zenith angle of the beam: towards the ground at two thirds of the cell radius, 92 to 105 degrees."""
    return min(105.0, max(92.0, 90.0 + math.degrees(math.atan2(h_bs - 1.5, spacing / 3 * 1.33))))


def hexagons(b: dict, place: str, spacing: float, scenario: str | None = None, **rule):
    """Seven sites with three sectors each, repeated around the edge."""
    from ..system import DropRule, Network
    q = PLACES[place]
    net = Network.hexagonal(isd=spacing, n_rings=1, wrap_around=True, h_bs=q["h_bs"], scenario=scenario or q["scenario"],
                            fc=b["frequency_ghz"] * 1e9, bandwidth=b["bandwidth_mhz"] * 1e6, power_dbm=b["power_dbm"],
                            antenna=panel(b, down_tilt(q["h_bs"], spacing)), ue_rule=DropRule(**{**q["rule"], **rule}))
    return equip(net, b)


def equip(net, b):
    net.ue_antenna_gain_db = b["phone_gain_dbi"]
    net.ue_noise_figure_db = 10.0 if b["frequency_ghz"] > 10 else 7.0             # as the presets of Report ITU-R M.2412
    return net


def subcarrier(b: dict) -> float:
    """Subcarrier spacing: 30 kHz, 120 kHz above 10 GHz, or the next one that keeps the carrier within 275 resource blocks."""
    scs = 30e3 if b["frequency_ghz"] < 10 else 120e3
    while 0.9 * b["bandwidth_mhz"] * 1e6 / (12 * scs) > 275:
        scs *= 2
    return scs


def rates(net, b: dict, direction: str, per_cell: int, slots: int, seed: int) -> dict:
    """One simulated drop: the rate of every user in Mbit/s, and who is indoors. The same seed drops the same users."""
    from ..system import SystemSimulation, link_budget
    ues = net.drop_ues(per_cell=per_cell, seed=seed)
    lb = link_budget(net, ues, seed=seed)
    r = SystemSimulation(lb, direction=direction, n_slots=slots, seed=seed, scs=subcarrier(b), samples_per_rbg=1, ue_antenna=phone(b["phone_antennas"]),
                         p_max_dbm=b["phone_power_dbm"]).run()
    return dict(rate=r.throughput_bps() / 1e6 * SHARE[b["duplex"], direction], indoor=np.asarray(ues.indoor, bool))
