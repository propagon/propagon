"""Answers that take milliseconds: 3GPP path loss, a link budget, and quiz questions."""
from __future__ import annotations

import math
import random
import re

import numpy as np

from .sims import scenario_name
from .texts import head, stats

DEFAULT_H = 10.0


def parse(text: str):
    """``"uma 3.5 200"`` -> (scenario, GHz, metres). Units may be written: "umi 28GHz 1.5 km".
    Returns ``None`` when the text is something else; raises ``ValueError`` for numbers out of range."""
    m = re.fullmatch(r"\s*([A-Za-z0-9][\w.\-]*)[\s,]+([\d.]+)\s*(ghz|mhz)?[\s,]+([\d.]+)\s*(km|m)?\s*", text, re.I)
    if not m:
        return None
    sc = scenario_name(m[1])
    if sc is None:
        return None
    try:
        f, d = float(m[2]), float(m[4])
    except ValueError:
        return None
    f = f / 1000 if (m[3] or "").lower() == "mhz" else f
    d = d * 1000 if (m[5] or "").lower() == "km" else d
    if not 0.5 <= f <= 100:
        raise ValueError("The 3GPP models hold from 0.5 to 100 GHz.")
    if not 10 <= d <= 5000:
        raise ValueError("Please give a distance from 10 m to 5 km.")
    if sc.startswith("NTN"):
        raise ValueError("Satellite links need an elevation angle, so this shortcut does not cover them. "
                         "See https://propagon.github.io/docs/ntn/")
    return sc, f, d


def path_loss(scenario: str, ghz: float, metres: float) -> dict:
    """Median path loss with and without direct sight, and how likely direct sight is."""
    from propagon.scenarios import get_scenario
    sc = get_scenario(scenario)
    h = float(getattr(sc, "h_bs_default", DEFAULT_H))
    d2, hu = np.array([metres]), np.array([1.5])
    d3 = np.hypot(d2, h - 1.5)
    one = [float(np.ravel(sc.pathloss(d2, d3, h, hu, ghz, np.array([s]))[0])[0]) for s in (True, False)]
    p = float(np.ravel(sc.los_probability(d2, hu, h_bs=h))[0])
    free = 32.45 + 20 * math.log10(ghz) + 20 * math.log10(float(d3[0]))
    return dict(los=one[0], nlos=one[1], p_los=p, free=free, h=h)


def answer(scenario: str, ghz: float, metres: float) -> str:
    r = path_loss(scenario, ghz, metres)
    return (head(f"{scenario} · {ghz:g} GHz · {metres:g} m") + "\n"
            + stats((f"{r['los']:.1f} dB", "with direct sight"), (f"{r['nlos']:.1f} dB", "without"),
                    (f"{r['free']:.1f} dB", "in free space"), (f"{100 * r['p_los']:.0f} %", "chance of direct sight"))
            + f"\n<i>Median path loss, antenna {r['h']:g} m high, phone at 1.5 m</i>")


def quiz_question(rng: random.Random) -> dict:
    """A question about path loss with four numbers to choose from."""
    sc, f = rng.choice(["UMa", "UMi", "RMa"]), rng.choice([0.7, 2.1, 3.5, 7.0, 28.0])
    if sc == "RMa":
        f = min(f, 3.5)
    d, sight = rng.choice([50, 100, 200, 300, 500]), rng.random() < 0.5
    r = path_loss(sc, f, d)
    right = round(r["los"] if sight else r["nlos"])
    k = rng.randrange(4)
    options = [right + 14 * (i - k) for i in range(4)]
    place = dict(UMa="a city, antenna above the roofs (UMa)", UMi="a street, antenna on a pole (UMi)",
                 RMa="open country (RMa)")[sc]
    return dict(question=f"{f:g} GHz, {d} m, {'with' if sight else 'without'} direct sight, in {place}. "
                         "What is the median path loss?",
                options=[f"{o} dB" for o in options], correct=k,
                why=f"TR 38.901 gives {r['los']:.1f} dB with direct sight and {r['nlos']:.1f} dB without. "
                    f"Free space would be {r['free']:.1f} dB.")
