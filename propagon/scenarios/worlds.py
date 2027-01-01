"""Networks on the open ground of Mars and the Moon, as channel models with names.

``"Mars-plains"``, ``"Mars-hills"`` and ``"Moon-pole"`` are scenarios like ``"RMa"``, for :class:`~propagon.Simulation`, layouts,
coverage maps (``method="3gpp"``) and networks (``Network.hexagonal(scenario="Mars-hills", h_bs=10)``). A mast stands on the
ground, users walk or drive on it, and only hills stand between them. :func:`name_for` tells which one fits a place.

Nobody has measured such links yet. These models are statistics of computed ones: the wave over the hills
(:class:`~propagon.fullwave.TerrainWave`) and the echoes of the hills (:func:`propagon.surface.echoes`), along lines of up to
5 km on real ground. The ground comes from 1 m maps at 225 places of Mars and from 5 m maps at 176 places around the south pole
of the Moon (``tools/world_ground/``). They hold for 0.15 to 5.8 GHz, masts of 2 to 30 m, users at 0.5 to 5 m and distances of
20 m to 5 km. They say what is typical. For one place take its own height map: :mod:`propagon.planets`.

* A place is in view with the probability [1 + (d / D)^p]^(-t / p), where D grows with both heights.
* In view the loss is that of free space and, for low antennas and long waves, of the wave reflected by the ground.
* Hidden places lose 30 to 60 dB more and differ much. The shadowing of the package is normal and the computed one is not, hence
  the middle and the lower half of the losses are fitted, the half that a radio can use.
* Who stands in a hollow is hidden from several masts at once: networks draw half of the chance (of the view, and of the loss
  that is left) once for all masts of a user. Checked with three masts, 1.5 km apart, on the 1 m maps of Mars. ``Simulation``
  draws each mast by itself.
* Echoes of the hills are weak: in view the wave from the mast is about a thousand times stronger.

Users inside a building get the walls of TR 38.901. Their cross polarization (7 dB) is that of RMa; both are assumptions here."""
from __future__ import annotations

import functools
import json
import math
import warnings
from pathlib import Path

import numpy as np

from ..geometry import SPEED_OF_LIGHT
from .tr38901 import LSP_NAMES, LinkParams, Scenario

__all__ = ["WorldGround", "SCENARIOS_WORLDS", "name_for"]

RELIEF = 6.0          # m: hills of 1.4 to 4 km on the global map of Mars are lower than this (rms) on plains


@functools.lru_cache(maxsize=None)
def _table():
    return json.loads((Path(__file__).parent.parent / "data" / "world_ground.json").read_text(encoding="utf-8"))


class WorldGround(Scenario):
    """One of the models above, by its name."""

    h_bs_default = 10.0
    fc_max_lsp = fc_max_pl = 6.0
    r_min_scatterer = 50.0
    o2i_models = ("low",)
    site_correlation = 0.5          # who stands in a hollow is hidden from several masts at once

    def __init__(self, name: str):
        self.name, self.numbers = name, _table()[name]
        self.los_corr_dist = float(self.numbers["view_corr_dist"])

    def los_probability(self, d2d_out, h_ut, h_bs=None):
        d0, a, b, p, t = self.numbers["view_chance"]
        h = [np.clip(np.asarray(v, float), 0.5, 50.0) for v in (self.h_bs_default if h_bs is None else h_bs, h_ut)]
        far = d0 * (np.maximum(*h) / 10) ** a * (np.minimum(*h) / 1.5) ** b
        return (1 + (np.maximum(np.asarray(d2d_out, float), 0.0) / far) ** p) ** (-t / p)

    def excess(self, d2d, h_bs, h_ut, fc, los):
        """Loss beyond free space (dB, middle value) and how much it varies (dB, standard deviation), for ``fc`` in GHz."""
        d, hb, hu = np.broadcast_arrays(np.clip(np.asarray(d2d, float), 20.0, None), *(np.clip(np.asarray(v, float), 0.5, 50.0) for v in (h_bs, h_ut)))
        x, f, q = np.log10(d / 1000), math.log10(fc), self.numbers
        x0, power, level = q["view"]
        view = level + 10 * np.log10(1 + (d * SPEED_OF_LIGHT / (fc * 1e9) / (hb * hu) / x0) ** power)
        s = q["view_sigma"]
        v = [np.ones_like(d), x, f * np.ones_like(d), np.log10(hb / 10), np.log10(hu / 1.5), x * f, x * x]
        hidden = np.maximum(sum(a * b for a, b in zip(q["hidden"], v)), view)
        return (np.where(los, view, hidden), np.where(los, np.clip(s[0] + s[1] * x + s[2] * f, 1, 12),
                                                      np.clip(sum(a * b for a, b in zip(q["hidden_sigma"], v)), 3, 30)))

    def pathloss(self, d2d, d3d, h_bs, h_ut, fc, los, u_env=None):
        if not 0.1 <= fc <= 6.0:
            from ..simulation import ExtrapolationWarning
            warnings.warn(f"{self.name} is given for 0.15 to 5.8 GHz; {fc:g} GHz is extrapolated", ExtrapolationWarning, stacklevel=2)
        more, sigma = self.excess(d2d, h_bs, h_ut, fc, los)
        free = 20 * np.log10(4e9 * math.pi * fc / SPEED_OF_LIGHT * np.maximum(np.asarray(d3d, float), 1.0))
        return free + more, sigma

    def params(self, state, fc, d2d, h_ut, h_bs) -> LinkParams:
        view = state == "LOS"
        q, f = self.numbers["spread"]["LOS" if view else "NLOS"], math.log10(fc)
        mu = {k: a + b * f for k, (a, b, _) in q.items()}
        sigma = {k: c for k, (_, _, c) in q.items()}
        corr = np.array(self.numbers["spread"]["LOS_corr" if view else "NLOS_corr"], float)
        if not view:
            mu["K"], sigma["K"] = -np.inf, 0.0
            corr[1, :] = corr[:, 1] = np.eye(len(LSP_NAMES))[1]
        sigma["SF"] = float(self.excess(max(float(d2d), 20.0), h_bs, h_ut, fc, view)[1])
        return LinkParams(state=state, mu=mu, sigma=sigma, corr=corr, corr_dist=dict.fromkeys(LSP_NAMES, float(self.numbers["corr_dist"]["LOS" if view else "NLOS"])),
                          r_tau=3.0, xpr_mu=7.0, xpr_sigma=3.0, n_clusters=12, n_rays=20, c_ds=5e-9, c_asd=1.0, c_asa=3.0, c_zsa=1.0, zeta=4.0,
                          extra={"matched": True})


SCENARIOS_WORLDS = {n: functools.partial(WorldGround, n) for n in ("Mars-plains", "Mars-hills", "Moon-pole")}


def name_for(world, lat: float, lon: float, cache_dir=None) -> str:
    """The name of the model for a place: on Mars by the hills of 1.4 to 4 km around it, which the map of the whole planet shows
    (``"Mars-plains"`` if they are lower than 6 m, rms), and ``"Moon-pole"`` south of 80 degrees S on the Moon."""
    from .. import planets
    if planets._world(world).name.lower() == "moon":
        if lat <= -80:
            return "Moon-pole"
        raise ValueError("the model of the Moon holds around its south pole, south of 80 degrees S. Elsewhere use the height map of the place (propagon.planets)")
    from .. import small_hills
    return "Mars-plains" if small_hills.add_small_hills(world, lat, lon, 2000, 0, spacing=100.0, cache_dir=cache_dir).relief < RELIEF else "Mars-hills"
