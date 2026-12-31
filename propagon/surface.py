"""Radio between places on the ground of Mars, the Moon or the Earth: loss over many lines of real terrain.

::

    from propagon import surface

    s = surface.ground_lines("mars", 18.4447, 77.4508, fc=[433e6, 2.4e9], height=10, receiver=1.5,
                             length=4000, azimuths=12, source="jezero-1m")
    s.fit(433e6)                              # path loss exponent and spread, all places
    s.fit(433e6, "hidden")                    # only places behind a hill
    s.coverage(433e6, limit_db=130)           # share of the places at every distance that a radio reaches

Each line is solved with :class:`propagon.fullwave.TerrainWave`, which follows the wave over the ground in a vertical slice. Waves that
travel around the side of a hill are missing, so that losses far behind steep hills are upper values.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

__all__ = ["GroundLines", "ground_lines"]

C = 299792458.0


@dataclasses.dataclass
class GroundLines:
    """Results of :func:`ground_lines`: ``loss_db`` (lines, frequencies, places) over free space, ``visible`` (lines, places), ``distance``
    (places) in m, ``fc`` in Hz, and ``starts`` (lines, 3): latitude and longitude of the mast and azimuth of the line."""

    fc: np.ndarray
    distance: np.ndarray
    loss_db: np.ndarray
    visible: np.ndarray
    starts: np.ndarray

    def _which(self, fc):
        j = int(np.argmin(np.abs(self.fc - fc)))
        if abs(self.fc[j] - fc) > 1e-6 * fc:
            raise ValueError(f"{fc / 1e9:g} GHz was not computed")
        return j

    def excess(self, fc, average: float = 50.0) -> np.ndarray:
        """Loss in dB over free space (lines, places), from the mean power over ``average`` m along the line (0: as computed)."""
        power = 10 ** (-self.loss_db[:, self._which(fc)] / 10)
        n = 1 if len(self.distance) < 2 else 2 * int(round(average / (self.distance[1] - self.distance[0]) / 2 - 0.5 + 1e-9)) + 1
        if n > 1:
            box = np.ones(min(n, len(self.distance)))
            count = np.convolve(np.ones(len(self.distance)), box, "same")                 # fewer places at the two ends
            power = np.array([np.convolve(p, box, "same") for p in power]) / count
        return -10 * np.log10(power + 1e-30)

    def path_loss(self, fc, average: float = 50.0) -> np.ndarray:
        """Loss in dB between two antennas of 0 dBi (lines, places)."""
        return self.excess(fc, average) + 20 * np.log10(4 * math.pi * self.distance * self.fc[self._which(fc)] / C)

    def _mask(self, where):
        if where not in ("all", "visible", "hidden"):
            raise ValueError('where is "all", "visible" or "hidden"')
        return np.ones_like(self.visible) if where == "all" else self.visible if where == "visible" else ~self.visible

    def fit(self, fc, where: str = "all", average: float = 50.0) -> dict:
        """Straight line through the path loss over the logarithm of the distance: ``exponent`` (2 is free space), ``at_1m`` in dB,
        ``spread`` in dB (standard deviation around it), and ``excess`` in dB, the median over free space. The line holds between the
        first and the last distance only: do not read the value at 1 m as a loss."""
        m = self._mask(where)
        if m.sum() < 3:
            raise ValueError(f"no places that are {where}")
        x = np.broadcast_to(10 * np.log10(self.distance), m.shape)[m]
        y = self.path_loss(fc, average)[m]
        slope, base = np.polyfit(x, y, 1)
        return dict(exponent=float(slope), at_1m=float(base), spread=float(np.std(y - slope * x - base)), excess=float(np.median(self.excess(fc, average)[m])))

    def coverage(self, fc, limit_db: float, average: float = 50.0) -> np.ndarray:
        """Share of the lines on which the path loss stays below ``limit_db``, at every distance."""
        return (self.path_loss(fc, average) < limit_db).mean(0)


def ground_lines(world, lat=None, lon=None, fc=433e6, height: float = 10.0, receiver: float = 1.5, length: float = 4000.0, azimuths=12, starts=((0.0, 0.0),),
                 spacing: float | None = None, step: float = 10.0, first: float = 100.0, source: str | None = None, pol: str = "vertical", ground=None,
                 profiles=None, cache_dir=None) -> GroundLines:
    """Loss from masts of ``height`` m to antennas ``receiver`` m above the ground on straight lines over real terrain.

    ``lat``, ``lon``: middle of the area; ``starts``: places of the masts, m east and north of it; ``azimuths``: a number of directions
    or a list in degrees from north. ``spacing`` of the ground in m (default: that of the map ``source``), ``step`` of the results, which
    begin ``first`` m from the mast. ``profiles``: your own list of ``(x, z)`` in m instead of a map. Lines that leave the map are skipped;
    if all do, an error is raised. ``ground``: default :func:`propagon.planets.regolith`."""
    from .fullwave import TerrainWave
    from .planets import _world, fetch_profile, regolith, travel
    w, fcs = _world(world), np.atleast_1d(np.asarray(fc, float))
    lines, where, problem = [], [], None
    if profiles is not None:
        lines, where = [(np.asarray(x, float), np.asarray(z, float)) for x, z in profiles], [(np.nan,) * 3] * len(profiles)
    else:
        if lat is None or lon is None:
            raise ValueError("give lat and lon, or profiles")
        turn = np.arange(azimuths) * 360.0 / azimuths if np.ndim(azimuths) == 0 else np.asarray(azimuths, float)
        for east, north in starts:
            la, lo = (float(q) for q in travel(w, (lat, lon), math.degrees(math.atan2(east, north)), math.hypot(east, north)))
            for a in turn:
                try:
                    x, z = fetch_profile(w, (la, lo), azimuth=float(a), length=length, spacing=spacing, source=source, cache_dir=cache_dir)
                except ValueError as e:                                                 # outside the map
                    problem = e
                    continue
                if np.isfinite(z).all():
                    lines.append((x, z))
                    where.append((la, lo, float(a)))
    if not lines:
        raise ValueError("no line lies inside the map") from problem
    r = np.arange(first, min(x[-1] for x, _ in lines) - 4 * step + 1e-6, step)
    if len(r) < 3:
        raise ValueError("the lines are too short for these steps")
    ground = regolith(w) if ground is None else ground
    loss, seen = np.zeros((len(lines), len(fcs), len(r))), np.zeros((len(lines), len(r)), bool)
    for i, (x, z) in enumerate(lines):
        z = z - z[0]
        for j, f in enumerate(fcs):
            t = TerrainWave(x, z, float(f), height=height, ground=ground, radius=w.effective_radius)
            loss[i, j] = t.loss_db(r, receiver, pol)
        seen[i] = t.visible(r, np.interp(r, x, z) + receiver)
    return GroundLines(fcs, r, loss, seen, np.array(where, float))
