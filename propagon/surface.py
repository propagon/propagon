"""Radio between places on the ground of Mars, the Moon or the Earth: loss over many lines of real terrain.

::

    from propagon import surface

    s = surface.ground_lines("mars", 18.4447, 77.4508, fc=[433e6, 2.4e9], height=10, receiver=1.5,
                             length=4000, azimuths=12, source="jezero-1m")
    s.fit(433e6)                              # path loss exponent and spread, all places
    s.fit(433e6, "hidden")                    # only places behind a hill
    s.coverage(433e6, limit_db=130)           # share of the places at every distance that a radio reaches

Each line is solved with :class:`propagon.fullwave.TerrainWave`, which follows the wave over the ground in a vertical slice. Waves that
travel around the side of a hill are missing, so that losses far behind steep hills are upper values. What the other slopes in sight throw back
comes from :func:`echoes`::

    hills = planets.fetch_heights("moon", -89.45, -137.3, 20e3, spacing=40)
    e = surface.echoes(hills, tx=(0, 0, 10), rx=(1500, -800, 1.5), fc=2.4e9)
    e.direct_db, e.total_db                   # loss of the wave over the ground, and the strength of all echoes, both over free space
    e.delay_spread()                          # s
    e.ceiling_db()                            # best signal quality that 4G reaches: late echoes disturb the next symbol
    e.tdl()                                   # the same as a tapped delay line for link simulations
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from . import _limits

__all__ = ["GroundLines", "Echoes", "ground_lines", "echoes", "ground_echo"]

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
                 profiles=None, cache_dir=None, detail: float = 0.1) -> GroundLines:
    """Loss from masts of ``height`` m to antennas ``receiver`` m above the ground on straight lines over real terrain.

    ``lat``, ``lon``: middle of the area; ``starts``: places of the masts, m east and north of it; ``azimuths``: a number of directions
    or a list in degrees from north. ``spacing`` of the ground in m (default: that of the map ``source``), ``step`` of the results, which
    begin ``first`` m from the mast. ``profiles``: your own list of ``(x, z)`` in m instead of a map. Lines that leave the map are skipped;
    if all do, an error is raised. ``ground``: default :func:`propagon.planets.regolith`. ``detail``: size of the steps, as in
    :class:`propagon.fullwave.TerrainWave`, whose default is right to about 0.5 dB (rms) down to 80 dB below free space."""
    _limits.frequency(fc)
    if lat is not None:
        _limits.place(lat, lon)
    _limits.above("the height of an antenna in m", (height, receiver))
    _limits.above("the length in m", length)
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
        masts = [tuple(float(q) for q in travel(w, (lat, lon), math.degrees(math.atan2(east, north)), math.hypot(east, north))) for east, north in starts]
        if isinstance(source, str) and source == "mars-20m":                             # one mean of these maps for all lines
            from .picture_maps import _around
            source = _around(w, *np.transpose([travel(w, mast, float(a), length) for mast in masts for a in turn] + masts), cache_dir)
        for la, lo in masts:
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
            t = TerrainWave(x, z, float(f), height=height, ground=ground, radius=w.effective_radius, detail=detail)
            loss[i, j] = t.loss_db(r, receiver, pol)
        seen[i] = t.visible(r, np.interp(r, x, z) + receiver)
    return GroundLines(fcs, r, loss, seen, np.array(where, float))


# ---- echoes of the hills ---------------------------------------------------------------
def ground_echo(fc: float) -> tuple:
    """Strength and power of the echo that rough ground throws back in all directions: its radar cross section per square metre is
    ``strength * (cos a * cos b) ** (power / 2)`` for a wave that comes in at the angle ``a`` from the vertical of the ground and leaves at ``b``.

    Between the values that were measured on the Moon. All of its echo is 7 % of that of a mirror ball of its size (Evans 1969). Rough ground brings 12 % of
    this at 0.43 GHz after Hagfors (1967), or 20 % at 0.44 GHz, 30 % at 8.3 GHz and 85 % at 35 GHz after Evans (J. Res. NBS 69D, 1965, Table 4): taken here as
    10 % up to 2.4 GHz and more above. With the shares of Evans the echoes are 3 dB stronger at 0.43 GHz, 4 dB at 2.4 GHz and 0.4 dB at 8.4 GHz. Bistatic radar from the orbiter Clementine near the south pole found less, 0.004 cos a cos b (Simpson and Tyler
    1999). That is the only law measured with two antennas apart, and it gives about 6 dB less behind hills (5 to 9 dB at single places): ``echo=(0.004, 2)`` in
    :func:`echoes`, the careful choice for plans. Other radar work from the Earth found up to 6 dB more. Mountains with forest on the Earth gave -21 +- 3 dB at 0.9 GHz (Driessen 2000), here -20 dB.
    Expect errors of 6 dB, and more at single places: fields of fresh rock are brighter, smooth plains darker. Mars is taken to be the same, but its
    young lava is brighter. Mirror reflections from single cliffs are not included."""
    _limits.frequency(fc)
    power = 1.75
    rough = min(0.1 * max(fc / 2.4e9, 1.0) ** 0.8, 1.0)
    return 0.07 * rough * (power + 1) / 2, power


def _db(share: float) -> float:
    return 10 * math.log10(share) if share > 0 else -math.inf


@dataclasses.dataclass
class Echoes:
    """Results of :func:`echoes`, one entry for each piece of ground that both antennas see: ``delay`` in s after the straight line between the
    antennas, ``power`` as a share of the wave in free space on that line, ``place`` (n, 2) in m. ``direct_db``: loss of the wave over the
    ground from one antenna to the other, over free space. ``distance`` between them in m."""

    delay: np.ndarray
    power: np.ndarray
    place: np.ndarray
    direct_db: float
    distance: float

    @property
    def _direct(self) -> float:
        return 10 ** (-self.direct_db / 10)

    @property
    def total_db(self) -> float:
        """All echoes together, in dB over the wave in free space."""
        return _db(float(self.power.sum()))

    @property
    def loss_db(self) -> float:
        """Loss over free space of the direct wave and the echoes together."""
        return -_db(self._direct + float(self.power.sum()))

    @property
    def lead_db(self) -> float:
        """How much stronger the direct wave is than all echoes (the K factor). Below 0 the link lives on echoes."""
        return -self.direct_db - self.total_db

    def delay_spread(self, direct: bool = True) -> float:
        """Rms spread of the delay in s, with the direct wave or of the echoes alone."""
        p, t = np.r_[self._direct if direct else 0.0, self.power], np.r_[0.0, self.delay]
        p = p / max(p.sum(), 1e-300)
        return math.sqrt(max(float(p @ t ** 2 - (p @ t) ** 2), 0.0))

    def profile(self, step: float = 1e-7) -> tuple:
        """Delays in s and the power that arrives in each ``step``, as a share of that in free space, the direct wave in the first."""
        p = np.bincount((self.delay / step).astype(int), self.power, int(self.delay.max(initial=0.0) / step) + 1).astype(float)
        p[0] += self._direct
        return np.arange(len(p)) * step, p

    def ceiling_db(self, guard: float = 4.7e-6, symbol: float = 66.7e-6) -> float:
        """Best ratio of signal to interference in dB that a radio with symbols of ``symbol`` s and a guard interval of ``guard`` s reaches, however strong its
        transmitter is: echoes that miss the guard interval disturb the next symbol. The default holds for 4G and for 5G with 15 kHz between
        carriers; 5G with 30 kHz has half of both. The receiver picks the best moment to start."""
        t, p = self.profile(max(guard / 40, float(self.delay.max(initial=0.0)) / 3000))
        if not p.sum() > 0:
            return -math.inf
        after = t[:, None] - t[None]                                                        # delay against the start of the window
        fits = np.clip(1 - np.maximum(after - guard, -after).clip(0) / symbol, 0, 1) ** 2
        useful = p @ fits
        return 10 * math.log10(float(np.max(useful / np.maximum(p.sum() - useful, 1e-12 * p.sum()))))

    def tdl(self, step: float = 1e-7):
        """The same as a tapped delay line, :class:`propagon.cdl.TDL`, for link simulations: the direct wave steady, the echoes fading."""
        from .cdl import TDL
        t, p = dataclasses.replace(self, direct_db=math.inf).profile(step)
        t, p, steady = np.r_[0.0, t], np.r_[self._direct, p], np.arange(len(t) + 1) == 0
        t, p, steady = t[p > 0], p[p > 0], steady[p > 0]
        spread = max(self.delay_spread(), 1e-12)
        return TDL(delays=t / spread, powers_db=10 * np.log10(p), los=steady, delay_spread=spread, name="echoes")


def _in_sight(terrain, eye, x, y, z):
    """Which of the points (x, y, z) an eye sees over the ground in between."""
    step = min(terrain.resolution)
    dx, dy = x - eye[0], y - eye[1]
    r = np.hypot(dx, dy)
    far = float(r.max())
    turns = min(max(int(2 * math.pi * far / step), 360), 6000)
    a, d = np.arange(turns) * 2 * math.pi / turns, np.arange(1, int(far / step) + 3) * step
    px, py = eye[0] + np.outer(np.sin(a), d), eye[1] + np.outer(np.cos(a), d)
    inside = (px >= terrain.x[0]) & (px <= terrain.x[-1]) & (py >= terrain.y[0]) & (py <= terrain.y[-1])
    top = np.maximum.accumulate(np.where(inside, (terrain.height(px, py) - eye[2]) / d, -np.inf), 1)
    i = np.rint(np.arctan2(dx, dy) / (2 * math.pi / turns)).astype(int) % turns
    j = np.floor(r / step - 1.5).astype(int)                                                # the ground up to 1.5 steps before the point
    return (z - eye[2]) / np.maximum(r, 1e-9) > np.where(j < 0, -np.inf, top[i, np.maximum(j, 0)]) - 1e-9


def _pieces(terrain, ends):
    """Middle and widths of the pieces of ground: the grid of the map, close to an antenna cut until they are small against the distance."""
    x, y, a, b = (q.ravel() for q in (*np.meshgrid(terrain.x, terrain.y), *np.meshgrid(np.gradient(terrain.x), np.gradient(terrain.y))))
    done = []
    while len(x):
        near = np.min([np.sqrt((x - e[0]) ** 2 + (y - e[1]) ** 2 + (terrain.height(x, y) - e[2]) ** 2) for e in ends], 0)
        cut = np.maximum(a, b) > 0.4 * np.maximum(near, 1.0)
        done.append(np.stack([x, y, a, b])[:, ~cut])
        x, y, a, b = (np.concatenate([q[cut] for q in p]) for p in (
            [x + i * a / 4 for i in (-1, 1) for _ in (0, 1)], [y + j * b / 4 for _ in (0, 1) for j in (-1, 1)], [a / 2] * 4, [b / 2] * 4))
    return np.concatenate(done, 1)


def echoes(terrain, tx, rx, fc: float, echo=None, direct: bool = True, ground=None, pol: str = "vertical", detail: float = 0.1) -> Echoes:
    """What the hills in sight of both antennas throw back, and when.

    ``terrain``: heights from :func:`propagon.planets.fetch_heights` or any :class:`propagon.terrain.Terrain` in plain coordinates. ``tx``, ``rx``: m
    east and north of its middle and m above the ground, both antennas without direction. ``echo``: ``(strength, power)`` as in
    :func:`ground_echo`, by default its values for ``fc``. With ``direct`` the wave straight from one to the other is solved over the
    ground with :class:`propagon.fullwave.TerrainWave` (``ground``: its soil, by default that of the map; ``detail``: size of its steps); without, it is taken as in
    free space.

    Each piece of ground of the map counts as rough: its echo follows from the radar equation with its own tilt, size and distances. Points of 20 to 80 m
    give the same within 1 dB. A map 20 km wide is enough for the strength; the spread of the delay still grows with 40 km, as single far slopes come very
    late. Left out: ground that only one antenna sees, and echoes of echoes. Nobody has measured echoes between two antennas on the ground of the Moon
    or Mars yet: expect errors of 6 dB (:func:`ground_echo`)."""
    _limits.frequency(fc)
    if terrain.radius is not None:
        raise ValueError("the heights must be in plain coordinates: fetch_heights(..., flat=True)")
    strength, power = ground_echo(fc) if echo is None else echo
    ends = [np.array([p[0], p[1], float(terrain.height(p[0], p[1])) + p[2]], float) for p in (tx, rx)]
    d = float(np.linalg.norm(ends[0] - ends[1]))
    x, y, a, b = _pieces(terrain, ends)
    z, (hx, hy) = terrain.height(x, y), (q / 2 for q in terrain.resolution)
    sx = (terrain.height(x + hx, y) - terrain.height(x - hx, y)) / (2 * hx)
    sy = (terrain.height(x, y + hy) - terrain.height(x, y - hy)) / (2 * hy)
    area, cosines, r = np.sqrt(1 + sx ** 2 + sy ** 2), [], []
    seen = np.ones(len(x), bool)
    for e in ends:
        r.append(np.sqrt((e[0] - x) ** 2 + (e[1] - y) ** 2 + (e[2] - z) ** 2))
        cosines.append((e[2] - z - sx * (e[0] - x) - sy * (e[1] - y)) / (area * r[-1]))
        seen &= (cosines[-1] > 0) & _in_sight(terrain, e, x, y, z)
    c, (r1, r2) = (cosines[0] * cosines[1])[seen], (q[seen] for q in r)
    share = strength * c ** (power / 2) * (area * a * b)[seen] * d ** 2 / (4 * math.pi * r1 ** 2 * r2 ** 2)
    loss = 0.0
    if direct:
        from .fullwave import TerrainWave
        flat = float(np.hypot(*(ends[1] - ends[0])[:2]))
        step = min(min(terrain.resolution), max(flat / 40, 1.0))
        beyond = ends[1] + (ends[1] - ends[0]) / flat * 6 * step
        s, h = terrain.profile(ends[0], beyond, int(round((flat + 6 * step) / step)) + 1)
        wave = TerrainWave(s, h - h[0], fc, height=tx[2], ground=terrain.material if ground is None else ground, detail=detail)
        near = np.linspace(-1, 1, 21) * min(0.02 * flat, 25.0)                                 # mean power around the place
        loss = float(-10 * np.log10(np.mean(10 ** (-wave.loss_db(flat + near, rx[2], pol) / 10))))
    return Echoes((r1 + r2 - d) / C, share, np.c_[x[seen], y[seen]], loss, d)
