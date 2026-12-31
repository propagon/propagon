"""Sound between ships, submarines, vehicles and sensors: the paths through the water and off the surface and the seabed.

::

    from propagon import ocean

    sea = ocean.Sea(ocean.WaterColumn([0, 30, 100], [18, 12, 9]), depth=100, bottom="fine sand", wind=6)
    paths = sea.paths(source=20, receiver=60, distance=2000)
    paths.delay, paths.tops, paths.bottoms         # s, reflections at the surface and at the bottom
    paths.loss_db(12e3)                             # transmission loss in dB over 1 m
    paths.response([10e3, 12e3])                    # complex transfer function

Rays bend with the speed of sound (Jensen, Kuperman, Porter and Schmidt, Computational Ocean Acoustics, chapter 3). Every path that joins the
two ends is refined until it arrives within a millimetre, and its strength comes from the spreading of its neighbours. The seabed may rise
and fall, and the water may change along the way. The wave is ``exp(+jwt)``, as everywhere in Propagon.

Limits: a vertical slice, thus no sound that bends sideways; no sound in the shadow behind the last ray, except in ``loss_map``, whose beams
have a width. Below about 10 wavelengths of water depth use :class:`propagon.ocean.LowFrequency`.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from .water import WaterColumn, density

__all__ = ["Seabed", "SEABEDS", "bottom_reflection", "surface_loss_db", "Sea", "SoundPaths"]


@dataclasses.dataclass(frozen=True)
class Seabed:
    """Ground under the water: ``density`` over that of water, ``speed`` of sound over that of the water above it, ``attenuation`` in dB per
    wavelength. ``shear``: speed of shear waves in m/s, 0 for sediment that behaves as a liquid, with ``shear_attenuation`` in dB per
    wavelength. ``roughness``: standard deviation of its height in m."""

    density: float
    speed: float
    attenuation: float
    shear: float = 0.0
    shear_attenuation: float = 0.0
    roughness: float = 0.0


def _apl(rho, c, d):                                                    # printed as loss parameter; the ratios are over 1023 kg/m3 and 1528 m/s
    return Seabed(rho, c, d * 40 * math.pi / math.log(10))


# APL-UW High-Frequency Ocean Environmental Acoustic Models Handbook, TR 9407 (1994), IV-6, Table 2
SEABEDS = {
    "rock": _apl(2.5, 2.5, 0.01374), "pebbles": _apl(2.5, 1.8, 0.01374), "sandy gravel": _apl(2.492, 1.3570, 0.01705), "coarse sand": _apl(2.231, 1.2503, 0.01638),
    "medium sand": _apl(1.845, 1.1782, 0.01624), "fine sand": _apl(1.451, 1.1073, 0.01602), "muddy sand": _apl(1.339, 1.0800, 0.01728),
    "silt": _apl(1.149, 0.9885, 0.00676), "clay": _apl(1.145, 0.9800, 0.00148),
}


def _seabed(b) -> Seabed:
    if isinstance(b, Seabed):
        return b
    if b not in SEABEDS:
        raise ValueError(f"unknown seabed {b!r}: use one of {', '.join(SEABEDS)} or ocean.Seabed(...)")
    return SEABEDS[b]


def _tilt(attenuation):
    return attenuation / (40 * math.pi / math.log(10))


def bottom_reflection(grazing, bottom, fc=None, water_speed: float = 1500.0):
    """Complex reflection coefficient of the seabed at the ``grazing`` angle in radians (Brekhovskikh and Lysanov, Fundamentals of Ocean
    Acoustics, sections 3.1 and 4.2, with shear waves where the ground has them). ``fc`` is needed for a rough seabed."""
    b, g = _seabed(bottom), np.asarray(grazing, float)
    cos, sin = np.cos(g), np.maximum(np.sin(g), 1e-12)

    def normal(speed, attenuation):                                     # impedance over that of the water, and sine of the angle in the ground
        n = (1 - 1j * _tilt(attenuation)) / speed
        root = np.sqrt(n ** 2 - cos ** 2 + 0j)
        root = np.where(root.imag > 0, -root, root)                     # exp(+jwt): the wave in the ground dies away downwards
        return b.density / root, root / n
    z1 = 1 / sin
    zp, _ = normal(b.speed, b.attenuation)
    if b.shear > 0:
        zs, sins = normal(b.shear / water_speed, b.shear_attenuation)
        sin2, cos2 = 2 * sins * np.sqrt(1 - sins ** 2 + 0j), 2 * sins ** 2 - 1
        z = zp * cos2 ** 2 + zs * sin2 ** 2
    else:
        z = zp
    r = (z - z1) / (z + z1)
    if b.roughness > 0:
        if fc is None:
            raise ValueError("a rough seabed needs the frequency")
        r = r * np.exp(-2 * (2 * math.pi * np.asarray(fc, float) / water_speed * b.roughness * sin) ** 2)
    return r


def surface_loss_db(fc, grazing, wind: float):
    """Loss of one reflection at the sea surface from the bubbles that breaking waves leave, in dB (APL-UW TR 9407, II-21; 10 to 100 kHz)."""
    f, w = np.asarray(fc, float) / 1e3, float(wind)
    a = 1.26e-3 / np.maximum(np.sin(grazing), 1e-3) * f ** 0.85
    return a * w ** 1.57 if w >= 6 else a * 6 ** 1.57 * np.exp(1.2 * (w - 6))


class SoundPaths:
    """Paths between a source and a receiver, sorted by delay. Arrays with one value per path: ``delay`` in s, ``spreading`` (pressure over
    that at 1 m, without absorption and reflections), ``turns`` (caustics passed), ``launch`` and ``arrival`` angles in degrees below the
    horizon, ``length`` in m, ``tops`` and ``bottoms``. ``top_angles`` and ``bottom_angles``: grazing angles in radians of every
    reflection, NaN where there is none; ``top_range``: where on the surface, in m from the source."""

    def __init__(self, sea, source, receiver, distance, **arrays):
        self.sea, self.source, self.receiver, self.distance = sea, source, receiver, distance
        self.__dict__.update(arrays)

    def __len__(self):
        return len(self.delay)

    def __repr__(self):
        return f"SoundPaths({len(self)} paths over {self.distance:g} m, from {self.source:g} m to {self.receiver:g} m depth)"

    def _pick(self, which):
        out = SoundPaths(self.sea, self.source, self.receiver, self.distance)
        out.__dict__.update({k: v[which] if isinstance(v, np.ndarray) else v for k, v in self.__dict__.items()})
        return out

    def gains(self, fc, waves: bool = True):
        """Complex pressure of every path over that at 1 m (frequencies, paths), without the phase of its delay. ``waves``: the mean over the
        moving surface, which is weaker than the reflection off a flat one; the rest is scattered (:meth:`moving`)."""
        f = np.atleast_1d(np.asarray(fc, float))[:, None]
        sea = self.sea
        g = self.spreading * np.exp(0.5j * np.pi * self.turns) * 10 ** (-sea._absorption(f, self) * self.length / 20e3)
        g = g * (-1.0) ** self.tops
        if self.bottom_angles.shape[1]:
            r = bottom_reflection(np.nan_to_num(self.bottom_angles, nan=1.0)[None], sea.bottom, f[..., None], sea.water_speed_at_bottom)
            g = g * np.prod(np.where(np.isfinite(self.bottom_angles), r, 1.0), -1)
        if self.top_angles.shape[1]:
            s = np.sin(self.top_angles)[None]
            loss = np.nansum(surface_loss_db(f[..., None], self.top_angles[None], sea.wind), -1) if sea.wind > 0 else 0.0
            if waves and sea.wave_height > 0:
                k = 2 * np.pi * f[..., None] / sea.surface_speed
                loss = loss + np.nansum(8.686 * 2 * (k * sea.wave_height / 4 * s) ** 2, -1)
            g = g * 10 ** (-loss / 20)
        return g

    def response(self, fc, waves: bool = True, absolute: bool = True):
        """Transfer function at the frequencies ``fc``: sum of the paths. ``absolute``: with the delay from the source, else from the first path."""
        f = np.atleast_1d(np.asarray(fc, float))
        t = self.delay if absolute else self.delay - self.delay.min(initial=np.inf)
        h = (self.gains(f, waves) * np.exp(-2j * np.pi * f[:, None] * t)).sum(1)
        return h if np.ndim(fc) else h[0]

    def loss_db(self, fc, coherent: bool = False, waves: bool = False):
        """Transmission loss in dB relative to 1 m. By default the powers of the paths are added, as in the mean over a small area; ``coherent``
        adds their waves."""
        if coherent:
            p = np.abs(np.atleast_1d(self.response(fc, waves))) ** 2
        else:
            p = (np.abs(self.gains(fc, waves)) ** 2).sum(1)
        out = -10 * np.log10(p + 1e-300)
        return out if np.ndim(fc) else float(out[0])

    def delay_spread(self, fc, waves: bool = False) -> float:
        """RMS delay spread in s."""
        p = (np.abs(self.gains(fc, waves)) ** 2).mean(0)
        t = self.delay - self.delay.min()
        m = (p * t).sum() / p.sum()
        return float(np.sqrt((p * (t - m) ** 2).sum() / p.sum()))

    def doppler(self, source_velocity=(0.0, 0.0), receiver_velocity=(0.0, 0.0)):
        """Relative shift of the frequency of every path. Velocities in m/s along the line from the source to the receiver and downwards."""
        a, b = np.radians(self.launch), np.radians(self.arrival)
        out = source_velocity[0] * np.cos(a) + source_velocity[1] * np.sin(a)
        back = receiver_velocity[0] * np.cos(b) + receiver_velocity[1] * np.sin(b)
        return out / self.sea.sound_speed(self.source) - back / self.sea.sound_speed(self.receiver)

    def moving(self, fc, times, seed=0, source_velocity=(0.0, 0.0), receiver_velocity=(0.0, 0.0), direction: float = 0.0, absolute: bool = False):
        """Transfer function (times, frequencies) over a moving sea surface and between moving ends; see :mod:`propagon.ocean.motion`."""
        from .motion import moving
        return moving(self, fc, times, seed, source_velocity, receiver_velocity, direction, absolute)

    def play(self, signal, rate: float, fc: float | None = None, seed=0, source_velocity=(0.0, 0.0), receiver_velocity=(0.0, 0.0), direction: float = 0.0):
        """Send a sound through the channel; see :func:`propagon.ocean.motion.play`."""
        from .motion import play
        return play(self, signal, rate, fc, seed, source_velocity, receiver_velocity, direction)


class Sea:
    """A slice of the sea.

    ``water``: a :class:`WaterColumn`, a speed of sound in m/s, or a list of ``(distance in m, WaterColumn)`` along the way. ``depth``: in m, or
    two arrays with distances and depths. ``bottom``: a name from ``ocean.SEABEDS`` or a :class:`Seabed`. ``wind`` in m/s, 10 m above
    the sea. ``wave_height``: significant height in m; by default that of a sea on which this wind has blown for long.
    """

    def __init__(self, water=1500.0, depth=100.0, bottom="fine sand", wind: float = 0.0, wave_height: float | None = None):
        if np.ndim(depth) == 0:
            self.bx, self.bz = np.array([0.0, 1.0]), np.array([float(depth)] * 2)
        else:
            self.bx, self.bz = (np.asarray(v, float) for v in depth)
            if len(self.bx) != len(self.bz) or len(self.bx) < 2 or (np.diff(self.bx) <= 0).any():
                raise ValueError("depth needs growing distances and as many depths")
        if (self.bz <= 0).any():
            raise ValueError("the sea needs a depth over 0")
        self.max_depth = float(self.bz.max())
        if isinstance(water, (int, float)):
            water = WaterColumn([0.0], [10.0], speed=[float(water)])
        columns = [(0.0, water)] if isinstance(water, WaterColumn) else sorted(water, key=lambda q: q[0])
        self.water_x = np.array([q[0] for q in columns], float)
        self.columns = [q[1] for q in columns]
        self.bottom, self.wind = _seabed(bottom), float(wind)
        if wave_height is None:
            from .waves import significant_height
            wave_height = significant_height(wind) if wind > 0 else 0.0
        self.wave_height = float(wave_height)
        n = int(np.clip(self.max_depth / 1.0, 200, 4000)) + 1
        self._dz = self.max_depth * 1.001 / (n - 1)
        z = np.arange(n) * self._dz
        self._c = np.array([c.sound_speed(z) for c in self.columns])
        self._g = np.array([(c.sound_speed(z + 1e-3 * self._dz) - c.sound_speed(np.maximum(z - 1e-3 * self._dz, 0))) / np.where(z > 0, 2e-3, 1e-3) / self._dz
                            for c in self.columns])
        knots = [np.interp(z, c.depth[:-1], np.diff(c.depth), right=np.inf) if len(c.depth) > 1 else np.full(n, np.inf) for c in self.columns]
        self._scale = np.maximum(np.min(knots, 0), self.max_depth / 400)               # thickness of the layers that the profile resolves
        self.surface_speed = float(self._c[0, 0])
        self.water_speed_at_bottom = float(self.sound_speed(self.bz[0]))
        t, s = self.columns[0].at(self.max_depth)
        self.water_density = float(density(t, s))

    def sound_speed(self, depth, distance: float = 0.0):
        """Speed of sound in m/s."""
        return self._sound(np.full(np.shape(depth), float(distance)), np.asarray(depth, float))[0]

    def depth(self, distance):
        """Depth of the water in m."""
        return np.interp(distance, self.bx, self.bz)

    def _absorption(self, f, paths):
        z = np.linspace(0, self.max_depth, 9)
        w = np.exp(-0.5 * ((z - paths.mean_depth[:, None]) / (paths.spread_depth[:, None] + self.max_depth / 16)) ** 2)
        a = self.columns[0].absorption(f[..., None], z)                               # (frequencies, 1, depths)
        return (a * w).sum(-1) / w.sum(-1)

    def _sound(self, r, z):
        """Speed of sound, its slopes along and down, and its second derivatives down-down and along-down."""
        u = np.clip(z / self._dz, 0, self._c.shape[1] - 1.000001)
        i = u.astype(int)
        u = u - i
        h = self._dz

        def column(k):
            a, b, ga, gb = self._c[k, i], self._c[k, i + 1], self._g[k, i] * h, self._g[k, i + 1] * h
            d = b - a
            p2, p3 = 3 * d - 2 * ga - gb, ga + gb - 2 * d
            return a + u * (ga + u * (p2 + u * p3)), (ga + u * (2 * p2 + 3 * u * p3)) / h, (2 * p2 + 6 * u * p3) / h ** 2
        if len(self.water_x) == 1:
            c, cz, czz = column(0)
            return c, 0.0 * c, cz, czz, 0.0 * c
        k = np.clip(np.searchsorted(self.water_x, r, "right") - 1, 0, len(self.water_x) - 2)
        span = self.water_x[k + 1] - self.water_x[k]
        v = np.clip((r - self.water_x[k]) / span, 0, 1)
        a, b = column(k), column(k + 1)
        inside = (r > self.water_x[0]) & (r < self.water_x[-1])
        mix = [p + v * (q - p) for p, q in zip(a, b)]
        return mix[0], inside * (b[0] - a[0]) / span, mix[1], mix[2], inside * (b[1] - a[1]) / span

    # State of a ray: r, z, tr and tz (unit direction over c), p, q (spreading), t (time). Steps have a length of path.
    def _slope(self, y):
        c, cr, cz, czz, crz = self._sound(y[0], y[1])
        nr, nz = -c * y[3], c * y[2]                                                  # normal of the ray
        bend = czz * nz ** 2 + 2 * crz * nr * nz
        return np.array([c * y[2], c * y[3], -cr / c ** 2, -cz / c ** 2, -bend / c ** 2 * y[5], c * y[4], 1 / c])

    def _step(self, y, h):
        a = self._slope(y)
        b = self._slope(y + 0.5 * h * a)
        c = self._slope(y + 0.5 * h * b)
        d = self._slope(y + h * c)
        return y + h / 6 * (a + 2 * b + 2 * c + d)

    def _floor(self, r):
        k = np.clip(np.searchsorted(self.bx, r, "right") - 1, 0, len(self.bx) - 2)
        s = (self.bz[k + 1] - self.bz[k]) / (self.bx[k + 1] - self.bx[k])
        s = np.where((r < self.bx[0]) | (r > self.bx[-1]), 0.0, s)
        return np.interp(r, self.bx, self.bz), s

    def _trace(self, z0, angles, reach, step=None, most=200, marks=None, limit=None):
        """March all rays to ``reach``. Returns the last states and what happened on the way. ``marks``: distances at which to note the states."""
        n = len(angles)
        c0 = self._sound(np.zeros(n), np.full(n, float(z0)))[0]
        y = np.array([np.zeros(n), np.full(n, float(z0)), np.cos(angles) / c0, np.sin(angles) / c0, 1 / c0, np.zeros(n), np.zeros(n)])
        if step is None:
            step = min(self.max_depth / 12, reach / 60)
        tops, bots, turns = (np.zeros(n, int) for _ in range(3))
        length, zsum, zsq = np.zeros(n), np.zeros(n), np.zeros(n)
        ta, tr, ba = (np.full((n, most), np.nan) for _ in range(3))
        live, done, damp = np.arange(n), np.zeros(n, bool), np.ones(n)
        out = y.copy()
        notes = None if marks is None else dict(y=np.full((7, n, len(marks)), np.nan), tops=np.zeros((n, len(marks)), int), bottoms=np.zeros((n, len(marks)), int),
                                                turns=np.zeros((n, len(marks)), int), damp=np.zeros((n, len(marks))), length=np.zeros((n, len(marks))))
        if marks is not None:
            step = min(step, 0.999 * float(np.diff(np.concatenate([[0.0], marks])).min()))
        for _ in range(int(2000 * reach / step) + 100 * most):
            if not len(live):
                break
            layer = self._scale[np.minimum((y[1] / self._dz).astype(int), len(self._scale) - 1)]
            h = np.minimum(step, 1.5 * layer / np.maximum(np.abs(y[3]) * self.surface_speed, 0.05))
            new = self._step(y, h)
            for _try in range(4):                                                      # shorten steps that leave the water or pass the end
                floor, _s = self._floor(new[0])
                up, down, past = -new[1], new[1] - floor, new[0] - reach
                f0, _s0 = self._floor(y[0])
                was_up, was_down, was_past = -y[1], y[1] - f0, y[0] - reach

                def share(now, before):
                    over = now > 1e-9 * self.max_depth
                    return np.where(over, np.clip(-before, 0, None) / np.maximum(now - before, 1e-30), 1.0)
                f = np.minimum(np.minimum(share(up, was_up), share(down, was_down)), share(past, was_past))
                short = f < 1
                if not short.any():
                    break
                h = np.where(short, h * f, h)
                new[:, short] = self._step(y[:, short], h[short])
            turns[live] += (new[5] * y[5] < 0)
            length[live] += h
            zsum[live] += h * (y[1] + new[1]) / 2
            zsq[live] += h * (y[1] ** 2 + new[1] ** 2) / 2
            if marks is not None:
                k = np.searchsorted(marks, y[0], "right")
                k = np.where(y[0] <= 0, 0, k)
                ok = k < len(marks)
                kk = np.minimum(k, len(marks) - 1)
                hit = ok & (new[0] >= marks[kk]) & (new[0] > y[0])
                if hit.any():
                    j, m, who = np.where(hit)[0], kk[hit], live[hit]
                    s = h[j] * (marks[m] - y[0, j]) / (new[0, j] - y[0, j])
                    at = self._step(y[:, j], s)
                    notes["y"][:, who, m] = at
                    notes["tops"][who, m], notes["bottoms"][who, m] = tops[who], bots[who]
                    notes["turns"][who, m] = turns[who] - (at[5] * new[5, j] < 0)
                    notes["damp"][who, m], notes["length"][who, m] = damp[who], length[who] - h[j] + s
            y = new
            floor, s = self._floor(y[0])
            arrived = y[0] >= reach * (1 - 1e-9) - 1e-9
            touch = 1e-6 * self.max_depth
            top = ~arrived & (y[1] <= touch) & (y[3] < 0)
            nrm = np.sqrt(1 + s ** 2)
            low = ~arrived & (y[1] >= floor - touch) & (y[3] - s * y[2] > 0)
            for hit, nr, nz, kind in ((top, 0.0 * s, -np.ones_like(s), 0), (low, -s / nrm, 1 / nrm, 1)):
                if not hit.any():
                    continue
                j, who = np.where(hit)[0], live[hit]
                y[1, j] = 0.0 if kind == 0 else floor[j]
                angle = self._reflect(y, j, nr[j], nz[j])
                if kind == 0:
                    ta[who, np.minimum(tops[who], most - 1)], tr[who, np.minimum(tops[who], most - 1)] = angle, y[0, j]
                    tops[who] += 1
                else:
                    ba[who, np.minimum(bots[who], most - 1)] = angle
                    bots[who] += 1
                    if limit is not None:
                        damp[who] *= np.abs(bottom_reflection(angle, self.bottom, limit, self.water_speed_at_bottom))
            out[:, live] = y
            done[live] = arrived
            keep = ~arrived & (y[0] > -1e-6) & (tops[live] < most) & (bots[live] < most) & (damp[live] > 1e-6)
            live, y = live[keep], y[:, keep]
        mean = zsum / np.maximum(length, 1e-30)
        return dict(y=out, done=done, tops=tops, bottoms=bots, turns=turns, length=length, top_angles=ta, top_range=tr, bottom_angles=ba, mean_depth=mean,
                    spread_depth=np.sqrt(np.maximum(zsq / np.maximum(length, 1e-30) - mean ** 2, 0)), c0=c0, damp=damp, notes=notes)

    def _reflect(self, y, j, nr, nz):
        """Turn the rays ``j`` at a plane whose outer normal is (nr, nz); returns the grazing angles."""
        c, cr, cz, _, _ = self._sound(y[0, j], y[1, j])
        tr, tz = y[2, j] * c, y[3, j] * c
        th, along = tr * nr + tz * nz, tr * nz - tz * nr                              # towards the wall, along it
        ur, uz = tr - 2 * th * nr, tz - 2 * th * nz
        # Both waves have the same phase everywhere on the wall, also to second order, in water whose speed changes: this gives the new p/q
        across = -tz * nz - tr * nr                                                   # along the wall, seen from the normal (-tz, tr) of the ray
        slopes = (-tz * cr + tr * cz) + (-uz * cr + ur * cz)
        change = 2 * along / across * slopes / c ** 2 - (along / across) ** 2 * ((ur - tr) * cr + (uz - tz) * cz) / c ** 2
        y[4, j], y[5, j] = -(y[4, j] - y[5, j] * change), -y[5, j]
        y[2, j], y[3, j] = ur / c, uz / c
        return np.arcsin(np.clip(th, 0, 1))

    def _angles(self, z0, distance, steepest):
        """Launch angles, denser near the horizon, where a small step changes the way over a long distance."""
        n = int(np.clip(6 * distance / self.max_depth + 400, 600, 6000))
        u = np.linspace(-1, 1, n)
        flat = min(0.35, steepest)
        return np.unique(np.concatenate([u * steepest, u * flat]))

    def paths(self, source: float, receiver: float, distance: float, most: int = 60, steepest: float = 89.0, reflections: int = 30,
              weakest: float = 60.0) -> SoundPaths:
        """The paths from ``source`` to ``receiver`` (depths in m) over a horizontal ``distance`` in m.

        ``steepest`` launch angle in degrees, ``reflections``: at most so many at the surface and at the bottom. Paths that are ``weakest`` dB
        below the strongest one at 1 kHz are left out, and at most the ``most`` strongest are kept."""
        source, receiver, distance = float(source), float(receiver), float(distance)
        if distance <= 0:
            raise ValueError("the distance must be over 0")
        for z, r, who in ((source, 0.0, "source"), (receiver, distance, "receiver")):
            if not 0 < z < self.depth(r):
                raise ValueError(f"the {who} at {z:g} m is not in the water, which is {float(self.depth(r)):g} m deep there")
        keep = dict(most=reflections, step=None)
        fan = self._angles(source, distance, math.radians(steepest))
        near = self._trace(source, fan, distance, **keep)
        dz = near["y"][1] - receiver
        same = near["done"][1:] & near["done"][:-1] & (near["tops"][1:] == near["tops"][:-1]) & (near["bottoms"][1:] == near["bottoms"][:-1])
        i = np.where(same & (dz[1:] * dz[:-1] <= 0) & (dz[1:] != dz[:-1]))[0]
        if len(i) > 2 * most:                                                           # leave out the many weak ones before the exact search
            r = np.abs(bottom_reflection(np.nan_to_num(near["bottom_angles"][i], nan=1.0), self.bottom, 1e3, self.water_speed_at_bottom))
            guess = np.cos(fan[i]) / np.maximum(np.abs(near["y"][5][i]), 1e-9) * np.prod(np.where(np.isfinite(near["bottom_angles"][i]), r, 1.0), 1) ** 2
            i = np.sort(i[np.argsort(-guess)[:2 * most]])
        a, b, za, zb = fan[i], fan[i + 1], dz[i], dz[i + 1]
        up, down = near["tops"][i], near["bottoms"][i]

        def tilt(y):                                                                    # change of the depth of arrival with the launch angle
            return y[5] / np.cos(np.arctan2(y[3], y[2]))
        first = np.abs(za) < np.abs(zb)
        m, zm = np.where(first, a, b), np.where(first, za, zb)
        slope = np.where(first, tilt(near["y"][:, i]), tilt(near["y"][:, i + 1]))
        for turn in range(14):                                                          # Newton steps with the spreading of the ray, kept inside the bracket
            open_ = np.where(np.minimum(np.abs(za), np.abs(zb)) > 1e-7 * self.max_depth)[0]
            if not len(open_):
                break
            o = open_
            with np.errstate(divide="ignore", invalid="ignore"):
                guess = m[o] - zm[o] / slope[o]
            low, high = np.minimum(a[o], b[o]), np.maximum(a[o], b[o])
            secant = a[o] - za[o] * (b[o] - a[o]) / np.where(zb[o] == za[o], 1e-300, zb[o] - za[o])
            new = np.where((guess > low) & (guess < high), guess, np.clip(secant, low, high)) if turn % 5 < 4 else (a[o] + b[o]) / 2
            t = self._trace(source, new, distance, **keep)
            m[o], slope[o] = new, tilt(t["y"])
            ok = t["done"] & (t["tops"] == up[o]) & (t["bottoms"] == down[o])
            zm[o] = np.where(ok, t["y"][1] - receiver, zb[o])
            left = zm[o] * za[o] <= 0
            a[o], za[o], b[o], zb[o] = np.where(left, a[o], new), np.where(left, za[o], zm[o]), np.where(left, new, b[o]), np.where(left, zm[o], zb[o])
        best = np.where(np.abs(za) < np.abs(zb), a, b)
        t = self._trace(source, best, distance, **keep) if len(best) else {k: v[:0] if k != "y" else v[:, :0] for k, v in near.items() if isinstance(v, np.ndarray)}
        good = t["done"] & (np.abs(t["y"][1] - receiver) < 1e-3 * self.max_depth)
        y = t["y"]
        c = self._sound(y[0], y[1])[0] if len(best) else np.zeros(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            strength = np.sqrt(c * np.cos(best) / (t["c0"] * distance * np.abs(y[5]))) if len(best) else np.zeros(0)
        # at a caustic the ray tube has no width; a wave is never stronger there than about a wavelength allows
        out = dict(delay=y[6], spreading=np.minimum(strength, 1.0), turns=t["turns"], launch=np.degrees(best), arrival=np.degrees(np.arctan2(y[3], y[2])),
                   length=t["length"], tops=t["tops"], bottoms=t["bottoms"], top_angles=t["top_angles"], top_range=t["top_range"],
                   bottom_angles=t["bottom_angles"], mean_depth=t["mean_depth"], spread_depth=t["spread_depth"])
        nt, nb = (int(out[k][good].max(initial=0)) for k in ("tops", "bottoms"))
        out["top_angles"], out["top_range"], out["bottom_angles"] = out["top_angles"][:, :nt], out["top_range"][:, :nt], out["bottom_angles"][:, :nb]
        p = SoundPaths(self, source, receiver, distance, **out)._pick(np.where(good)[0])
        if not len(p):
            return p
        g = np.abs(p.gains(1e3, waves=False))[0]
        o = np.argsort(-g)
        o = o[g[o] >= g.max() * 10 ** (-weakest / 20)][:most]
        o = o[np.argsort(p.delay[o])]
        first = np.ones(len(o), bool)                                                   # one path found twice, at an angle shared by two brackets
        first[1:] = (np.diff(p.delay[o]) > 1e-9) | (np.abs(np.diff(p.launch[o])) > 1e-5)
        return p._pick(o[first])

    def loss_map(self, source: float, distances, depths, fc: float, coherent: bool = False, rays: int | None = None, steepest: float = 80.0):
        """Transmission loss in dB (depths, distances) relative to 1 m. Every ray carries a beam with the width of its ray tube, at least
        a wavelength times pi, thus some sound also reaches the shadows (Porter and Bucker, J. Acoust. Soc. Am. 82, 1349, 1987).
        ``coherent`` adds waves, else powers. NaN in the ground."""
        x, z = np.asarray(distances, float), np.asarray(depths, float)
        if (x <= 0).any() or (np.diff(x) <= 0).any():
            raise ValueError("the distances must grow and be over 0")
        lam = self.surface_speed / fc
        if rays is None:
            rays = int(np.clip(3 * x[-1] / self.max_depth + 300, 400, 4000))
        top = math.radians(steepest)
        fan = np.linspace(-top, top, rays)
        da = fan[1] - fan[0]
        far = x[-1] * (1 + 1e-6)
        t = self._trace(source, fan, far, marks=x, limit=fc, most=400)
        n = t["notes"]
        total = np.zeros((len(z), len(x)), complex if coherent else float)
        loss_t = np.array([surface_loss_db(fc, a, self.wind) for a in t["top_angles"]]) if self.wind > 0 else np.zeros_like(t["top_angles"])
        if self.wave_height > 0 and coherent:                                         # without coherence the scattered power stays in the water
            loss_t = loss_t + 8.686 * 2 * (2 * math.pi * fc / self.surface_speed * self.wave_height / 4 * np.sin(t["top_angles"])) ** 2
        cum = np.concatenate([np.zeros((rays, 1)), np.nancumsum(loss_t, 1)], 1)
        phase_b = None
        if coherent:
            r = bottom_reflection(np.nan_to_num(t["bottom_angles"], nan=0.5), self.bottom, fc, self.water_speed_at_bottom)
            r = np.where(np.isfinite(t["bottom_angles"]), r / np.maximum(np.abs(r), 1e-30), 1.0)
            phase_b = np.concatenate([np.ones((rays, 1)), np.cumprod(r, 1)], 1)
        mean = SoundPaths(self, source, 0, far, mean_depth=t["mean_depth"], spread_depth=t["spread_depth"])
        a_km = self._absorption(np.array([[fc]]), mean)[0]
        who = np.arange(rays)
        for m in range(len(x)):
            y = n["y"][:, :, m]
            ok = np.isfinite(y[0])
            if not ok.any():
                continue
            y, i = y[:, ok], who[ok]
            c = self._sound(y[0], y[1])[0]
            cosr = np.clip(y[2] * c, 1e-3, None)
            wide = np.abs(y[5]) * da                                       # width of the ray tube across the ray
            w = np.maximum(wide, np.minimum(math.pi * lam, 0.05 * n["length"][i, m]))
            loss = cum[i, np.minimum(n["tops"][i, m], cum.shape[1] - 1)] + a_km[i] * n["length"][i, m] / 1e3
            power = c / t["c0"][i] * np.cos(fan[i]) * da / (x[m] * w) * (n["damp"][i, m] * 10 ** (-loss / 20)) ** 2
            dn = (z[:, None] - y[1]) * cosr
            shape = np.exp(-0.5 * (dn / w) ** 2)
            if coherent:
                ph = -2 * np.pi * fc * (y[6] + (z[:, None] - y[1]) * y[3]) + 0.5 * np.pi * n["turns"][i, m] + np.pi * n["tops"][i, m]
                total[:, m] = (shape * np.sqrt(power * wide / w) * np.exp(1j * ph)
                                * phase_b[i, np.minimum(n["bottoms"][i, m], phase_b.shape[1] - 1)]).sum(1) / math.sqrt(2 * math.pi)
            else:
                total[:, m] = (shape * power).sum(1) / math.sqrt(2 * math.pi)
        p = np.abs(total) ** 2 if coherent else total
        out = -10 * np.log10(p + 1e-30)
        out[z[:, None] > self.depth(x)[None]] = np.nan
        return out
