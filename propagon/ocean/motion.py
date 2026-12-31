"""Moving sea surface and moving ends: how a sound channel changes from moment to moment, and a sound played through it.

A reflection at the surface is not one point. Every place on the waves sends some sound on, and where the slopes are steep enough these places lie far
around the point of the mirror. For every reflection we add up all places along the line of the link (Kirchhoff's integral, in the slice of the
link), with the surface as it is at that moment, and divide by the same sum over a flat sea. On average over time the wave that is left is
weaker by ``exp(-2 (k s sin g)^2)`` with the standard deviation ``s`` of the height and the grazing angle ``g``; the rest is spread in
delay and in frequency.

Limits: waves that run across the link only lift and tilt it, no shadows behind wave crests (angles below about 3 degrees in a rough sea), no bubbles
other than the mean loss, and the reflections of one path do not bend each other.
"""
from __future__ import annotations

import math

import numpy as np

from .waves import Waves

__all__ = ["moving", "play"]


class _Surface:
    """The moving surface along the link on a fine grid, by a Fourier transform: the wave numbers are moved to the nearest of a period of twice the link."""

    def __init__(self, waves, direction, distance):
        self.waves = waves
        self.size = 2 ** int(math.ceil(math.log2(max(2 * distance * waves.k.max() * 5 / (2 * np.pi), 64))))
        self.step = 2 * distance / self.size
        self.keep = self.size // 2 + 2
        turn = waves.angle - math.radians(direction)
        bins = np.round(waves.k * np.cos(turn) * 2 * distance / (2 * np.pi)).astype(int)
        self.bin, self.back = np.abs(bins), np.where(bins < 0, -1.0, 1.0)                # a wave that comes back is the mirror of one that goes

    def __call__(self, times):
        w, half = self.waves, self.size // 2 + 1
        out = np.empty((len(times), self.keep), np.float32)
        for i, t in enumerate(times):
            turn = w.phase - w.omega * t
            re, im = w.amplitude * np.cos(turn), w.amplitude * np.sin(turn) * self.back
            spec = np.bincount(self.bin, re, half) + 1j * np.bincount(self.bin, im, half)
            spec[0] *= 2
            out[i] = np.fft.irfft(spec, self.size)[:self.keep] * (self.size / 2)
        return out


def _factors(paths, f, times, waves, direction, most=20000, strength=None):
    """Factor of the surface on every path (times, paths, frequencies). ``strength``: gains of the paths; those 40 dB below the strongest keep
    their factor over a flat sea, which saves most of the time."""
    out = np.ones((len(times), len(paths), len(f)), complex)
    k = 2 * np.pi * f / paths.sea.surface_speed
    slope = math.sqrt(float(np.sum((waves.amplitude * waves.k) ** 2)) / 2)
    top = 3 * waves.height / 4 if waves.height else 1e9
    surface, spots = _Surface(waves, direction, paths.distance), []
    for p in range(len(paths)):
        if strength is not None and abs(strength[p]) < 0.01 * np.abs(strength).max():
            continue
        n = int(paths.tops[p])
        for m in range(n):
            g, x0 = max(paths.top_angles[p, m], 1e-3), paths.top_range[p, m]
            # the ends of the straight parts before and after, as seen from the surface
            a = max((x0 - paths.top_range[p, m - 1]) / 2 if m else x0, 1e-2)
            b = max((paths.top_range[p, m + 1] - x0) / 2 if m + 1 < n else paths.distance - x0, 1e-2)
            za, zb, s, reach = a * math.tan(g), b * math.tan(g), math.sin(g), 2 * a * b / (a + b) / math.cos(g)
            zone = math.sqrt(math.pi * reach / k.min()) / s                              # places up to here differ by half a turn
            wide = max(5 * zone, 4 * slope * reach / s)                                  # and up to here a wave is steep enough to help
            low, high = max(-wide, -0.98 * a), min(wide, 0.98 * b)
            t = np.linspace(low, high, 400)
            r1, r2 = np.hypot(a + t, za), np.hypot(b - t, zb)
            rate = k.max() * (np.abs((a + t) / r1 - (b - t) / r2) + 2.5 * slope * (za / r1 + zb / r2))
            count = int(min(max(np.sum((rate[1:] + rate[:-1]) / 2 * np.diff(t)) / 1.2, 200), most))
            if count >= most:
                raise ValueError("too many wave facets for this frequency and distance: use SoundPaths.gains, which gives the mean")
            x = np.linspace(low, high, count)
            edge = np.clip(np.minimum((x - low) / max(-low, 1e-9), (high - x) / max(high, 1e-9)) / 0.25, 0, 1)
            fade = np.sin(np.pi / 2 * edge) ** 2                                         # no hard ends
            r1, r2 = np.hypot(a + x, za), np.hypot(b - x, zb)
            flat = r1 + r2 - (r1 + r2).min()
            w = fade * (za / r1 + zb / r2) / np.sqrt(r1 * r2)
            base = w * np.exp(-1j * np.outer(k, flat))                                   # (frequencies, places)
            base = (base / base.sum(1, keepdims=True)).astype(np.complex64)
            place = (x0 + x) / surface.step
            left = np.clip(place.astype(int), 0, surface.keep - 2)
            spots.append((p, base, (za / r1 + zb / r2).astype(np.float32), ((za ** 2 / r1 ** 3 - 1 / r1 + zb ** 2 / r2 ** 3 - 1 / r2) / 2).astype(np.float32),
                          left, (place - left).astype(np.float32)))
    if not spots:
        return out
    size = max(1, int(4e6 // surface.keep))
    for c in range(0, len(times), size):
        whole = np.clip(surface(times[c:c + size]), -top, top)
        for p, base, lift, bent, left, part in spots:
            up = whole[:, left] * (1 - part) + whole[:, left + 1] * part
            longer = up * lift - up ** 2 * bent                                          # up: a longer way through the water
            for j in range(len(f)):
                turn = np.float32(k[j]) * longer
                out[c:c + size, p, j] *= np.cos(turn) @ base[j] - 1j * (np.sin(turn) @ base[j])
    return out


def _waves(sea, seed):
    if sea.wave_height <= 0:
        return None
    return Waves(max(sea.wind, 0.1), seed, height=sea.wave_height, depth=float(sea.bz.min()))


def moving(paths, fc, times, seed=0, source_velocity=(0.0, 0.0), receiver_velocity=(0.0, 0.0), direction: float = 0.0, absolute: bool = False):
    """Transfer function (times, frequencies) of a channel whose surface and ends move.

    ``times`` in s, short enough that the angles stay the same (the ends move much less than the depth). ``direction``: of the link from the wind, in
    degrees. ``absolute``: with the delay from the source; else delays count from the first path at time 0."""
    f, t = np.atleast_1d(np.asarray(fc, float)), np.atleast_1d(np.asarray(times, float))
    g = paths.gains(f, waves=False).T                                                    # (paths, frequencies)
    tau = paths.delay if absolute else paths.delay - paths.delay.min(initial=np.inf)
    shift = paths.doppler(source_velocity, receiver_velocity)
    waves = _waves(paths.sea, seed)
    out = np.zeros((len(t), len(f)), complex)
    turn = np.exp(-2j * np.pi * (tau[None, :, None] - shift[None, :, None] * t[:, None, None]) * f) * g
    if waves is not None and len(paths):
        turn = turn * _factors(paths, f, t, waves, direction)
    out = turn.sum(1)
    return out


def play(paths, signal, rate: float, fc: float | None = None, seed=0, source_velocity=(0.0, 0.0), receiver_velocity=(0.0, 0.0), direction: float = 0.0):
    """Send the real samples ``signal`` (``rate`` per second) through the channel. Pressure 1 m from the source goes in, pressure at the receiver
    comes out, from the moment the first path arrives, with the tail of the last one.

    Every path has its own delay, its loss over the frequency and its own stretch in time from the motion of the ends. The moving surface acts
    as at the middle frequency ``fc`` (default: where the power of the signal lies). Noise is not added, see :func:`propagon.ocean.noise_samples`."""
    x = np.asarray(signal, float)
    n = len(x)
    tau = paths.delay - paths.delay.min(initial=np.inf)
    shift = paths.doppler(source_velocity, receiver_velocity)
    tail = int(math.ceil(tau.max(initial=0.0) * rate + np.abs(shift).max(initial=0.0) * n)) + 64
    size = 2 ** int(math.ceil(math.log2(n + tail + 128)))
    spec, freq = np.fft.rfft(x, size), np.fft.rfftfreq(size, 1 / rate)
    if fc is None:
        fc = float((np.abs(spec) ** 2 * freq).sum() / max((np.abs(spec) ** 2).sum(), 1e-300))
    total = n + tail
    t = np.arange(total) / rate
    waves = _waves(paths.sea, seed)
    level = paths.gains(np.array([fc]), waves=False)[0]
    if waves is not None:                                                                  # twenty steps per turn of the fastest strong path
        fast = np.where(np.abs(level) > 0.03 * np.abs(level).max(initial=0), np.nansum(np.sin(paths.top_angles), 1), 0).max(initial=0)
        swing = 2 * fc / paths.sea.surface_speed * fast * math.sqrt(float(np.sum((waves.amplitude * waves.omega) ** 2)) / 2)
        coarse = np.arange(0, t[-1] + 0.2, 1 / min(max(20 * swing, 20), 400))
    slow = _factors(paths, np.array([fc]), coarse, waves, direction, strength=level)[..., 0] if waves is not None and len(paths) else None
    knots = np.geomspace(max(freq[1], 10.0), freq[-1], 200)
    gains = paths.gains(knots, waves=False)                                                # (frequencies, paths)
    y, over = np.zeros(total), 8
    for p in range(len(paths)):
        g = np.interp(freq, knots, gains[:, p].real) + 1j * np.interp(freq, knots, gains[:, p].imag)
        fine = np.zeros(over * size // 2 + 1, complex)
        fine[:len(spec)] = spec * g
        fine[len(spec) - 1] *= 0.5
        z = np.fft.ifft(np.concatenate([2 * fine, np.zeros(over * size // 2 - 1)]) * over) if slow is not None else np.fft.irfft(fine, over * size) * over
        at = (t * (1 + shift[p]) - tau[p]) * rate * over
        inside = (at >= 0) & (at < (n + 64) * over)
        v = np.interp(at, np.arange(len(z)), z, left=0, right=0) * inside
        if slow is not None:
            v = (v * np.interp(t, coarse, slow[:, p])).real
        y += v
    return y
