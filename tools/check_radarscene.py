"""Checks of the radar of propagon.radarscene and the moving bodies of propagon.movers (7.4).

    python tools/check_radarscene.py shapes     # round bodies, rods and a rotor blade against finer methods
    python tools/check_radarscene.py radar      # a body alone and over a floor: size, place and speed of its echoes
    python tools/check_radarscene.py turning    # rolling wheels and rotors: their fastest points and their flashes
    python tools/check_radarscene.py people     # walks recorded at 60 GHz (downloads 12 files of 26 MB)
    python tools/check_radarscene.py drones     # calibrated drones and people at 77 GHz (downloads 1.5 GB)

Each prints a table and, with ``--json FILE``, updates its entry in the file. ``--web FILE`` writes the data of the
website's page instead, from the benchmark file and one recorded walk.

Recordings (both CC BY 4.0, downloaded, not copied into Propagon):

* people: H. Sevinc and L. Seyfi, Konya Technical University, "FMCW radar dataset for human activity
  recognition", Zenodo, doi:10.5281/zenodo.25006900 (IWR6843ISK radar, 10 people);
* drones: A. Karlsson et al., Saab, "Radar measurements on drones, birds and humans with a 77 GHz FMCW
  sensor", Zenodo, doi:10.5281/zenodo.5896641 (Saab SIRS 1600, with a corner reflector of 100 m^2).

The beam of the 60 GHz radar is 6 dB down at 55 degrees to the side and 20 degrees up or down (its maker's figures).
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

import propagon as pg
from propagon import fullwave as fw
from propagon import movers, radarscene
from propagon.radar import _basis

CACHE = Path.home() / ".cache" / "propagon" / "radarscene"
PEOPLE = "https://zenodo.org/api/records/25006900/files/raw_adc_{}.zip/content"
DRONES = "https://zenodo.org/api/records/5896641/files/data.mat/content"
WALKS = ("P01_Walking0", "P01_Walking1", "P01_Walking2", "P01_Walking3", "P02_Walking0", "P02_Walking1", "P03_Walking0",
         "P03_Walking1", "P04_Walking0", "P01_Running0", "P01_Running1", "P04_Running0")


def dB(x):
    return 10 * np.log10(x)


# --------------------------------------------------------------------------- #
# shapes
# --------------------------------------------------------------------------- #
def echo(shape, src, obs, fc, R):
    """Scattering matrices ``(K, 2, 2)`` of a shape, phase and distances from its centre."""
    k = 2 * np.pi * fc / pg.geometry.SPEED_OF_LIGHT
    B1, B2 = _basis(src / R), _basis(obs / R)
    S = np.zeros((len(src), 2, 2), complex)
    for j in range(2):
        x, F = shape.glints(src, obs, B1[:, j].astype(complex), fc, 10.0)
        r1, r2 = np.linalg.norm(src[:, None] - x, axis=2), np.linalg.norm(obs[:, None] - x, axis=2)
        S[:, :, j] = np.einsum("krc,kc->kr", B2, (F * (R * R / (r1 * r2) * np.exp(-1j * k * (r1 + r2 - 2 * R)))[..., None]).sum(1))
    return S


def shapes(args):
    out = {}
    # 1. highlights of round bodies against physical optics on a fine mesh, transmitter and receiver apart
    fc, rng = 20e9, np.random.default_rng(1)
    ball = fw.shapes.sphere(1.0, 2 * np.sqrt(np.pi) / 150)
    for name, body, R in (("ellipsoid, far", movers.Ellipsoid((0.3, 0.2, 0.4)), 1e4), ("ellipsoid, 1.5 m", movers.Ellipsoid((0.3, 0.2, 0.4)), 1.5),
                          ("round box, 1.5 m", movers.RoundBox((0.4, 0.3, 0.5), (3, 2.5)), 1.5)):
        d = rng.normal(size=(12, 3))
        q = d / np.linalg.norm(d, axis=1)[:, None] + 0.5 * rng.normal(size=(12, 3))
        src, obs = R * d / np.linalg.norm(d, axis=1)[:, None], R * q / np.linalg.norm(q, axis=1)[:, None]
        v = ball.vertices * body.semi
        S0 = pg.radar.rcs((v / body.gauge(v)[:, None], ball.faces), fc, source=src, observer=obs, reference=np.zeros(3))
        S = echo(body, src, obs, fc, R)
        e = np.linalg.norm(S - S0, axis=(1, 2)) / np.linalg.norm(S0, axis=(1, 2))
        out[name] = dict(relative_difference_median=round(float(np.median(e)), 3), largest=round(float(e.max()), 3))
        print(f"{name:18s} against a mesh of {len(ball.faces)} triangles: median {np.median(e):.3f}, largest {e.max():.3f} of the field")
    # 2. rods against the exact solver, seen from the side (90 degrees) and 5 to 30 degrees beside it
    fc = 3e9
    lam = pg.wavelength(fc)
    th = np.radians(np.arange(60, 91, 5))
    d = np.stack([np.sin(th), 0 * th, np.cos(th)], 1)
    for a, L, h in ((0.05, 6, 0.035), (0.3, 5, 1 / 9)):
        s = fw.Model(fw.cylinder(a * lam, L * lam, h * lam)).solve(fc, incident=-d).scattering(d)
        s = s[np.arange(len(d)), np.arange(len(d))]
        S = echo(movers.Rod(L * lam, a * lam), 200 * d, 200 * d, fc, 200.0)
        q = np.abs(dB(np.abs(S[-1].diagonal()) ** 2) - dB(np.abs(s[-1].diagonal()) ** 2))
        out[f"rod, radius {a} wavelengths"] = dict(from_the_side_db=q.round(2).tolist())
        print(f"rod of radius {a} wavelengths: {q[0]:.2f} dB (field along the rod) and {q[1]:.2f} dB (across) from the exact solver")
    # 3. a turning metal blade, seen 12 degrees from below
    blade = movers.rotor_blade(0.114, 0.109)
    az, el = np.radians(np.arange(0, 180.1, 1.5)), np.radians(-12)
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), 0 * az + np.sin(el)], 1)
    for ghz in (10, 24):
        m = fw.Model(fw.shapes.refine(fw.Body(blade.vertices, blade.faces), pg.wavelength(ghz * 1e9) / 9))
        s = m.solve(ghz * 1e9, incident=-d).scattering(d)[np.arange(len(d)), np.arange(len(d))]
        S = echo(blade, 400 * d, 400 * d, ghz * 1e9, 400.0)
        row = {}
        for j, pol in enumerate("VH"):
            x, y = np.abs(s[:, j, j]) ** 2, np.abs(S[:, j, j]) ** 2
            row[pol] = dict(flash_db=round(float(dB(y.max() / x.max())), 1), mean_over_a_turn_db=round(float(dB(y.mean() / x.mean())), 1))
        out[f"rotor blade at {ghz} GHz"] = row
        print(f"rotor blade at {ghz} GHz: difference of the flash {row['V']['flash_db']} (V) and {row['H']['flash_db']} dB (H), of the "
              f"mean over a turn {row['V']['mean_over_a_turn_db']} and {row['H']['mean_over_a_turn_db']} dB ({m.n_unknowns} unknowns)")
    return out


# --------------------------------------------------------------------------- #
# radar
# --------------------------------------------------------------------------- #
def radar(args):
    out = {}
    a = 0.1
    # 1. a metal ball in the open: radar equation, place, speed and direction
    err, places = [], []
    for i, (p, v) in enumerate((((12.34, 3.0, 0.2), (-3.21, 0.5, 0)), ((25.0, -8.0, 1.0), (4.0, 2.0, 0)), ((6.0, 0.5, -0.5), (-7.5, 0, 0)))):
        r = radarscene.Radar.automotive()
        d = r.record(movers.mover(movers.Ellipsoid((2 * a,) * 3), position=p, velocity=v), frames=1, seed=i)
        t = float(d.times[0].mean())
        x = np.array(p) + t * np.array(v)
        R = np.linalg.norm(x)
        quiet = r.record(movers.mover(movers.Ellipsoid((2 * a,) * 3), position=p, velocity=v), frames=1, noise=False)
        want = r.snr_db(R, dB(np.pi * a ** 2)) + dB(r.noise_power / (r.n_samples * r.n_chirps)) + 20 * np.log10(R / (R - a))
        err.append(float(dB(np.mean(np.abs(quiet.samples) ** 2)) - want))
        q = d.detections()[0]
        places.append((q["range_m"] - (R - a), q["speed"] + float(x @ v) / R, q["azimuth_deg"] - np.degrees(np.arctan2(x[1], x[0]))))
    P = np.abs(places).max(0)
    out["metal ball"] = dict(radar_equation_db=round(max(map(abs, err)), 3), distance_m=round(float(P[0]), 3), speed_m_s=round(float(P[1]), 3),
                             azimuth_deg=round(float(P[2]), 2))
    print(f"metal ball: {max(map(abs, err)):.3f} dB from the radar equation; distance within {P[0] * 100:.1f} cm (cells of 30 cm), speed within "
          f"{P[1]:.3f} m/s (cells of 0.15 m/s), azimuth within {P[2]:.1f} degrees")
    # 2. an ellipsoid over a concrete floor: each of the four echoes against radar_echoes with a fine mesh
    fc, half = 24e9, np.array([0.25, 0.2, 0.3])
    k = 2 * np.pi * fc / pg.geometry.SPEED_OF_LIGHT
    rt = pg.RayTracer(pg.Scene(ground_material="concrete"))
    s = fw.shapes.sphere(1.0, 0.05)
    kept, deposit = [], radarscene.Radar._deposit

    def spy(self, grid, t, A, length, speed, u1, u2):
        kept.append((complex(A.sum() * np.exp(-1j * k * length.mean())), float(length.mean())))
        return deposit(self, grid, t, A, length, speed, u1, u2)
    level, phase = [], []
    radarscene.Radar._deposit = spy
    try:
        for pol in "VH":
            for pos in ((6, 0.5, 1.0), (9, -1, 1.6), (12, 2, 0.8)):
                kept.clear()
                r = radarscene.Radar(fc=fc, bandwidth=1e6, n_samples=4, n_chirps=1, position=(0, 0, 0.9), polarization=pol, power_dbm=30.0)
                r.record(movers.mover(movers.Ellipsoid(2 * half), position=pos), frames=1, tracer=rt, noise=False)
                e = pg.radar.radar_echoes(rt, r.position, [r.position], pg.objects.mesh_object(s.vertices * half, s.faces, position=pos), fc,
                                          near_field=True)
                j = "VH".index(pol)
                old = [e.a[0, i, j, j] * np.exp(-2j * np.pi * fc * e.delay[0, i]) for i in np.argsort(e.delay[0])]
                new = [q[0] for q in sorted(kept, key=lambda q: q[1])]
                assert len(old) == len(new) == 4
                q = np.array(new) / np.array(old)
                level.append(np.abs(20 * np.log10(np.abs(q))).max())
                phase.append(np.abs(np.degrees(np.angle(q))).max())
    finally:
        radarscene.Radar._deposit = deposit
    out["over a floor"] = dict(largest_level_db=round(float(max(level)), 2), largest_phase_deg=round(float(max(phase)), 1))
    print(f"ellipsoid over a floor, four echoes each: at most {max(level):.2f} dB and {max(phase):.1f} degrees from radar_echoes with a mesh")
    return out


# --------------------------------------------------------------------------- #
# wheels and rotors
# --------------------------------------------------------------------------- #
def turning(args):
    out = {}
    fc = 77e9
    # a rolling wheel: its top moves at twice the speed of the car
    v = 6.0
    r = radarscene.Radar(fc=fc, bandwidth=500e6, n_samples=128, chirp_period=25e-6, n_chirps=512, position=(0, 0, 0.34), gain_dbi=10.0)
    c = movers.cyclist(v, position=(12, 0, 0), heading=180)
    c.parts = [p for p in c.parts if "spokes" in p.name]
    s = r.record(c, frames=16, noise=False).spectrogram(oversample=2)
    P = s.power.mean(0)
    edge = s.speed[P > 1e-2 * P.max()]
    top = v * (1 + 0.31 / 0.34)                                              # the spokes end 3 cm inside the tyre
    out["spokes of a bicycle"] = dict(speed=v, lowest=round(float(edge[0]), 2), highest=round(float(edge[-1]), 2), fastest_point=round(top, 2),
                                   slowest_point=round(2 * v - top, 2))
    print(f"spokes of a bicycle at {v} m/s: echo from {edge[0]:.2f} to {edge[-1]:.2f} m/s; their ends move at {2 * v - top:.2f} to {top:.2f} m/s")
    # a rotor: speed of the tips and time between two flashes
    rps, radius = 80.0, 0.11
    d = movers.multirotor(rotors=1, span=0.02, radius=radius, rpm=60 * rps, blade_material=None, roughness=0.0)
    d.parts = [p for p in d.parts if "blade" in p.name]
    r = radarscene.Radar(fc=24e9, bandwidth=200e6, n_samples=32, chirp_period=20e-6, n_chirps=8192, position=(-8, 0, -1.7), gain_dbi=10.0)
    x = r.record(d, frames=1, noise=False)
    s = x.spectrogram(window=64, hop=8, oversample=4)
    fast = s.power[:, np.abs(s.speed) > 0.5 * d.info["tip_speed"]].sum(1)
    f = np.fft.rfftfreq(len(fast) * 8, s.time[1] - s.time[0])
    A = np.abs(np.fft.rfft((fast - fast.mean()) * np.hanning(len(fast)), len(fast) * 8))
    use = (f > 100) & (f < 250)
    rate = f[use][np.argmax(A[use])]
    m = s.power.max(0)
    lim = np.abs(s.speed[m > 1e-2 * m.max()]).max()
    out["rotor"] = dict(tip_speed=round(d.info["tip_speed"], 1), highest_speed_of_the_echo=round(float(lim), 1), flashes_per_second=round(float(rate), 1),
                        blade_passes_per_second=2 * rps)
    print(f"rotor: echo up to {lim:.1f} m/s, blade tips at {d.info['tip_speed']:.1f} m/s; {rate:.1f} flashes per second, {2 * rps:.0f} blade passes")
    return out


# --------------------------------------------------------------------------- #
# people at 60 GHz
# --------------------------------------------------------------------------- #
class Remote(io.RawIOBase):
    """A file on a server, read in ranges."""

    def __init__(self, url):
        self.url, self.at, self.have = url, 0, (0, b"")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0 if whence == 0 else self.at if whence == 1 else self.size)
        return self.at

    def read(self, n=-1):
        n = self.size - self.at if n < 0 else min(n, self.size - self.at)
        first, data = self.have
        if n and not first <= self.at <= self.at + n <= first + len(data):
            last = min(self.size, self.at + max(n, 1 << 22)) - 1
            with urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{last}"}), timeout=120) as r:
                data = r.read()
            first = self.at
            self.have = first, data
        self.at += n
        return data[self.at - n - first:self.at - first]


def recording(name):
    """Samples ``(50, 128, 1, 4, 256)`` of one recording and the radar with its settings."""
    p = CACHE / f"{name}.bin"
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(Remote(PEOPLE.format(name[:3]))) as z:
            member = next(i for i in z.namelist() if i.endswith(f"adc_data_{name}_Raw_0.bin"))
            data = z.read(member)
        p.write_bytes(data)
    q = np.fromfile(p, "<i2").reshape(-1, 4).astype(np.float32)
    s = np.empty((len(q), 2), np.complex64)
    s[:, 0], s[:, 1] = q[:, 0] + 1j * q[:, 2], q[:, 1] + 1j * q[:, 3]
    return radarscene.RadarData.from_samples(s.reshape(50, 128, 1, 4, 256), sixty(), conjugate=True)


def sixty(**kw):
    """The radar of the recordings: 90 MHz per microsecond from 60 GHz, samples from 6 to 31.6 microseconds."""
    fc = 60e9 + 90e12 * 18.8e-6
    half = pg.wavelength(fc) / 2
    d = dict(fc=fc, bandwidth=2.304e9, n_samples=256, chirp_period=45e-6, sampling_share=25.6 / 45, n_chirps=128, frame_period=0.08,
             rx=np.outer(half * np.arange(4), [0, 1.0, 0]), position=(0, 0, 1.0), power_dbm=12.0, noise_figure_db=12.0, gain_dbi=7.0,
             beamwidth_deg=(110 / np.sqrt(2), 40 / np.sqrt(2)))
    d.update(kw)
    return radarscene.Radar(**d)


def smooth(x, n):
    return np.convolve(np.pad(x, (n // 2, n // 2), mode="edge"), np.ones(n) / n, "valid")[:len(x)]


def moving_power(data, near=0.6, far=9.0):
    """Power of everything that moves over time and distance, the noise taken off."""
    P, t, r = data.range_time(remove_static=True)
    ok = (r > near) & (r < far)
    return np.maximum(P[:, ok] - 2 * np.median(P[:, ok], 1, keepdims=True), 0), t, r[ok]


def way(data):
    """Distance and speed of the body for every frame, and the frames in which it walks at its full speed."""
    Q, t, r = moving_power(data)
    c = np.cumsum(Q, 1)
    middle = r[np.argmax(c >= 0.5 * c[:, -1:], 1)]
    s = data.spectrogram(remove_static=True, range_m=(0.6, 9.0))
    S = np.maximum(s.power - 2 * np.median(s.power, 1, keepdims=True), 0)
    C = np.cumsum(S, 1)
    v = np.where(c[:, -1] > 1e-5 * c[:, -1].max(), s.speed[np.argmax(C >= 0.5 * C[:, -1:], 1)], 0)
    v = smooth(np.clip(v, 0, 4), 9)
    k = np.flatnonzero((middle > 1.1) & (middle < 4.45) & (v > 0.75 * np.percentile(v, 90)))
    k = np.arange(k[0], k[-1] + 1)
    x = -np.cumsum(v) * data.radar.frame_period
    return t, x + np.median(middle[k] - x[k]), v, k


BINS = np.arange(-1.0, 4.01, 0.2)


def gait_numbers(data, v, k):
    """What the speeds of the echo look like: relative to the speed ``v`` of the body in the frames ``k``."""
    s = data.spectrogram(remove_static=True, range_m=(0.6, 9.0))
    S = np.maximum(s.power - 1.5 * np.median(s.power, 1, keepdims=True), 0)[k]
    S[S < 1e-4 * S.max(1, keepdims=True)] = 0                                # 40 dB below the strongest
    S /= S.sum(1, keepdims=True)
    hist = np.mean([np.histogram(s.speed / v[i], BINS, weights=p)[0] for i, p in zip(k, S)], 0)
    top = s.speed[np.argmax(np.cumsum(S, 1) >= 0.99, 1)]
    m = S @ s.speed
    a = top - smooth(top, 9)
    f = np.fft.rfftfreq(256, data.radar.frame_period)
    A = np.abs(np.fft.rfft(a * np.hanning(len(a)), 256)) * ((f > 1.0) & (f < 3.2))
    Q, _, r = moving_power(data)
    Q = Q[k] * (Q[k] > 1e-3 * Q[k].max(1, keepdims=True))
    Q /= Q.sum(1, keepdims=True)
    return dict(fastest=float(np.percentile(top / v[k], 90)), spread=float(np.median(np.sqrt((S * (s.speed - m[:, None]) ** 2).sum(1)) / v[k])),
                steps=float(f[np.argmax(A)]), depth=float(np.median(np.sqrt((Q * (r - (Q @ r)[:, None]) ** 2).sum(1)))), histogram=hist)


def people(args):
    out, keys = {}, ("fastest", "spread", "steps", "depth")
    print("recording       speed | fastest foot / body | spread of speeds / body | steps per second | depth (m)   (recorded, simulated)")
    H = {"walk": ([], []), "run": ([], [])}
    for n in WALKS if args.only is None else [w for w in WALKS if any(o in w for o in args.only)]:
        rec = recording(n)
        t, x, v, k = way(rec)
        a = gait_numbers(rec, v, k)
        style = "run" if "Run" in n else "walk"
        b = []
        for i, phase in enumerate((0.0, 0.27, 0.61)):
            w = movers.pedestrian(track=(t, np.c_[np.maximum(x, 0.3), 0 * x, 0 * x]), phase=phase, style=style)
            b.append(gait_numbers(rec.radar.record(w, frames=50, seed=i), v, k))
        b = {q: np.mean([y[q] for y in b], 0) for q in b[0]}
        H[style][0].append(a["histogram"])
        H[style][1].append(b["histogram"])
        out[n] = dict(speed=round(float(v[k].mean()), 2), **{q: [round(float(a[q]), 2), round(float(b[q]), 2)] for q in keys})
        print(f"{n:14s} {v[k].mean():6.2f} | " + " | ".join(f"{a[q]:.2f} {b[q]:.2f}" for q in keys), flush=True)
    for style, (a, b) in H.items():
        rows = [o for n, o in out.items() if ("Run" in n) == (style == "run")]
        if rows:
            m = {q: [round(float(np.mean([o[q][i] for o in rows])), 2) for i in (0, 1)] for q in keys}
            out[f"mean of the {style}s"] = m
            out[f"power over relative speed, {style}"] = dict(relative_speed=(0.5 * (BINS[1:] + BINS[:-1])).round(2).tolist(),
                                                              recorded=np.mean(a, 0).round(5).tolist(), simulated=np.mean(b, 0).round(5).tolist())
            print(f"mean of the {len(rows)} {style}s:", ", ".join(f"{q} {m[q][0]} {m[q][1]}" for q in keys))
    return out


# --------------------------------------------------------------------------- #
# drones and people at 77 GHz
# --------------------------------------------------------------------------- #
INCH, FC, PRF = 0.0254, 76.5e9, 17e3
# size from motor to motor, propeller (inches: diameter and way of one turn, from its type number), body, usual turns per minute
KINDS = {"D1": ("Matrice 200", dict(span=0.643, radius=8.5 * INCH, pitch=6 * INCH, body=(0.38, 0.24, 0.15), arm=0.015, motor=(0.04, 0.03)), 3400),
         "D2": ("Mavic 2 Pro", dict(span=0.354, radius=4.35 * INCH, pitch=4.3 * INCH, body=(0.21, 0.09, 0.08)), 5600),
         "D3": ("Phantom 3", dict(span=0.35, radius=4.7 * INCH, pitch=5 * INCH, body=(0.18, 0.18, 0.10)), 5600)}


def spectrum(x):
    """Speed spectra of ``x (looks, 256 chirps, cells)``, turned so that the body is at 0, relative to it."""
    S = (np.abs(np.fft.fft(x * np.hanning(256)[:, None], axis=1)) ** 2).sum(2)
    i = S.argmax(1)
    S = np.array([np.roll(q, -j) for q, j in zip(S, i)])
    return S / S[:, :1]


def outside(S):
    """Echo power more than 0.8 m/s from the body relative to the rest."""
    b = S[:, np.r_[0:7, -6:0]].sum(1)
    return dB(np.median((S.sum(1) - b) / b))


def measured():
    """Calibrated cross sections (m^2) and samples of every class between 10 and 60 m."""
    p = CACHE / "drones.npz"
    if not p.exists():
        raw = CACHE / "data.mat"
        if not raw.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            print("downloading 1.5 GB ...", flush=True)
            urllib.request.urlretrieve(DRONES, raw)
        np.savez(p, **_read_mat(raw))
    z = np.load(p)
    X, R, I = z["CR_X"], z["CR_R"], z["CR_I"]
    pk = (np.abs(X[:, 118:138, 2]) ** 2).mean(1)
    n = [i for i in range(1, 10) if (I == i).any()]
    r, q = np.array([np.median(R[I == i]) for i in n]), np.array([np.median(pk[I == i]) for i in n])
    out = {}
    for c in ("D1", "D2", "D3", "human_walk", "human_run"):
        X, R = z[c + "_X"], z[c + "_R"]
        ok = (R > 9.5) & (R < 60)
        P = (np.abs(X[ok, 118:138, 2]) ** 2).mean(1)
        out[c] = 100 * P / 10 ** np.interp(np.log10(R[ok]), np.log10(r), np.log10(q)), X[ok][:, :, 2:3]
    return out


def _read_mat(path):
    """The classes that are used here: samples ``(looks, 256 chirps, 5 cells)``, distance, number of the recording."""
    from scipy.io import loadmat
    d = loadmat(path)
    rows = d[next(k for k in d if not k.startswith("__"))]                   # kind, samples, distance, time, direction, edge of the scan
    out = {}
    for c in ("CR", "D1", "D2", "D3", "human_walk", "human_run"):
        got = [r for r in rows if str(r[0][0]) == c]
        ok = np.concatenate([np.ravel(r[5]) for r in got]) == 0
        out |= {c + "_X": np.concatenate([r[1] for r in got], 1).T.reshape(-1, 5, 256).transpose(0, 2, 1)[ok].astype(np.complex64),
                c + "_R": np.concatenate([np.ravel(r[2]) for r in got])[ok],
                c + "_I": np.concatenate([np.full(np.size(r[2]), i) for i, r in enumerate(got)])[ok]}
    return out


def simulated(make, looks, elevation, seed=0):
    """Cross sections and samples seen from random directions 30 m away."""
    rng = np.random.default_rng(seed)
    r = radarscene.Radar(fc=FC, bandwidth=160e6, n_samples=48, chirp_period=1 / PRF, n_chirps=256, power_dbm=30.0, sampling_share=0.5)
    s, X = [], []
    for i in range(looks):
        m, a, e = make(i, rng), rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(*elevation))
        r.position = m.centre(np.zeros(1))[0] + 30 * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), -np.sin(e)])
        x = r.record(m, frames=1, noise=False, seed=i, start=rng.uniform(0, 1)).samples[0, :, 0, 0]
        s.append((np.abs(x[118:138]) ** 2).mean() * (4 * np.pi) ** 3 * 30 ** 4 / r.wavelength ** 2)
        X.append(x)
    return np.array(s), np.array(X)


def drones(args):
    real, out = measured(), {}
    v = np.fft.fftshift(np.fft.fftfreq(256, 1 / PRF)) * pg.wavelength(FC) / 2
    out["speed"] = v.round(2).tolist()
    print("                 cross section, mean and median (dBsm) | echo beside the body (dB)   (recorded, simulated)")
    todo = {c: (n, lambda i, g, q=q, rpm=rpm: movers.multirotor(rpm=rpm * g.uniform(0.9, 1.1, 4), seed=i, **q), (2, 25)) for c, (n, q, rpm) in KINDS.items()}
    todo["human_walk"] = ("person walking", lambda i, g: movers.pedestrian(1.4, 1.75, phase=g.uniform()), (-1, 1))
    todo["human_run"] = ("person running", lambda i, g: movers.pedestrian(3.0, 1.75, phase=g.uniform()), (-1, 1))
    for c, (name, make, el) in todo.items():
        (s0, X0), (s1, X1) = real[c], simulated(make, args.looks, el)
        A, B = spectrum(X0), spectrum(X1)
        row = dict(mean_dbsm=[round(float(dB(s.mean())), 1) for s in (s0, s1)], median_dbsm=[round(float(dB(np.median(s))), 1) for s in (s0, s1)],
                   looks=[len(s0), len(s1)])
        if c[0] == "D":
            row |= dict(beside_the_body_db=[round(float(outside(S)), 1) for S in (A, B)],
                        spectrum_db=[np.fft.fftshift(dB(np.median(S, 0))).round(1).tolist() for S in (A, B)])
        out[name] = row
        print(f"{name:15s}", "  ".join(f"{q}: {row[q][0]} {row[q][1]}" for q in row if q.endswith(("dbsm", "body_db"))), flush=True)
    return out


def web(args):
    """Data for the website: the shares and spectra of the benchmark file, and one walk next to its simulation."""
    d = json.loads(Path(__file__).resolve().parents[1].joinpath("docs", "fullwave-radar-benchmark.json").read_text())
    name = "P01_Walking2"
    rec = recording(name)
    t, x, v, k = way(rec)

    def pictures(data):
        s = data.spectrogram(remove_static=True, range_m=(0.6, 9.0), oversample=2)
        use = (s.speed > -2) & (s.speed < 5)
        S = s.power - np.median(s.power, 1, keepdims=True)
        S = dB(np.maximum(S / S.max(1, keepdims=True), 1e-4))[:, use]
        P, _, r = data.range_time(remove_static=True)
        near = (r > 0.5) & (r < 6.5)
        P = np.maximum(P[:, near] - np.median(P, 1, keepdims=True), 0)
        P = dB(np.maximum(P / np.maximum(P.max(1, keepdims=True), 1e-30), 1e-4))
        return S, s.speed[use], P, r[near]
    S0, speed, P0, r = pictures(rec)
    best = None
    for phase in np.arange(0, 1, 1 / 12):                                    # the moment of the stride at the start is not known
        w = movers.pedestrian(track=(t, np.c_[np.maximum(x, 0.3), 0 * x, 0 * x]), phase=phase)
        S, _, P, _ = pictures(rec.radar.record(w, frames=50))
        c = np.corrcoef(S[k].ravel(), S0[k].ravel())[0, 1]
        if best is None or c > best[0]:
            best = c, S, P
    whole = lambda a: np.round(a[k]).astype(int).T.tolist()                                            # noqa: E731
    w = d["people"]["power over relative speed, walk"]
    out = dict(source="People: H. Sevinc and L. Seyfi, Konya Technical University, doi:10.5281/zenodo.25006900, CC BY 4.0. Drones: "
                      "A. Karlsson et al., Saab, doi:10.5281/zenodo.5896641, CC BY 4.0. Processed with Propagon: spectra, averages.",
               walks=dict(relative_speed=w["relative_speed"], recorded=w["recorded"], simulated=w["simulated"]),
               example=dict(name=name, time=(t[k] - t[k[0]]).round(3).tolist(), speed=speed.round(3).tolist(), range=r.round(3).tolist(),
                            recorded=[whole(S0), whole(P0)], simulated=[whole(best[1]), whole(best[2])]),
               drones=dict(speed=d["drones"]["speed"], **{n: d["drones"][n]["spectrum_db"] for n in ("Matrice 200", "Mavic 2 Pro", "Phantom 3")}))
    args.web.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"{args.web}: {args.web.stat().st_size} bytes, the pictures correlate with {best[0]:.2f}")
    return None


def main():
    parts = dict(shapes=shapes, radar=radar, turning=turning, people=people, drones=drones)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="*", default=[], help=", ".join(parts))
    p.add_argument("--json", type=Path)
    p.add_argument("--web", type=Path, help="write the data file of the website")
    p.add_argument("--only", nargs="*", help="people: names of recordings")
    p.add_argument("--looks", type=int, default=60, help="drones: simulated looks per class")
    args = p.parse_args()
    if args.web:
        web(args)
        return
    for name in args.part or parts:
        t = time.time()
        print(f"\n{name}\n{'-' * len(name)}")
        res = parts[name](args)
        print(f"({time.time() - t:.0f} s)")
        if args.json:
            old = json.loads(args.json.read_text()) if args.json.exists() else {}
            old[name] = res
            args.json.write_text(json.dumps(old, indent=1) + "\n")


if __name__ == "__main__":
    main()
