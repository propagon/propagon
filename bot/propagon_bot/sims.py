"""The simulations behind the bot. Each function runs in a worker process, writes pictures and files into ``folder``
and returns ``{"text", "photo", "files", ...}``."""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np

import propagon as pg

from . import tiles
from .texts import head, stats

# carrier in GHz -> (bandwidth in Hz, radiated power in dBm): typical values, named under every result
BANDS = {"3.5": (100e6, 55.0), "7": (200e6, 57.0), "28": (400e6, 60.0), "140": (2e9, 60.0)}
RADIUS = 250.0                    # metres around a pin
MAX_BUILDINGS = 900
CACHE_FILES = 300
# the colors of the website
BG, INK, MUTE, FILL, LINE = "#000000", "#f2f4f7", "#9aa3ae", "#1a1e25", "#24282e"
SERIES = ("#3d7bff", "#e76624", "#00a888")
RAMP = ("#0b2154", "#12358f", "#2257d8", "#3d7bff", "#7ba6ff", "#b9d0ff", "#f2f4f7")
LOOK = Path(__file__).parent / "look"
OSM = "OpenFreeMap © OpenMapTiles, data from OpenStreetMap"


class Problem(Exception):
    """Something the person can fix; the text is shown to them."""


# --------------------------------------------------------------------------- #
# maps
# --------------------------------------------------------------------------- #
def _map_text(lat: float, lon: float, radius: float) -> str:
    """OpenStreetMap buildings around a point. Requests are rounded to about 100 m, so the map servers never get
    the exact position and nearby requests share one download."""
    from propagon.scene import OVERPASS_MIRRORS, overpass_post, overpass_query
    la, lo = round(lat, 3), round(lon, 3)
    cache = Path(os.environ.get("BOT_CACHE") or Path.home() / ".cache" / "propagon-bot")
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"{la:+.3f}_{lo:+.3f}_{radius:.0f}.json"
    if f.exists() and time.time() - f.stat().st_mtime < 30 * 86400:
        return f.read_text(encoding="utf-8")
    own, text = os.environ.get("BOT_OVERPASS_URL"), None
    if not own:
        try:
            text = tiles.fetch(la, lo, radius + 90, os.environ.get("BOT_TILES_URL") or tiles.INDEX)
        except (OSError, ValueError, KeyError, IndexError, EOFError) as e:
            print("map tiles:", type(e).__name__, e, file=sys.stderr)
    if text is None:
        try:
            text = overpass_post(overpass_query(la, lo, radius + 90), url=own or OVERPASS_MIRRORS[0],
                                 mirrors=() if own else None, retries=1, timeout=30)
            json.loads(text)
        except (RuntimeError, ValueError):
            raise Problem("The public map servers are busy right now. Please try again in a minute.") from None
    part = f.with_suffix(f".{os.getpid()}.part")
    part.write_text(text, encoding="utf-8")
    part.replace(f)
    for old in sorted(cache.glob("*.json"), key=lambda p: p.stat().st_mtime)[:-CACHE_FILES]:
        old.unlink(missing_ok=True)
    return text


def _scene(lat: float, lon: float, radius: float, shrink=False):
    """The buildings around a point. ``shrink`` returns (scene, radius) and takes a smaller area in a dense old town."""
    b = radius + 40
    try:
        scene = pg.from_osm(_map_text(lat, lon, radius), origin=(lat, lon), bbox=(-b, -b, b, b))
    except ValueError:                                                       # no building at all
        scene = pg.Scene(origin=(lat, lon))
    if shrink:
        far = np.sort([np.abs(q.footprint.mean(0)).max() for q in scene.buildings])
        if len(far) > MAX_BUILDINGS:
            radius = max(60.0, 10.0 * math.floor((far[MAX_BUILDINGS - 1] - 40) / 10))
            scene.remove(*[k for k, q in enumerate(scene.buildings) if np.abs(q.footprint.mean(0)).max() > radius + 40])
        return scene, radius
    if scene.n_buildings > MAX_BUILDINGS:
        raise Problem(f"There are {scene.n_buildings} buildings around this place, more than one job here can trace. "
                      "Propagon on your own computer has no such limit: pip install propagon")
    return scene


def _mast(scene, x=0.0, y=0.0):
    """An antenna at a spot: 3 m above the roof there, or on a pole of 10 m."""
    i = int(scene.inside([[x, y, 0.5]])[0]) if scene.n_buildings else -1
    if i >= 0:
        top = scene.buildings[i].top
        return np.array([x, y, top + 3.0]), f"on the roof there, {top + 3:.0f} m above the street"
    return np.array([x, y, 10.0]), "on a 10 m pole there"


def _roof_near(scene, reach=150.0):
    """The roof close by with the usual height of a city site, for a base station near a walking person."""
    c = pg.roof_candidates(scene, min_height=8.0) if scene.n_buildings else np.zeros((0, 3))
    c = c[np.hypot(c[:, 0], c[:, 1]) <= reach]
    if len(c):
        c = c[np.argmin(np.abs(c[:, 2] - 30.0))]
        return c, f"on a roof {math.hypot(c[0], c[1]):.0f} m from where you started, {c[2]:.0f} m high"
    return np.array([0.0, 0.0, 10.0]), "on a 10 m pole where you started"


# --------------------------------------------------------------------------- #
# pictures
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in LOOK.glob("*.ttf"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
        "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": LINE, "grid.color": LINE,
        "axes.titlecolor": MUTE, "font.family": "Barlow", "axes.titleweight": 500, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 12, "axes.titlesize": 12, "legend.frameon": False, "axes.axisbelow": True})
    return plt


def _spaced(fig, x, y, text, size, color, weight=500, gap=0.14, right=False):
    """Capitals with the wide spacing of the website; ``x`` and ``y`` in inches."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D
    font, at, parts = FontProperties(family="Barlow", weight=weight), 0.0, []
    wide = lambda s: TextPath((0, 0), s, 100, prop=font).get_extents().x1                   # noqa: E731
    for c in text:
        parts.append((at, c))
        at += wide(c + "|") - wide("|") + 100 * gap
    x -= (at - 100 * gap) * size / 7200 if right else 0
    for a, c in parts:
        if c != " ":
            fig.add_artist(PathPatch(TextPath((a, 0), c, 100, prop=font), fc=color, lw=0, transform=Affine2D().scale(
                size / 7200).translate(x, y) + fig.dpi_scale_trans))


def _save(fig, folder, foot="", cap="", title=""):
    """Puts the header of the website above the plot, a line below it, and saves the picture."""
    from matplotlib.lines import Line2D
    w, h = fig.get_size_inches()
    top, low, side = 1.62, 0.3, 0.26
    tall = h + top + low
    boxes = [(a, a.get_position(original=True)) for a in fig.axes]
    fig.set_size_inches(w, tall)
    for a, b in boxes:
        a.set_position([b.x0, (b.y0 * h + low) / tall, b.width, b.height * h / tall])
    inch, y = fig.dpi_scale_trans, tall - 0.42
    k, mx, my = 0.0094, side, y - 0.012                                      # the mark: 20 units wide, 18.5 high
    for xy, lw in (([(0, 0), (10, 18.5), (20, 0)], 1.8), ([(5, 0)] + [(10 - 5 * math.cos(t), 5 * math.sin(t))
                    for t in np.linspace(0, math.pi, 24)], 1.5)):
        q = np.array(xy) * k + [mx, my]
        fig.add_artist(Line2D(q[:, 0], q[:, 1], color=INK, lw=lw, solid_capstyle="round", solid_joinstyle="round", transform=inch))
    _spaced(fig, side + 0.3, y, "PROPAGON", 12.5, INK, 600, 0.3)
    _spaced(fig, side, y - 0.52, cap, 9.5, MUTE)
    fig.text(side, y - 0.9, title, color=INK, fontsize=25, fontweight=600, transform=inch)
    fig.add_artist(Line2D([side, w - side], [0.42] * 2, color=LINE, lw=1, transform=inch))
    fig.text(side, 0.17, foot or "Powered by JuliaSpace LLC", color=MUTE, fontsize=9, transform=inch)
    fig.text(w - side, 0.17, "propagon.github.io", color=MUTE, fontsize=9, ha="right", transform=inch)
    fig.savefig(os.path.join(folder, "plot.png"), dpi=150)
    return "plot.png"


def _city(ax, scene, half):
    from matplotlib.collections import PolyCollection
    if scene.n_buildings:
        ax.add_collection(PolyCollection([b.footprint for b in scene.buildings], facecolor=FILL, edgecolor="#4a5260",
                                         linewidth=0.5, zorder=3))
    ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal", xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)
    bar = next(b for b in (500, 200, 100, 50, 20) if b <= 0.6 * half)
    x0, y0 = -0.95 * half, -0.94 * half
    t = ax.plot([x0, x0 + bar], [y0, y0], color=INK, lw=2.5, zorder=9)[0]
    n = ax.text(x0, y0 + 0.025 * half, f"{bar} m", color=INK, fontsize=9.5, zorder=9)
    _halo(t, n)


def _halo(*artists):
    from matplotlib import patheffects
    for a in artists:
        a.set_path_effects([patheffects.withStroke(linewidth=a.get_linewidth() + 2.5 if hasattr(a, "get_linewidth")
                                                   else 3, foreground=BG)])


def _mark(ax, x, y, text, color, half):
    ax.plot([x], [y], "o", ms=11, mfc=color, mec=BG, mew=2, zorder=8)
    side = "right" if x > 0.6 * half else "left"
    t = ax.text(x + (-1 if side == "right" else 1) * 0.045 * half, y, text, ha=side, va="center", fontsize=10.5,
                fontweight=600, zorder=9)
    _halo(t)


def coverage_map(sites, x, y, points=350, **kw):
    """:func:`propagon.coverage_map` a few rows at a time, which needs a fraction of the memory."""
    if kw.get("method", "raytrace") != "raytrace" or len(x) * len(y) <= points:
        return pg.coverage_map(sites, x, y, **kw)
    if kw.get("tracer") is None:                                             # one tracer for all rows
        own = ("scene", "method", "scenario", "bandwidth", "noise_figure_db", "z", "fc", "tx_pol", "heights", "seed",
               "hybrid", "tracer")
        kw["tracer"] = pg.RayTracer(kw["scene"], **{k: v for k, v in kw.items() if k not in own})
        kw = {k: v for k, v in kw.items() if k in own}
    parts = [pg.coverage_map(sites, x, rows, **kw) for rows in np.array_split(y, -(-len(x) * len(y) // points))]
    whole = parts[0]
    for name in ("gain_db", "los", "delay_spread", "angular_spread"):
        setattr(whole, name, np.concatenate([getattr(p, name) for p in parts], axis=1))
    whole.y = np.asarray(y, float)
    return whole


# --------------------------------------------------------------------------- #
# coverage around a pin, and the map behind a live location
# --------------------------------------------------------------------------- #
def coverage(folder, lat, lon, ghz="3.5", live=False):
    bw, power = BANDS[ghz]
    scene, radius = _scene(lat, lon, RADIUS, shrink=True)
    mast, where = _roof_near(scene) if live else _mast(scene)
    x = np.linspace(-radius, radius, 51 if scene.n_buildings > 250 else 63)
    tracer = pg.RayTracer(scene, max_depth=1 if scene.n_buildings > 250 else 2)
    cov = coverage_map(pg.Site(mast, power), x, x, fc=float(ghz) * 1e9, scene=scene, tracer=tracer, bandwidth=bw)
    rx, los, se = cov.best_rx_dbm, cov.los[0], cov.spectral_efficiency()
    out = np.isfinite(rx) | np.isneginf(rx)
    if not out.any():
        raise Problem("There is no street or open ground around this place on the map.")
    good = rx >= -100
    share = float((good & out).sum() / out.sum())
    seen = float(los[out].mean())

    from matplotlib.colors import LinearSegmentedColormap
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 6.05))
    fig.subplots_adjust(0.036, 0.05, 0.826, 0.99)
    im = ax.pcolormesh(x, x, np.where(out, np.maximum(rx, -130), np.nan), vmin=-110, vmax=-30, shading="nearest",
                       cmap=LinearSegmentedColormap.from_list("blue", RAMP), zorder=1)
    _city(ax, scene, radius)
    _mark(ax, mast[0], mast[1], "Base station", SERIES[1], radius)
    if live:
        _mark(ax, 0, 0, "Start", INK, radius)
    cb = fig.colorbar(im, cax=fig.add_axes([0.85, 0.05, 0.02, 0.94]), extend="both")
    cb.outline.set_visible(False)
    cb.set_label("Received power (dBm)")
    photo = _save(fig, folder, OSM, f"RAY TRACED · {ghz} GHz", "THE SIGNAL ON YOUR WALK" if live else "COVERAGE MAP")
    lines = [head(f"Coverage · {ghz} GHz"), f"Antenna {where}.",
             stats((f"{100 * share:.0f} %", "of the streets get −100 dBm or more"),
                   (f"{100 * seen:.0f} %", "see the antenna directly"),
                   (_rate(np.nanmedian(se[out]) * bw), "or more at half of the places, alone in the cell")),
             f"<i>{scene.n_buildings} buildings, up to {tracer.max_depth} reflection{'s' * (tracer.max_depth > 1)} and "
             f"corners, {power:.0f} dBm radiated, {_hz(bw)} wide</i>"]
    if radius < RADIUS:
        lines.append(f"The houses stand close here, so the map shows {2 * radius:.0f} m instead of {2 * RADIUS:.0f} m.")
    if not scene.n_buildings:
        lines.append("OpenStreetMap has no buildings here, so this is open ground.")
    res = dict(text="\n".join(lines), photo=photo, files=[])
    if live:
        g = np.where(np.isfinite(rx), np.round(rx, 1), np.where(out, -200.0, 999.0))
        res["grid"] = dict(lat=lat, lon=lon, ghz=ghz, half=radius, rx=g.tolist(), los=los.astype(int).tolist(),
                           mast=[float(v) for v in mast], where=where, rate=np.nan_to_num(se * bw / 1e6).round(1).tolist())
    return res


def _rate(bps):
    return f"{bps / 1e9:.1f} Gbit/s" if bps >= 1e9 else f"{bps / 1e6:.0f} Mbit/s"


def _hz(b):
    return f"{b / 1e9:g} GHz" if b >= 1e9 else f"{b / 1e6:g} MHz"


# --------------------------------------------------------------------------- #
# one link between two pins
# --------------------------------------------------------------------------- #
def link(folder, a, b, ghz="3.5"):
    """``a``: (lat, lon) of the base station, ``b``: of the phone."""
    from propagon.scene import enu_from_latlon, latlon_from_enu
    bw, power = BANDS[ghz]
    d = np.asarray(enu_from_latlon(b[0], b[1], tuple(a)), float).ravel()[:2]
    dist = float(np.hypot(*d))
    if dist > 800:
        raise Problem(f"The two places are {dist / 1000:.1f} km apart. Buildings are traced up to 800 m; for longer "
                      "links use a 3GPP model, for example /sim uma 3.5 2000")
    if dist < 3:
        raise Problem("The two places are the same. Send a second pin a little further away.")
    mid = [float(np.ravel(v)[0]) for v in latlon_from_enu(d[0] / 2, d[1] / 2, tuple(a))]
    radius = max(120.0, dist / 2 + 80)
    scene = _scene(mid[0], mid[1], radius)
    mast, where = _mast(scene, -d[0] / 2, -d[1] / 2)
    ue = np.array([d[0] / 2, d[1] / 2, 1.5])
    home = scene.n_buildings > 0 and int(scene.inside([ue])[0]) >= 0
    p = pg.RayTracer(scene, max_depth=2, refraction=home).trace(mast, ue[None], float(ghz) * 1e9)
    v = p.valid[0]
    if not v.any():
        raise Problem(f"No signal gets from the first pin to the second at {ghz} GHz: buildings block every path with "
                      "up to 2 reflections. Try a lower frequency or another place.")
    gain = p.path_gain()[0]
    gdb = 10 * np.log10(np.maximum(gain[v], 1e-30))
    order = np.argsort(-gdb)
    keep = order[gdb[order] > gdb.max() - 30]
    loss = -float(p.gain_db()[0])
    rx = power - loss
    snr = rx - (-174 + 10 * math.log10(bw) + 7)
    rate = min(0.6 * math.log2(1 + 10 ** (snr / 10)), 7.4) * bw

    plt = _plt()
    from matplotlib.lines import Line2D
    fig, (ax, ay) = plt.subplots(2, 1, figsize=(7.2, 9.6), height_ratios=(2.6, 1))
    fig.subplots_adjust(0.1, 0.09, 0.964, 0.985, hspace=0.08)
    half = radius
    _city(ax, scene, half)
    kinds = {0: ("Direct", SERIES[0]), 1: ("Reflected", SERIES[1])}
    other = ("Around corners" if not home else "Around corners or through walls", SERIES[2])
    idx, used = np.nonzero(v)[0], {}
    rel = gdb - gdb.max()
    for j in keep[:25][::-1]:
        i = idx[j]
        q = p.points[0, i]
        q = q[np.isfinite(q[:, 0])]
        line = np.vstack([mast, q, ue]) if len(q) else np.vstack([mast, ue])
        lab, col = kinds.get(int(p.kind[0, i]), other)
        used[lab] = col
        ax.plot(line[:, 0], line[:, 1], color=col, lw=2, alpha=float(np.clip(1 + rel[j] / 40, 0.3, 1)), zorder=5)
    _mark(ax, *mast[:2], "Base station", INK, half)
    _mark(ax, *ue[:2], "Phone", INK, half)
    t = p.delay[0, v] * 1e9
    for j in keep:
        lab, col = kinds.get(int(p.kind[0, idx[j]]), other)
        used[lab] = col
        ay.plot([t[j], t[j]], [-32, rel[j]], color=col, lw=2)
        ay.plot([t[j]], [rel[j]], "o", ms=8, mfc=col, mec=BG, mew=1.5)
    ay.set(ylim=(-32, 3), xlabel="Delay (ns)", ylabel="Power (dB)")
    ay.margins(x=0.08)
    ay.grid(axis="y")
    ax.legend(handles=[Line2D([], [], color=c, lw=2.5, label=k) for k, c in used.items()], loc="lower right",
              fontsize=9.5, frameon=True, facecolor=BG, edgecolor="none", framealpha=0.85).set_zorder(10)
    photo = _save(fig, folder, OSM, f"RAY TRACED · {ghz} GHz · {dist:.0f} m", f"{len(keep)} PATH{'S' * (len(keep) > 1)}, ONE LINK")
    with open(os.path.join(folder, "paths.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["delay_ns", "gain_db", "type", "interactions"])
        for j in keep:
            w.writerow([f"{t[j]:.3f}", f"{gdb[j]:.2f}", pg.raytrace.KIND_NAMES.get(int(p.kind[0, idx[j]]), "other"),
                        int(p.order[0, idx[j]])])
    sees = "in direct sight" if bool(p.los()[0]) else "not in direct sight"
    text = "\n".join([
        head(f"Link · {dist:.0f} m · {ghz} GHz"), f"Antenna {where}, phone {'inside a building' if home else 'on the street'}, {sees}.",
        stats((f"{loss:.1f} dB", "path loss"), (f"{rx:.0f} dBm", f"received, {snr:.0f} dB above the noise"),
              (_rate(rate), "alone in the cell"), (f"{float(p.delay_spread()[0]) * 1e9:.0f} ns", "delay spread")),
        f"<i>{power:.0f} dBm radiated, {_hz(bw)} wide</i>"])
    return dict(text=text, photo=photo, files=["paths.csv"])


# --------------------------------------------------------------------------- #
# a 3GPP channel
# --------------------------------------------------------------------------- #
def _channel(scenario, ghz, metres, seed, snapshots=True):
    fc = ghz * 1e9
    sim = pg.Simulation(scenario, fc=fc, seed=seed)
    h = float(getattr(pg.scenarios.get_scenario(scenario), "h_bs_default", 10.0))
    at = [metres, 0, 1.5]
    rx = pg.Receiver(pg.Track.linear(at, heading=90, **_walk(ghz))) if snapshots else pg.Receiver(position=at)
    return sim.run(pg.Transmitter(position=[0, 0, h]), rx), h


def _walk(ghz):
    """A walk of 20 wavelengths (2 m at most) at 3 km/h with 8 points per wavelength, enough to see every fade."""
    wave = 0.2998 / ghz
    return dict(distance=float(f"{min(2.0, 20 * wave):.3g}"), speed=3 / 3.6, spacing=float(f"{wave / 8:.3g}"))


def _profile(ch):
    """Power and delay (ns) of every path at the first position."""
    pw = (np.abs(ch.coeff[0]) ** 2).sum((0, 1))
    return pw, np.asarray(ch.delays)[0].reshape(-1, len(pw))[0] * 1e9


def channel(folder, scenario, ghz, metres, seed=1):
    ch, h = _channel(scenario, ghz, metres, seed)
    bw = 50e6                                                                # narrow enough to see single fades
    pw, tau = _profile(ch)
    H = np.asarray(ch.frequency_response(bw, 200))[:, :, 0, 0]
    G = 20 * np.log10(np.abs(H) + 1e-15)
    loss, ds = float(np.mean(ch.loss_db)), float(np.ravel(ch.rms_delay_spread())[0]) * 1e9
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    fig, (ax, ay) = plt.subplots(2, 1, figsize=(7.2, 7.6))
    fig.subplots_adjust(0.11, 0.115, 0.97, 0.94, hspace=0.42)
    rel = 10 * np.log10(np.maximum(pw, 1e-30) / pw.max())
    k = rel > -30
    ax.vlines(tau[k], -32, rel[k], color=SERIES[0], lw=2)
    ax.plot(tau[k], rel[k], "o", ms=8, mfc=SERIES[0], mec=BG, mew=1.5)
    ax.set(ylim=(-32, 3), xlabel="Delay (ns)", ylabel="Power (dB)", title="Power of every path")
    ax.grid(axis="y")
    m, w = np.median(G), _walk(ghz)
    im = ay.pcolormesh(np.linspace(0, w["distance"] / w["speed"], len(G)), np.linspace(-bw / 2e6, bw / 2e6, 200), (G - m).T,
                       vmin=-20, vmax=10, shading="auto", cmap=LinearSegmentedColormap.from_list("blue", (BG,) + RAMP))
    ay.set(xlabel="Time while walking at 3 km/h (s)", ylabel="Frequency (MHz)", title="Fading over time and frequency")
    cb = fig.colorbar(im, ax=ay, pad=0.02, extend="both")
    cb.outline.set_visible(False)
    cb.set_label("dB around the median")
    photo = _save(fig, folder, cap=f"{scenario} · {ghz:g} GHz · {metres:g} m", title=f"{k.sum()} PATH{'S' * int(k.sum() > 1)}, ONE LINK")
    ch.save(os.path.join(folder, "channel.npz"))
    code = (f'import propagon as pg\n\nsim = pg.Simulation("{scenario}", fc={ghz:g}e9, seed={seed})\n'
            f"tx = pg.Transmitter(position=[0, 0, {h:g}])\n"
            f"rx = pg.Receiver(pg.Track.linear([{metres:g}, 0, 1.5], heading=90, "
            f"distance={w['distance']:g}, speed=3 / 3.6, spacing={w['spacing']:g}))\n"
            "ch = sim.run(tx, rx)\n")
    state = str(ch.state).upper()
    text = (head(f"{scenario} · {ghz:g} GHz · {metres:g} m")
            + f"\n{'In' if state.startswith('LOS') else 'No'} direct sight ({state}) in this draw, seed {seed}.\n"
            + stats((f"{loss:.1f} dB", "path loss with shadowing"), (f"{ds:.0f} ns", "delay spread"),
                    (f"{len(pw)}", f"paths, antenna {h:g} m high"))
            + f"\n<pre><code class=\"language-python\">{code}</code></pre>")
    return dict(text=text, photo=photo, files=["channel.npz"])


# --------------------------------------------------------------------------- #
# a photo over the air
# --------------------------------------------------------------------------- #
def photo(folder):
    """Sends the pixels of a photo over a fading 5G link at three signal levels."""
    from PIL import Image, ImageOps
    from propagon import link as L
    Image.MAX_IMAGE_PIXELS = 30_000_000
    try:
        im = ImageOps.exif_transpose(Image.open(os.path.join(folder, "photo.in"))).convert("RGB")
    except Exception:
        raise Problem("I could not read this picture. Please send it as a photo.") from None
    im.thumbnail((176, 176))
    px = np.asarray(im)
    bits = np.unpackbits(px.reshape(-1))
    A, R, Qm = 3824, Fraction(1, 2), 4
    n = -(-len(bits) // A)
    tb = np.zeros((n, A), np.int8)
    tb.reshape(-1)[:len(bits)] = bits
    x = L.modulate(L.sch_encode(tb, R, 2 * A + 32, Qm).reshape(-1), "16qam").reshape(n, -1)
    rng = np.random.default_rng()
    h = np.sqrt(rng.exponential(1.0, (n, 1)))                                # one fade per block, known to the receiver
    noise = (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape)) / math.sqrt(2)
    shots = []
    for snr in (3, 10, 20):
        n0 = 10 ** (-snr / 10)
        y = x + math.sqrt(n0) * noise / h
        llr = np.stack([L.demodulate(y[i], "16qam", n0 / h[i, 0] ** 2) for i in range(n)])
        r = L.sch_decode(llr, A, R, Qm, max_iter=10)
        got = np.packbits(r.bits.reshape(-1)[:len(bits)].astype(np.uint8)).reshape(px.shape)
        shots.append((snr, float(np.mean(r.tb_ok)), got))
    plt = _plt()
    tall = px.shape[0] / px.shape[1]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, min(12.0, 7.0 * tall + 1.2)))
    fig.subplots_adjust(0.036, 0.05, 0.964, 0.95, wspace=0.04, hspace=0.12)
    for ax, (title, pic) in zip(axes.flat, [("Sent", px)] + [(f"{s} dB: {100 * ok:.0f} % of blocks arrive", g)
                                                             for s, ok, g in shots]):
        ax.imshow(pic, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    out = _save(fig, folder, cap="LDPC · 16QAM · FADING", title="YOUR PHOTO OVER 5G")
    text = (head("Your photo over a 5G link") + "\n"
            f"{len(bits) / 1000:.0f} kbit in {n} blocks with the LDPC code of 5G (rate 1/2, 16QAM), and a new fade for "
            "every block. The noisy stripes are blocks that a real network would send again.\n"
            + stats(*((f"{100 * ok:.0f} %", f"of the blocks arrive, signal {s} dB above the noise") for s, ok, _ in shots)))
    return dict(text=text, photo=out, files=[])


# --------------------------------------------------------------------------- #
# a setup file, like "propagon run setup.toml"
# --------------------------------------------------------------------------- #
ALLOWED = {
    "simulation": {"model", "scenario", "fc", "bandwidth", "seed"},
    "scene": {"city_grid", "location", "radius_m"},
    "raytrace": {"max_depth", "los", "reflection", "diffraction", "penetration", "ground", "refraction"},
    "tcsl": {"atmosphere", "delay_scaling", "apply_threshold", "los", "xpr_db"},
    "coverage": {"method"},
    "output": {"formats", "dir"},
}


def _num(v, lo, hi, name):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
        raise Problem(f"{name} must be a number from {lo:g} to {hi:g} here.")
    return v


def check_setup(text: str) -> dict:
    """Reads a setup and accepts only what is safe and small enough for a shared machine. A setup can name files to
    read, so everything that is not listed in ``ALLOWED`` is refused."""
    from propagon import config
    from propagon.scenarios import SCENARIOS
    try:
        cfg = config._parse(text, ".json" if text.lstrip().startswith("{") else ".toml")
        for sec in cfg:
            if sec not in ALLOWED and sec not in ("transmitters", "receivers"):
                raise Problem(f"The section [{sec}] does not work in the bot.")
        for sec, keys in ALLOWED.items():
            extra = set(cfg.get(sec, {})) - keys
            if extra:
                raise Problem(f"[{sec}] {', '.join(sorted(extra))} does not work in the bot. "
                              f"Possible here: {', '.join(sorted(keys))}.")
        cfg = config.load_config(cfg)
    except (Problem, RecursionError):
        raise
    except (ValueError, TypeError, AttributeError, KeyError) as e:
        raise Problem(f"I could not read this setup: {str(e)[:300]}") from None
    sim, rx = cfg["simulation"], cfg["receivers"]
    if sim["scenario"] not in SCENARIOS:
        raise Problem(f"Unknown scenario. Possible: {', '.join(sorted(SCENARIOS))}.")
    _num(sim["fc"], 0.4e9, 1e12, "simulation.fc")
    _num(sim["bandwidth"], 1e5, 2e10, "simulation.bandwidth")
    _num(sim["seed"], 0, 2 ** 31, "simulation.seed")
    if not 1 <= len(cfg["transmitters"]) <= 4:
        raise Problem("Up to 4 transmitters are possible here.")
    for t in cfg["transmitters"]:
        if set(t) - {"position", "power_dbm"}:
            raise Problem("A transmitter has only position and power_dbm here.")
        for v in t["position"]:
            _num(v, -5000, 5000, "a position")
        _num(t.get("power_dbm", 30), -50, 90, "power_dbm")
    if set(rx) - {"positions", "grid"}:
        raise Problem("[receivers] has positions or grid.")
    if "positions" in rx:
        if not isinstance(rx["positions"], list) or not all(isinstance(q, list) and len(q) == 3 for q in rx["positions"]):
            raise Problem("receivers.positions is a list of [x, y, z].")
        for q in rx["positions"]:
            for v in q:
                _num(v, -5000, 5000, "a position")
        n = len(rx["positions"])
    else:
        g = rx["grid"]
        if not isinstance(g, dict) or set(g) - {"x", "y", "z"}:
            raise Problem("receivers.grid is { x = [from, to, points], y = [from, to, points], z = 1.5 }.")
        n = 1
        for k in ("x", "y"):
            if not isinstance(g.get(k), list) or len(g[k]) != 3:
                raise Problem("receivers.grid is { x = [from, to, points], y = [from, to, points], z = 1.5 }.")
            for v in g[k][:2]:
                _num(v, -5000, 5000, "a position")
            n *= int(_num(g[k][2], 1, 5000, "the number of grid points"))
        _num(g.get("z", 1.5), 0, 5000, "receivers.grid.z")
    most = 100 if sim["model"] == "3gpp" else 5000
    if n * len(cfg["transmitters"]) > most:
        raise Problem(f"This setup has {n * len(cfg['transmitters'])} links; up to {most} are possible here with the model "
                      f"\"{sim['model']}\". For more, run the same file on your own computer: propagon run setup.toml")
    if n < 1:
        raise Problem("There is no receiver in this setup.")
    _num(cfg.get("raytrace", {}).get("max_depth", 2), 0, 2, "raytrace.max_depth")
    s = cfg.get("scene")
    if s is not None:
        if ("location" in s) == ("city_grid" in s):
            raise Problem("[scene] needs either location = [latitude, longitude] or city_grid.")
        if "location" in s:
            if not isinstance(s["location"], list) or len(s["location"]) != 2:
                raise Problem("scene.location is [latitude, longitude].")
            _num(s["location"][0], -85, 85, "the latitude")
            _num(s["location"][1], -180, 180, "the longitude")
            _num(s.get("radius_m", 200), 20, 400, "scene.radius_m")
        else:
            g = s["city_grid"]
            if not isinstance(g, dict) or set(g) - {"n_x", "n_y", "block", "street", "height", "seed"}:
                raise Problem("city_grid has n_x, n_y, block, street, height and seed.")
            for k in ("n_x", "n_y"):
                _num(g.get(k, 4), 1, 12, k)
            _num(g.get("block", 60), 5, 500, "block")
            _num(g.get("street", 20), 2, 200, "street")
    cfg["output"]["dir"] = "results"
    return cfg


def setup(folder, text):
    from propagon import config
    cfg = check_setup(text)
    s, foot = cfg.get("scene"), ""
    if s and "location" in s:
        lat, lon = s["location"]
        r = float(s.get("radius_m", 200))
        with open(os.path.join(folder, "map.json"), "w", encoding="utf-8") as f:
            f.write(_map_text(lat, lon, r))
        cfg["scene"], foot = dict(osm="map.json", center=[lat, lon], radius_m=r), OSM
        # run_config passes only options that both map readers know, and the origin is one of the others
        config._scene = lambda c, base: _scene(lat, lon, r)
    from propagon import coverage as module
    module.coverage_map = coverage_map                                       # run_config takes it from there
    t0 = time.time()
    res = config.run_config(cfg, base_dir=folder)
    took, sm, sim = time.time() - t0, res["summary"], cfg["simulation"]
    plt = _plt()
    top = f"{head('Job done')}\n{sm['model']} at {sm['fc'] / 1e9:g} GHz, {sm['n_tx']} transmitter(s), {sm['n_rx']} receiver(s), {took:.0f} s."
    if "coverage" in res:
        from matplotlib.colors import LinearSegmentedColormap
        cov, c = res["coverage"], sm["coverage"]
        fig, ax = plt.subplots(figsize=(7.2, 6.6))
        fig.subplots_adjust(0.11, 0.12, 0.95, 0.93)
        z = np.where(np.isfinite(cov.best_rx_dbm), cov.best_rx_dbm, np.nan)
        im = ax.pcolormesh(cov.x, cov.y, z, shading="nearest", cmap=LinearSegmentedColormap.from_list("blue", RAMP))
        for k, t in enumerate(cov.sites):
            ax.plot(*t.position[:2], "o", ms=11, mfc=SERIES[1], mec=BG, mew=2)
        ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)", title="Received power of the strongest transmitter")
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.outline.set_visible(False)
        cb.set_label("dBm")
        if not np.isfinite(cov.best_rx_dbm).any():
            raise Problem("No point of the grid gets a signal. Check that the transmitter is not inside a building.")
        body = stats((f"{100 * c['coverage_rx']:.0f} %", "of the points get −100 dBm or more"),
                     (f"{c['median_rx_dbm']:.0f} dBm", "median power"), (f"{c['median_sinr_db']:.0f} dB", "median SINR"))
    else:
        links = sm["links"]
        val = np.array([-q["loss_db"] if "loss_db" in q else q["gain_db"] for q in links], float)
        ok = np.isfinite(val)
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        fig.subplots_adjust(0.12, 0.17, 0.97, 0.9)
        if len(val) <= 25:
            ax.vlines(np.arange(len(val))[ok], val[ok].min() - 10 if ok.any() else -1, val[ok], color=SERIES[0], lw=2)
            ax.plot(np.arange(len(val))[ok], val[ok], "o", ms=9, mfc=SERIES[0], mec=BG, mew=1.5)
            ax.set(xlabel="Link", ylabel="Path gain (dB)", title="Path gain of every link")
            ax.xaxis.get_major_locator().set_params(integer=True)
        else:
            ax.plot(np.sort(val[ok]), 100 * np.arange(1, ok.sum() + 1) / len(val), color=SERIES[0], lw=2)
            ax.set(xlabel="Path gain (dB)", ylabel="Links below (%)", title=f"Path gain of {len(val)} links", ylim=(0, 100))
        ax.grid(axis="y")
        dsp = np.array([q["delay_spread_ns"] for q in links], float)
        found = [(f"{ok.sum()} of {len(val)}", "links have a signal")]
        if ok.any():
            found.append((f"{np.median(val[ok]):.1f} dB", "median path gain"))
            if np.isfinite(dsp).any():
                found.append((f"{np.nanmedian(dsp):.0f} ns", "median delay spread"))
        body = stats(*found)
    pic = _save(fig, folder, foot, f"{str(sm['model']).upper()} · {sm['fc'] / 1e9:g} GHz", "JOB RESULTS")
    z = os.path.join(folder, "propagon-results.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(Path(folder, "results").rglob("*")):
            if p.is_file():
                f.write(p, p.relative_to(folder))
    files = ["propagon-results.zip"] if os.path.getsize(z) < 45e6 else []
    if not files:
        body += "\nThe files are too large for Telegram. Ask for fewer formats in [output]."
    return dict(text=f"{top}\n{body}\n<i>Propagon {sm['propagon']}, scenario {sim['scenario']}, seed {sim['seed']}</i>",
                photo=pic, files=files)


# --------------------------------------------------------------------------- #
# the picture of a quiz question
# --------------------------------------------------------------------------- #
def quiz(folder, seed):
    """A power delay profile; ``los`` in the result is the answer."""
    rng = np.random.default_rng(seed)
    want = bool(rng.integers(2))
    scenario, ghz = ("UMi", "UMa")[rng.integers(2)], (3.5, 28.0)[rng.integers(2)]
    for extra in range(40):
        ch, _ = _channel(scenario, ghz, float(rng.integers(60, 140)), int(seed) + extra, snapshots=False)
        if str(ch.state).upper().startswith("LOS") == want:
            break
    los = str(ch.state).upper().startswith("LOS")
    pw, tau = _profile(ch)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    fig.subplots_adjust(0.11, 0.17, 0.97, 0.9)
    rel = 10 * np.log10(np.maximum(pw, 1e-30) / pw.max())
    k = rel > -30
    ax.vlines(tau[k] - tau.min(), -32, rel[k], color=SERIES[0], lw=2)
    ax.plot(tau[k] - tau.min(), rel[k], "o", ms=8, mfc=SERIES[0], mec=BG, mew=1.5)
    ax.set(ylim=(-32, 3), xlabel="Delay after the first path (ns)", ylabel="Power (dB)",
           title="Power of every path that reaches the phone")
    ax.grid(axis="y")
    share = float(pw.max() / pw.sum())
    return dict(text="", photo=_save(fig, folder, cap=f"QUIZ · {scenario} · {ghz:g} GHz", title="DIRECT SIGHT OR NOT?"), files=[], los=los, share=share)


KINDS = dict(coverage=coverage, link=link, channel=channel, photo=photo, setup=setup, quiz=quiz)


def scenario_name(word: str):
    """The scenario a person means by a word such as "uma" or "umi-street"."""
    from propagon.scenarios import SCENARIOS
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    names = {re.sub(r"[^a-z0-9]", "", s.lower()): s for s in SCENARIOS}
    return names.get(w) if w in names else next((s for k, s in names.items() if len(w) >= 3 and k.startswith(w)), None)
