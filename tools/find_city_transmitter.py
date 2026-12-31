"""Finds where the transmitter of Ofcom's London measurements stood, from the measured losses and a laser survey alone. No ray tracing.

    python tools/find_city_transmitter.py OFCOM_DIR LIDAR_DIR --json docs/city-measurements.json

The folders are those of tools/check_city.py. The files put the transmitter at 51.5305, -0.13399, where the survey has a building 24 m
high. But the document says that the van "was parked on a raised structure", with a mast of 17 m and the antenna 25 m above the ground.
This makes the structure about 8 m high, and next to that point there is one: the deck of Euston station.

For every spot of a grid the waves to 2,000 measured places drawn at random are followed over the roofs of the survey of 2015: the loss
of empty space, the antenna pattern, and the loss over up to six edges below the direct line (``propagon.rooftops.behind_edges``). For each
frequency the measured loss is then described by a straight line in the loss over the edges and in the logarithm of the distance. Offset
and slopes are free. Only the pattern over the town counts, not how strong the signals are. The spot with the smallest spread around this
line is the most likely one, and 300 draws of whole blocks of 60 m of the town give its margin. The files round positions to 11 by 7 m. Places
where the survey has more than 2 m of house, bridge or ramp are left out.

This is done for the spots on the deck, and with two checks. The first allows any spot within 400 m, with the antenna 25 m above the ground,
and takes only places more than 300 m away. The second looks at two groups of places that the search leaves out and where the car surely drove
on top: the ramp and the yard where the drives start, and the bridge of Hampstead Road, 360 m away. Where the survey shows them in open
view, the measured loss must be that of empty space. Takes 4 minutes with 4 cores.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from check_city import EIRP, GAIN, HALF, HEIGHT, cell, in_view, laser, measured, on_the_deck
from scipy.ndimage import uniform_filter

from propagon.rooftops import behind_edges

MAST, F = 17.0, np.array(list(EIRP))


def over_the_roofs(surface, tx, rx, most=6):
    """Loss (dB) beyond that of empty space from ``tx`` to each of ``rx`` (x, y, z) over the edges of the survey, a column per frequency."""
    pieces, turns = np.zeros((len(F), len(rx), most + 1)), np.zeros((len(F), len(rx), most))
    count = np.zeros((len(F), len(rx)), int)
    for n, p in enumerate(rx):
        far = np.hypot(*(p - tx)[:2])
        x = np.r_[0.0, np.arange(2.0, far - 2), far]
        h = surface[cell(tx[:2] + (p - tx)[:2] * (x / far)[:, None])].copy()
        h[0], h[-1], on = tx[2], p[2], [0]
        while on[-1] < len(x) - 1:                                   # the string pulled tight over the roofs
            up = (h[on[-1] + 1:] - h[on[-1]]) / (x[on[-1] + 1:] - x[on[-1]])
            on.append(len(x) - 1 - int(np.argmax(up[::-1])))
        below = (np.interp(x, x[on], h[on]) - h) / np.sqrt(np.maximum(299.79 * x * (far - x) / far, 1e-9))
        tops = np.flatnonzero((h[1:-1] >= h[:-2]) & (h[1:-1] >= h[2:])) + 1
        tops = tops[np.argsort(below[tops], kind="stable")]
        for j, f in enumerate(F):                                    # and the tops that reach into the first Fresnel zone below it
            edges = sorted(on[1:-1], key=lambda k: -h[k])[:most]
            for k in tops[below[tops] * np.sqrt(f) < 0.8]:
                if len(edges) == most:
                    break
                if all(abs(x[k] - x[e]) > 8 for e in edges):
                    edges.append(k)
            k, m = [0, *sorted(edges), len(x) - 1], len(edges)
            dx, dh = np.diff(x[k]), np.diff(h[k])
            slope = np.arctan2(dh, dx)
            pieces[j, n, :m + 1], turns[j, n, :m], count[j, n] = np.hypot(dx, dh), slope[:-1] - slope[1:], m
    field = np.array([behind_edges(*v, 2 * np.pi * f / 299.79, c) for *v, f, c in zip(pieces, turns, F, count)])
    return -20 * np.log10(np.maximum(np.abs(field), 1e-6)).T


def seen_from(job):
    """Per place and frequency: measured loss beyond empty space and the antenna pattern, calculated loss over the roofs; and the distances."""
    tx, (surface, rx, loss) = np.array(job), seen_from.data
    d3, far = np.linalg.norm(rx - tx, axis=1), np.hypot(*(rx - tx)[:, :2].T)
    up = ((tx[2] - rx[:, 2]) / d3)[:, None]
    size = 10 ** (np.array([GAIN[f] for f in F]) / 10) / 2
    pattern = np.maximum(np.sinc(size * up) ** 2 * (1 - up ** 2), 0.01)
    beyond = loss - 32.45 - 20 * np.log10(d3[:, None] / 1e3 * F) + 10 * np.log10(pattern)
    return beyond, over_the_roofs(surface, tx, rx), far


def spread(beyond, roofs, far, weight):
    """Root mean square distance (dB) of the measured loss from the best straight line, all frequencies alike."""
    out = []
    for j in range(len(F)):
        m = np.isfinite(beyond[:, j]) & (weight > 0)
        a, w = np.c_[np.ones(m.sum()), np.minimum(roofs[m, j], 45), np.log10(far[m])], np.sqrt(weight[m])
        rest = (beyond[m, j] - a @ np.linalg.lstsq(a * w[:, None], beyond[m, j] * w, rcond=None)[0]) * w
        out.append((rest ** 2).sum() / (w ** 2).sum())
    return np.sqrt(np.mean(out))


def search(spots, surface, rx, loss, draws=300):
    """The most likely of ``spots`` (x, y, z), the spread of each, and the spots that the draws of blocks of the town prefer."""
    seen_from.data = surface, rx, loss
    with get_context("fork").Pool() as pool:
        seen = pool.map(seen_from, [tuple(s) for s in spots], chunksize=1)
    block = np.unique((rx[:, :2] // 60).astype(int), axis=0, return_inverse=True)[1].ravel()
    n, rng = block.max() + 1, np.random.default_rng(0)
    weights = [np.bincount(rng.integers(0, n, n), minlength=n)[block].astype(float) for _ in range(draws)]
    each = np.array([spread(*s, np.ones(len(rx))) for s in seen])
    drawn = np.argmin([[spread(*s, w) for w in weights] for s in seen], 0)
    return spots[each.argmin(), :2], each, spots[drawn, :2]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ofcom"), a.add_argument("lidar"), a.add_argument("--json")
    a.add_argument("--places", type=int, default=2000)
    a = a.parse_args()
    surface, ground = laser(a.lidar)
    ground = np.where(np.isfinite(ground), ground, surface)
    surface = np.where(np.isfinite(surface), surface, ground)
    ground, surface = (np.where(np.isfinite(v), v, 20.0) for v in (ground, surface))
    t = measured(a.ofcom).query(f"abs(x) < {HALF - 70} and abs(y) < {HALF - 70}").pivot_table(index=["x", "y"], columns="f", values="loss")
    xy, loss = np.array(t.index.tolist()), t[list(F)].to_numpy()
    height = surface - ground
    free = height[cell(xy)] < 2
    bridge = np.all((xy > (-368, 70)) & (xy < (-325, 140)), 1)
    left_out = {name: (xy[k], loss[k]) for name, k in (("ramp_and_yard", on_the_deck(xy)), ("bridge", bridge))}
    xy, loss = xy[free], loss[free]
    rx = np.c_[xy, ground[cell(xy)] + 1.5]
    deck = uniform_filter((np.abs(height - 8.2) < 1.4).astype(float), 7)
    grid = lambda reach, step: np.stack(np.meshgrid(*[np.arange(-reach, reach + 1, step)] * 2), -1).reshape(-1, 2)
    out, rng = {}, np.random.default_rng(0)
    for name, spots, least in (("on the deck", grid(340, 8.0), 120), ("anywhere within 400 m", grid(400, 40.0), 300)):
        if name == "on the deck":
            spots = spots[deck[cell(spots)] > 0.6]
            spots = np.c_[spots, surface[cell(spots)] + MAST]
        else:
            spots = np.c_[spots, ground[cell(spots)] + HEIGHT]
        far = np.hypot(*(xy - spots[:, :2].mean(0)).T)
        i = rng.permutation(np.flatnonzero((far > least) & (far < 900)))[:a.places]
        best, each, drawn = search(spots, surface, rx[i], loss[i])
        out[name] = {"metres_east_and_north_of_the_stated_position": best.tolist(), "spread_db": round(float(each.min()), 2),
                     "mean_of_the_draws_m": drawn.mean(0).round().tolist(), "standard_deviation_of_the_draws_m": drawn.std(0).round().tolist(),
                     "spots": len(spots), "places": len(i)}
        if name == "on the deck":
            out[name]["next_best_spots"] = spots[each.argsort(kind="stable")[1:9], :2].tolist()
        near = np.hypot(*(spots[:, :2] - best).T) < 45
        print(name, json.dumps(out[name]), "\n   spread nearby", {(int(x), int(y)): round(float(e), 2) for (x, y, _), e in zip(spots[near], each[near])}, flush=True)
    seen_from.data = surface, rx[i], loss[i]
    out["spread_db_from_the_stated_position"] = round(float(spread(*seen_from((0, 0, ground[cell(np.zeros(2))] + HEIGHT)), np.ones(len(i)))), 2)
    for name, at in (("stated_position", np.zeros(2)), ("spot_on_the_deck", np.array(out["on the deck"]["metres_east_and_north_of_the_stated_position"]))):
        for group, (p, v) in left_out.items():
            up = height[cell(p)] + 1.5
            k = in_view(surface, ground, at, p, up)[0]
            seen_from.data = surface, np.c_[p, ground[cell(p)] + up][k], v[k]
            beyond = seen_from((*at, ground[cell(at)] + HEIGHT))[0]
            out[f"{group}_from_the_{name}"] = {"places": len(p), "in_open_view": int(k.sum()), "median_loss_there_beyond_empty_space_db": round(float(np.nanmedian(beyond)), 1)}
    print(json.dumps(out))
    if a.json:
        file = Path(a.json)
        old = json.loads(file.read_text()) if file.exists() else {}
        file.write_text(json.dumps(old | {"where the transmitter stood": out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
