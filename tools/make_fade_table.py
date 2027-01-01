"""The reserve that a deep-space link needs against the fading near the Sun, for the turbo code that Mars orbiters use.

    python tools/make_fade_table.py            # writes propagon/data/fade_margin.json, about an hour on 4 cores
    python tools/make_fade_table.py --check    # compares the decoder and the table with JPL's simulation, about 5 minutes

Needs numba. A link past the Sun is a steady wave plus a scattered one whose spectrum is a bell curve that holds half of its power within a width B
(``propagon.spaceweather.spectral_broadening``). The tables hold the reserve for the index m of the fading, the span (a duration times B) and the share of blocks that may be lost:

``plain``: the bits are sent in the order of the code (CCSDS 131.0-B, rate 1/6, 8920 bits), and the span is that of one block. 60,000 random fades are drawn for every point, and a quick
estimate tells how strong the signal must be for each. A decoder (``ccsds_turbo.py``) then receives blocks at eleven levels, 350 at each, most often those whose fate is uncertain. Every level gives
the share of lost blocks by direct count, weighted with the chance that a block was picked. The curve through these shares gives the reserve; other random numbers move it by 0.2 dB (rms) for
1 % lost and by 0.3 dB for 0.1 %. One deep fade is enough to lose a block, even when the mean power is high: the bits of a fade are missing from both halves of the code.

``mixed``: an interleaver spreads the bits of each block over the whole span. That is one block for the interleaver which the standard offers since its issue 6 of April 2026 (131.0-B-6: written in
rows of 24 bits, sent column by column), or longer. Every block then sees all strengths of that time, and it is decoded when its soft values carry as much information on average as without fading at
the threshold of the code. ``--check`` compares this rule with the decoder.

Each for two receivers: the ``usual`` one knows the mean strength of a block, and the ``ideal`` one follows the strength from bit to bit. Neither loses the phase. The
receiver of JPL's simulation takes the strength as constant (block diagram on the poster), which changes little against the usual one.
The reserve is written over that for 1 % lost to fades which last longer than a block (``spaceweather.fade_margin(m)``). The first span stands for such slow fades, and the row for weak
fading (index 0) follows from the spread of the mean power of a block: both are formulas.
"""
import argparse
import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import NormalDist

import numpy as np

FILE = Path(__file__).resolve().parents[1] / "propagon" / "data" / "fade_margin.json"
INDEX = (0.0, 0.2, 0.35, 0.6, 0.85, 1.0)
SPAN = (0.005, 0.03, 0.1, 0.3, 0.7, 1.5, 3.0, 6.0, 12.0, 30.0, 100.0)
OUTAGE = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.5)
BITS = 8920
START = -0.26                                                                          # Eb/N0 in dB at which 1 % of the blocks is lost without fading
LEVELS = (0.7, 0.5, 0.3, 0.15, 0.07, 0.03, 0.012, 0.005, 0.002, 0.001, 0.0005)             # shares of lost blocks that the quick estimate expects where blocks are counted


def draw(number, span, m, rng):
    """Complex amplitude over the time of ``number`` blocks, mean power 1, at the same steps from the start to the end."""
    steady, steps = math.sqrt(max(1 - m * m, 0.0)), int(max(24 * span, 512))
    longer = max(4, int(6 / max(span, 0.05)) + 2) if span < 2 else 2                      # the period of the drawn waves in blocks: no wrap
    f = np.fft.fftfreq(steps * longer, 1 / steps)
    shape = np.exp(-(f * 1.349 / span) ** 2 / 4)
    shape /= math.sqrt(np.sum(shape ** 2))
    use, out = np.flatnonzero(shape > 1e-6), np.empty((number, steps + 1), np.complex64)
    few = np.exp(2j * np.pi * np.outer(f[use], np.arange(steps + 1) / steps)).astype(np.complex64) if len(use) < 400 else None
    for a in range(0, number, 500):
        n = min(500, number - a)
        lines = ((rng.standard_normal((n, len(use))) + 1j * rng.standard_normal((n, len(use)))) / math.sqrt(2) * shape[use]).astype(np.complex64)
        if few is not None:
            out[a:a + n] = lines @ few
        else:
            full = np.zeros((n, len(f)), np.complex64)
            full[:, use] = lines
            out[a:a + n] = (np.fft.ifft(full, axis=1) * len(f))[:, :steps + 1]
    return math.sqrt(steady) + math.sqrt(1 - steady) * out


def estimate(power, soft=0.3, start=-0.42):
    """Quick estimate of the Eb/N0 in dB that each row of powers needs: the weak moments count most. The decoder needs 0.4 to 1.5 dB (rms) more or less."""
    low, high, goal = np.full(len(power), -6.0), np.full(len(power), 70.0), -10 ** (start / 10) / soft
    for _ in range(18):
        mid = (low + high) / 2
        ok = np.log(np.exp(-power * (10 ** (mid / 10) / soft)[:, None].astype(np.float32)).mean(1) + 1e-300) < goal
        low, high = np.where(ok, low, mid), np.where(ok, mid, high)
    return (low + high) / 2


def _bell(x):
    """Share of a normal distribution below ``x`` (Abramowitz and Stegun, 26.2.17)."""
    t = 1 / (1 + 0.2316419 * np.abs(x))
    q = np.exp(-0.5 * np.square(x)) * t * np.polyval([1.330274429, -1.821255978, 1.781477937, -0.356563782, 0.319381530], t) / math.sqrt(2 * math.pi)
    return np.where(x > 0, 1 - q, q)


def plain(m, span, seed, number=60000, count=None, say=False):
    """For the usual and for the ideal receiver the Eb/N0 in dB with which no more than each share of ``OUTAGE`` is lost. ``count``: blocks to decode at each level."""
    from ccsds_turbo import lost, needed
    rng, deviate = np.random.default_rng(seed), NormalDist().inv_cdf
    number, count = number if span <= 8 else number // 5, count or (350 if m > 0.5 else 175)
    z = draw(number, span, m, rng)
    steps = z.shape[1] - 1
    q = steps // 512 * 512 if span <= 8 else steps                                     # 512 means are enough for the estimate
    guess = np.concatenate([estimate((np.abs(z[a:a + 1000, :q]) ** 2).reshape(-1, 512 if span <= 8 else q, q // 512 if span <= 8 else 1).mean(2)) for a in range(0, number, 1000)])
    order = np.argsort(guess)
    z, guess, out = z[order], guess[order], []
    x = np.linspace(0, steps, 6 * (BITS + 4), endpoint=False)
    i = x.astype(int)
    w = (x - i).astype(np.float32)

    def strength(pick):
        return np.abs(z[pick][:, i] * (1 - w) + z[pick][:, i + 1] * w)
    for ideal in (False, True):
        # what 49 blocks really need tells how far off the estimate is: a line, and a spread around it
        some = np.unique(np.r_[np.linspace(0, number - 1, 25), np.linspace(0.97 * number, number - 1, 24)].astype(int))
        off = needed(strength(some), seed, guess[some], ideal) - guess[some]
        line = np.polyfit(guess[some], off, 1) if guess[-1] - guess[0] > 3 else np.array([0.0, off.mean()])
        about, wide = guess + np.polyval(line, guess), max(float(np.std(off - np.polyval(line, guess[some]))), 0.06)
        fine = np.linspace(about.min() - 4 * wide, about.max() + 4 * wide, 300)
        model = np.array([deviate(min(max(float(_bell((about - e) / wide).mean()), 1e-9), 1 - 1e-9)) for e in fine])

        def level_of(share):
            return float(np.interp(-deviate(share), -model, fine))
        shift, error = [], []
        for k, share in enumerate(LEVELS):
            e = level_of(share)
            p, c = _bell((about - e) / wide), _bell((about - e) / (1.5 * wide))
            c = np.sqrt(c * (1 - c))
            c = 0.75 * count * c / c.sum() + 0.25 * count / number                     # chance that a block is picked: a quarter of the decodes go to blocks that seem certain
            for _ in range(8):
                c = np.minimum(c * count / c.sum(), 1)
            pick = np.minimum(np.searchsorted(np.cumsum(c), rng.uniform() + np.arange(int(c.sum()))), number - 1)
            rest = (lost(strength(pick), e, 100 * seed + k, ideal) - p[pick]) / c[pick] / number
            got = min(max(float(p.mean() + rest.sum()), 0.2 / number), 1 - 0.2 / number)
            chance = max(math.sqrt(np.sum(rest ** 2)), math.sqrt(np.sum(p * (1 - p) / c)) / number)
            steep = (level_of(0.95 * share) - level_of(1.05 * share)) / (0.1 * share)          # dB per share
            shift.append(e - level_of(got))
            error.append(chance * steep)
            if say:
                print(f"   {'ideal' if ideal else 'usual'}, {e:.2f} dB: {100 * got:.3f} +- {100 * chance:.3f} % lost, expected {100 * share:g} %: shift {shift[-1]:+.2f} +- {error[-1]:.2f} dB")
        at = np.array([deviate(s) for s in LEVELS])
        fit = np.polyfit(at, shift, 3, w=1 / np.array(error))
        moved = np.polyval(fit, np.clip(model, at.min(), at.max()))                    # by how many dB the counted curve lies beside the expected one
        if say:
            print(f"   misfit {np.sum(((shift - np.polyval(fit, at)) / error) ** 2) / (len(at) - 4):.2f} (1 is as good as chance allows), spread around the estimate {wide:.2f} dB")
        out.append(np.interp([-deviate(o) for o in OUTAGE], np.maximum.accumulate(np.interp(fine - moved, fine, -model)), fine).round(3).tolist())
    return out


_X, _W = np.polynomial.hermite_e.hermegauss(41)
_EDGE = np.r_[0, np.geomspace(1e-5, 30, 240)]
_LEVEL = np.arange(-14.0, 30.01, 0.1)                                                  # Es/N0 in dB


def _information(power, es_n0, ideal, scale=1.0):
    """Information per sent bit in the soft values of a receiver, times ``scale``, where the mean power is 1 and that of the moment ``power``."""
    s2, wave = 0.5 / es_n0, np.sqrt(power)[..., None]
    soft = 2 * scale / s2 * (wave if ideal else 1.0) * (wave + math.sqrt(s2) * _X)
    return ((1 - np.logaddexp(0, -soft) / math.log(2)) * _W / _W.sum()).sum(-1)


def mixed_need(z, ideal=False):
    """Reserve in dB, over the threshold without fading, for a code whose bits are spread over each row of amplitudes ``z``. The decoder only looks at ratios of large soft values: the scale that
    serves a block best counts."""
    power = np.abs(z) ** 2
    mean, middle = power.mean(1), np.r_[0, np.sqrt(_EDGE[1:-1] * _EDGE[2:])]
    cell = np.clip(np.searchsorted(_EDGE, power / mean[:, None], side="right") - 1, 0, len(middle) - 1)
    share = np.array([np.bincount(c, minlength=len(middle)) for c in cell]) / power.shape[1]
    got = np.max([share @ np.array([_information(middle, 10 ** (g / 10), ideal, s) for g in _LEVEL]).T for s in ((1.0,) if ideal else (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08))], 0)
    goal = float(_information(np.ones(1), 10 ** (START / 10) / 6, ideal)[0])
    k, row = np.maximum((got >= goal).argmax(1), 1), np.arange(len(got))
    before, after = got[row, k - 1], got[row, k]
    return _LEVEL[k - 1] + (goal - before) / (after - before) * 0.1 + 10 * math.log10(6) - 10 * np.log10(mean) - START


def small(span):
    """Limit for weak fading: the spread of the mean over the block against that of the wave."""
    x = math.pi * math.sqrt(2) / 1.349 * span                                       # correlation exp(-(x tau)^2)
    return math.sqrt((math.sqrt(math.pi) * x * math.erf(x) + math.exp(-x * x) - 1) / x ** 2)


def point(m, span, known=None):
    """One point of all four tables: Eb/N0 for ``plain`` (or what is ``known`` of it) and the reserve for ``mixed``, each for both receivers."""
    seed = int(1000 * m + 170 * span)
    z = draw(20000 if span < 8 else 6000, span, m, np.random.default_rng(seed))[:, :-1]
    return known or plain(m, span, seed), [np.quantile(mixed_need(z, ideal), 1 - np.array(OUTAGE)).tolist() for ideal in (False, True)]


def make(keep, jobs=3):
    """All tables. ``keep``: a file with the points of ``plain``, which take most of the time; those already in it are not computed again. ``jobs``: points computed at the same time."""
    from propagon.spaceweather import fade_margin
    points = {(p["index"], p["span"]): p["need"] for p in json.loads(keep.read_text())} if keep and keep.exists() else {}
    left = np.empty((2, 2, len(OUTAGE), len(INDEX), len(SPAN)))                          # plain or mixed, usual or ideal
    z = np.array([NormalDist().inv_cdf(1 - o) for o in OUTAGE]) / NormalDist().inv_cdf(0.99)
    left[:, :, :, 0] = z[:, None] * [small(s) for s in SPAN]
    slow = {m: np.array([fade_margin(m, o) for o in OUTAGE]) for m in INDEX[1:]}
    for j, m in enumerate(INDEX[1:], 1):
        left[:, :, :, j, 0] = slow[m] / fade_margin(m)
    start = time.time()
    with ProcessPoolExecutor(jobs, multiprocessing.get_context("spawn")) as pool:
        todo = {pool.submit(point, m, span, points.get((m, span))): (j, k) for k, span in sorted(enumerate(SPAN[1:], 1), key=lambda q: abs(math.log(q[1] / 0.7))) for j, m in enumerate(INDEX[1:], 1)}
        for done in as_completed(todo):
            (j, k), (need, mixed) = todo[done], done.result()
            m, span = INDEX[j], SPAN[k]
            points[m, span] = need
            if keep:
                keep.write_text(json.dumps([dict(index=a, span=b, need=v) for (a, b), v in points.items()]))
            left[0, :, :, j, k], left[1, :, :, j, k] = (np.array(need) - START) / fade_margin(m), np.array(mixed) / fade_margin(m)
            usual, ideal = (np.array(need) - START).round(1)
            print(f"index {m}, span {span}: reserve for {OUTAGE} lost: usual {usual}, ideal {ideal} dB, slow fades {slow[m].round(1)} ({time.time() - start:.0f} s)", flush=True)
    text = json.dumps(dict(about="reserve that the CCSDS turbo code of rate 1/6 needs in the fading near the Sun, over that for 1 % lost to fades longer than a block; made by tools/make_fade_table.py",
                           index=INDEX, span=SPAN, outage=OUTAGE, **{f"{a}_{b}": left[i, j].round(3).tolist() for i, a in enumerate(("plain", "mixed")) for j, b in enumerate(("usual", "ideal"))}),
                      separators=(",", ":"))
    FILE.write_text(text + "\n", encoding="utf-8")
    print(f"{FILE}: {len(text) / 1e3:.0f} kB")


# Share of lost blocks in % against Eb/N0 in dB, by (data bits per second, bits per block): read from chart (b) of JPL's research poster R21271p (2021), index 0.96, whose spectrum
# (Jakes, 1.1 Hz) has the same rms width as a bell curve with B = 1.05 Hz
JPL = {(1000, 1784): {5: 42, 7.5: 23, 10: 10, 15: 1.3, 20: 0.2}, (8000, 1784): {5: 25.5, 7.5: 16.5, 10: 11, 15: 4, 20: 0.8},
       (1000, 8920): {5: 61, 7.5: 22, 10: 6, 15: 0.2, 20: 0}, (8000, 8920): {5: 49.5, 7.5: 31, 10: 18.5, 15: 4.5, 20: 0.8}}


def count(m, span, reserve, ideal=False, order=None, blocks=2000):
    """Share of ``blocks`` that the decoder loses with a ``reserve`` in dB over START. ``order``: when each bit of the code is sent, if not one after the other."""
    from ccsds_turbo import lost
    n, rng, away = 6 * (BITS + 4), np.random.default_rng(29), []
    for k in range(0, blocks, 200):
        z = np.abs(draw(200, span, m, rng))
        x = (np.arange(n) if order is None else order) * ((z.shape[1] - 1.001) / n)
        i = x.astype(int)
        away.append(lost(z[:, i] * (1 - x % 1) + z[:, i + 1] * (x % 1), START + reserve, k, ideal))
    return float(np.concatenate(away).mean())


def _standard():
    """When each bit of the code is sent after CCSDS 131.0-B-6, with its interleaver."""
    n = 6 * (BITS + 4)
    return (np.arange(n) % 24) * (n // 24) + np.arange(n) // 24


def whole(day="2026-01-09"):
    """The way from the link to the lost blocks: blocks sent at the rate that ``deepspace.Link`` gives for a day near the Sun, through the fading of that day. Then points between those of the table."""
    from propagon.deepspace import Link
    from propagon.spaceweather import fade_margin, spectral_broadening
    for ideal, mixed, share in ((False, False, 0.01), (True, False, 0.01), (False, True, 0.01), (True, True, 0.01), (False, False, 0.1), (False, False, 0.5)):
        got = Link(ideal_receiver=ideal, interleaver="block" if mixed else None, outage=share).budget(day)
        span = BITS / got["data_rate"] * spectral_broadening(8.42e9, got["sun_angle"])
        away = count(float(got["scintillation"]), span, got["fade_margin_db"], ideal, _standard() if mixed else None)
        print(f"{day}, {got['data_rate'] / 1e3:.1f} kbit/s, {'ideal' if ideal else 'usual'} receiver{', mixed as in the standard' if mixed else ''}: {100 * away:.2f} % of the blocks lost, {100 * share:g} % allowed",
              flush=True)
    for m, span in ((0.47, 1.0), (0.72, 0.45), (0.92, 2.1)):
        print(f"between the points of the table: index {m}, span {span:g}, reserve {fade_margin(m, 0.01, span):.1f} dB: {100 * count(m, span, fade_margin(m, 0.01, span)):.2f} % of the blocks lost, 1 % allowed", flush=True)


def rays(number, seconds, rng, waves=48, steps=600):
    """The channel of JPL's simulation: a steady wave with 28 % of the power, and waves from all sides that are shifted by at most 1.1 Hz (spectrum of Jakes)."""
    t, out = np.linspace(0, seconds, steps + 1), np.empty((number, steps + 1))
    for i in range(number):
        g = (rng.standard_normal(waves) + 1j * rng.standard_normal(waves)) / math.sqrt(2 * waves)
        out[i] = np.abs(math.sqrt(0.28) + math.sqrt(0.72) * (g @ np.exp(2.2j * np.pi * np.cos(rng.uniform(0, 2 * np.pi, waves))[:, None] * t)))
    return out


def check(blocks=500):
    from ccsds_turbo import lost, needed
    from propagon.spaceweather import fade_margin
    rng, apart = np.random.default_rng(11), {}
    db = needed(np.ones((blocks, 6 * (BITS + 4))), 3)
    print(f"no fading: half of the blocks at {np.median(db):.2f} dB, 99 % at {np.quantile(db, 0.99):.2f} dB (used: {START})", flush=True)
    for (rate, bits), row in JPL.items():
        z = rays(blocks, bits / rate, rng)
        x = np.linspace(0, z.shape[1] - 1.001, 6 * (bits + 4))
        z = z[:, x.astype(int)] * (1 - x % 1) + z[:, x.astype(int) + 1] * (x % 1)
        for receiver, how in (("JPL's receiver", dict(level=1.0)), ("the usual one", {}), ("the ideal one", dict(ideal=True))):
            ours = [100 * float(lost(z, e, 5, **how).mean()) for e in row]
            apart.setdefault(receiver, []).extend(a - b for a, b in zip(ours, row.values()))
            print(f"{rate} bit/s, blocks of {bits} bits, {receiver}: " + ", ".join(f"{e} dB {a:.1f} % lost (JPL {b})" for a, (e, b) in zip(ours, row.items())), flush=True)
    for receiver, d in apart.items():
        print(f"{receiver} against JPL: {np.mean(np.abs(d)):.1f} percentage points on average, {np.max(np.abs(d)):.1f} at most")
    near = [(b, e, fade_margin(0.96, b / 100, 1.05 * BITS / rate) + START) for rate in (1000, 8000) for e, b in JPL[rate, BITS].items() if 4 <= b <= 50]
    print("Eb/N0 in the table for the shares that JPL lost: " + ", ".join(f"{b} % {got:.1f} dB (JPL {e})" for b, e, got in near) + f"; {np.mean([got - e for _, e, got in near]):+.1f} dB on average")


def rule():
    """The rule for mixed bits against the decoder, for the order of CCSDS 131.0-B-6 and for a random one."""
    from ccsds_turbo import needed
    n, rng = 6 * (BITS + 4), np.random.default_rng(13)
    for m, span in ((1.0, 100.0), (1.0, 10.0), (1.0, 3.0), (1.0, 1.0), (1.0, 0.3), (0.6, 3.0)):
        z = draw(24, span, m, rng)[:, :-1]
        for ideal in (False, True):
            real = [needed(np.abs(z[:, (q * (z.shape[1] / n)).astype(int)]), 7, 3.0, ideal, near=0.25) + 0.42 for q in (_standard(), rng.permutation(n), np.arange(n))]      # half of the blocks need -0.42 dB
            ours = mixed_need(z, ideal)
            print(f"index {m}, span {span:g}, {'ideal' if ideal else 'usual'} receiver, reserve of {len(z)} blocks: mixed as in the standard {real[0].mean():.2f} dB, at random {real[1].mean():.2f}, "
                  f"rule {ours.mean():.2f}, not mixed {real[2].mean():.2f}; rule against the standard: spread {np.std(ours - real[0]):.2f} dB", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--check", action="store_true")
    a.add_argument("--keep", type=Path, help="file for the points computed so far, to go on after a stop")
    a = a.parse_args()
    if a.check:
        check()
        whole()
        rule()
    else:
        make(a.keep)
