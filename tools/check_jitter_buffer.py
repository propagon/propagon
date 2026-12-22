"""Check the jitter buffer of the calls against 3GPP TS 26.114.

    python tools/check_jitter_buffer.py <folder with dly_error_profile_1.dat to dly_error_profile_6.dat>

Clause 8.2.3 of TS 26.114 says how good the jitter buffer of a phone must be
at least, for six measured series of packet delays: less than 1 % of the
frames may be lost because of it, and for at least 90 % of the frames the
buffering time must not be longer than that of a reference algorithm
(Annex D) plus 60 ms. The six files are in ``delay_and_error_profiles.zip``
inside the archive of the specification,
https://www.3gpp.org/ftp/Specs/archive/26_series/26.114/. Every series is
played from five random starting points, as the clause asks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from propagon.stack import JitterBuffer  # noqa: E402


def reference(x: np.ndarray, frame: float, lookback: int = 200, change: float = 20.0, target: float = 0.5,
              window: int = 50) -> np.ndarray:
    """Buffering time (ms) of every packet by the algorithm of Annex D, which
    knows the future. ``x``: delays (ms), negative for lost packets;
    ``frame``: speech in a packet (ms); the others are the parameters of
    Clause 8.2.3.2.2."""
    x = x.copy()
    first = np.flatnonzero(x > 0)[0]
    x[:first] = x[first]
    for n in np.flatnonzero(x < 0):                                   # a lost packet takes the delay of the one before
        x[n] = x[n - 1]
    before = [slice(max(0, n - window), n + 1) for n in range(len(x))]
    low = np.array([x[k].min() for k in before])
    spread = np.array([x[k].max() for k in before]) - low
    depth = np.array([spread[max(0, n - lookback):n + 1].max() for n in range(len(x))])
    step, now = frame * change / 100, depth[0]
    for n, d in enumerate(depth):                                     # the depth changes slowly
        now = d if abs(now - d) < step else now + (step if d > now else -step)
        depth[n] = now
    depth = best = np.ceil(depth / frame) * frame
    while np.mean(depth + low < x) * 100 < target:                    # less, as long as the losses allow it
        best, depth = depth, np.minimum(depth.max() - frame, depth)
    return np.maximum(best + low - x, 0.0)


def main(folder: str) -> int:
    rng, failed = np.random.default_rng(1), 0
    print("profile  lost by the buffer  within the limit  mean buffering  reference")
    for k in range(1, 7):
        x = np.loadtxt(Path(folder) / f"dly_error_profile_{k}.dat")
        frame = 40.0 if k == 5 else 20.0                              # the fifth has two frames per packet
        rows = []
        for start in (0, *rng.integers(1, len(x), 4)):
            d = np.roll(x, -start)
            d = d[np.flatnonzero(d > 0)[0]:]
            t = 1e-3 * frame * np.arange(len(d))
            arrived = np.where(d >= 0, t + 1e-3 * d, np.nan)
            played = JitterBuffer().play(t, arrived)
            there = np.isfinite(arrived)
            late = there & ~(arrived <= played)
            here = 1e3 * (played - arrived)[there & ~late]
            want, q = reference(d, frame), np.linspace(0, 1, 2001)
            rows.append((100 * late.mean(), 100 * np.mean(np.quantile(here, q) <= np.quantile(want, q) + 60),
                         here.mean(), want.mean()))
        lost, ok, mean, ref = zip(*rows)
        failed += max(lost) >= 1 or min(ok) < 90
        print(f"{k:7d}  {max(lost):13.2f} %     {min(ok):11.1f} %    {np.mean(mean):8.1f} ms   {np.mean(ref):6.1f} ms")
    print("requirements of TS 26.114 Clause 8.2.3:", "NOT MET" if failed else "met")
    return int(bool(failed))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
