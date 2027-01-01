"""The turbo code of space agencies (CCSDS 131.0-B, rate 1/6, 8920 or 1784 data bits) in a fading channel: a decoder of its own, for ``make_fade_table.py``. Needs numba.

Two encoders with 16 states each, feedback 10011, forward 11011, 10101 and 11111. Sent are the data bit, the three checks of the first encoder and the first and third check
of the second one, which reads the data bits in another order. Four more steps close each trellis. The decoder works out the exact probabilities in both trellises in turn (BCJR), for
10 rounds, and stops when the block is right.
"""
import math

import numpy as np
from numba import njit, prange

TOP = 20.0                                                                             # soft value of a good bit at most: only the ratios matter above it, and the chances stay within the range of a number
MOST = 200.0                                                                           # what one trellis may tell the other of a bit; lower limits lose blocks with a deep fade


def permutation(k):
    """Order in which the second encoder reads the ``k`` data bits (section 6.3 of the standard)."""
    k2, primes, out = k // 8, (31, 37, 43, 47, 53, 59, 61, 67), np.empty(k, np.int64)
    for s in range(1, k + 1):
        m = (s - 1) % 2
        i = (s - 1) // (2 * k2)
        j = (s - 1) // 2 - i * k2
        t = (19 * i + 1) % 4
        out[s - 1] = 2 * (t + ((primes[t] * j + 21 * m) % k2) * 4 + 1) - m - 1
    return out


def _trellis():
    """Next state and the three checks (as one number) for every state and data bit."""
    after, checks = np.zeros((16, 2), np.int64), np.zeros((16, 2), np.int64)
    for s in range(16):
        d = [(s >> k) & 1 for k in range(4)]                                           # d[0]: the newest
        for u in (0, 1):
            a = (u + d[2] + d[3]) % 2
            after[s, u] = ((s << 1) & 15) | a
            checks[s, u] = sum(((a + sum(x * y for x, y in zip(g, d))) % 2) << n for n, g in enumerate(((1, 0, 1, 1), (0, 1, 0, 1), (1, 1, 1, 1))))
    return after, checks


AFTER, CHECKS = _trellis()


@njit(cache=True)
def encode(u, order, after, checks):
    """The ``len(u) + 4`` times 6 bits that are sent for the data bits ``u``."""
    k = len(u)
    x = np.empty((k + 4, 6), np.int8)
    for e in range(2):
        s = 0
        for t in range(k + 4):
            if t < k:
                b = u[t] if e == 0 else u[order[t]]
            else:
                b = after[s, 0] & 1                                                    # the bit that makes the feedback 0
            c = checks[s, b]
            if e == 0:
                x[t, 0], x[t, 1], x[t, 2], x[t, 3] = b, c & 1, (c >> 1) & 1, c >> 2
            else:
                x[t, 4], x[t, 5] = c & 1, c >> 2
            s = after[s, b]
    return x


@njit(cache=True, inline="always")
def _pair(a):
    """Chances of a 0 and a 1, up to a factor, for the log ratio ``a``."""
    x = math.exp(-abs(a))
    return (1.0, x) if a < 0 else (x, 1.0)


@njit(cache=True, inline="always")
def _products(a, b, c, q):
    a0, a1 = _pair(a)
    b0, b1 = _pair(b)
    c0, c1 = _pair(c)
    q[0], q[1], q[2], q[3] = a0 * b0 * c0, a1 * b0 * c0, a0 * b1 * c0, a1 * b1 * c0
    q[4], q[5], q[6], q[7] = a0 * b0 * c1, a1 * b0 * c1, a0 * b1 * c1, a1 * b1 * c1


@njit(cache=True, fastmath=True)
def _bcjr(data, l1, l2, l3, after, checks, back, found):
    """Log ratio that one trellis finds for every data bit, without what was known of the bit itself. ``data``: what is known of the bits, ``l1`` to ``l3``: of its checks."""
    n = len(l1)
    k = n - 4
    n0, n1, c0, c1 = after[:, 0].copy(), after[:, 1].copy(), checks[:, 0].copy(), checks[:, 1].copy()
    q, fore, new = np.empty(8), np.zeros(16), np.empty(16)
    for s in range(16):
        back[n, s] = 1.0 if s == 0 else 0.0
    for t in range(n - 1, -1, -1):
        _products(l1[t], l2[t], l3[t], q)
        p0, p1 = _pair(data[t])
        total = 0.0
        for s in range(16):
            y0, y1 = p0 * q[c0[s]] * back[t + 1, n0[s]], p1 * q[c1[s]] * back[t + 1, n1[s]]
            y = y0 + y1 if t < k else (y0 if n0[s] & 1 == 0 else y1)                   # the last four steps only take the way that leads to state 0
            back[t, s] = y
            total += y
        for s in range(16):
            back[t, s] /= total
    fore[0] = 1.0
    for t in range(k):
        _products(l1[t], l2[t], l3[t], q)
        p0, p1 = _pair(data[t])
        z0 = z1 = total = 0.0
        for s in range(16):
            new[s] = 0.0
        for s in range(16):
            w0, w1 = fore[s] * q[c0[s]], fore[s] * q[c1[s]]
            z0 += w0 * back[t + 1, n0[s]]
            z1 += w1 * back[t + 1, n1[s]]
            new[n0[s]] += w0 * p0
            new[n1[s]] += w1 * p1
        found[t] = math.log(max(z1, 1e-300) / max(z0, 1e-300))
        for s in range(16):
            total += new[s]
        for s in range(16):
            fore[s] = new[s] / total


@njit(cache=True)
def decode(soft, u, order, after, checks, rounds):
    """Whether the block is right after at most ``rounds`` rounds. ``soft[t, 0..5]``: log ratios of the received bits."""
    n = len(soft)
    k = n - 4
    back, one, two, a, b, none = np.empty((n + 1, 16)), np.zeros(k), np.zeros(k), np.zeros(n), np.zeros(n), np.zeros(n)
    c = [soft[:, i].copy() for i in range(6)]
    for t in range(k, n):
        a[t] = soft[t, 0]
    for _ in range(rounds):
        for t in range(k):
            a[t] = soft[t, 0] + min(max(two[t], -MOST), MOST)
        _bcjr(a, c[1], c[2], c[3], after, checks, back, one)
        for t in range(k):
            b[t] = soft[order[t], 0] + min(max(one[order[t]], -MOST), MOST)
        _bcjr(b, c[4], none, c[5], after, checks, back, a)
        wrong = 0
        for t in range(k):
            two[order[t]] = a[t]
            wrong += (a[t] + b[t] > 0) != (u[order[t]] == 1)
        if wrong == 0:
            return True
    return False


@njit(cache=True)
def receive(x, amplitude, noise, sigma, soft, ideal, level):
    """Soft values of the received bits. An ``ideal`` receiver follows the strength of the signal from bit to bit, the usual one only knows the mean of the block. With a ``level`` above 0 it
    takes the strength as constant, with this value."""
    n, power = len(x), 0.0
    for t in range(n):
        for c in range(6):
            power += amplitude[t, c] ** 2
    mean = level if level > 0 else math.sqrt(power / (6 * n))
    scale = 2 / sigma ** 2 if ideal else min(2 / sigma ** 2, TOP / mean ** 2)
    for t in range(n):
        for c in range(6):
            y = amplitude[t, c] * (2 * x[t, c] - 1) + sigma * noise[t, c]
            soft[t, c] = min(max(scale * y * amplitude[t, c], -1.5 * TOP), 1.5 * TOP) if ideal else scale * y * mean


@njit(parallel=True, cache=True)
def _needed(data, amplitude, noise, order, after, checks, guess, low, high, near, rounds, ideal, level):
    need = np.empty(len(data))
    for i in prange(len(data)):
        x = encode(data[i], order, after, checks)
        soft, a, b, db = np.empty((len(x), 6)), low, high, guess[i]
        while b - a > near:
            receive(x, amplitude[i], noise[i], math.sqrt(3 / 10 ** (db / 10)), soft, ideal, level)
            if decode(soft, data[i], order, after, checks, rounds):
                b = db
            else:
                a = db
            db = (a + b) / 2 if a > low and b < high else max(b - 2.0, (low + b) / 2) if a == low else min(a + 2.0, (a + high) / 2)
        need[i] = (a + b) / 2
    return need


def needed(amplitude, seed=1, guess=0.0, ideal=False, low=-4.0, high=50.0, near=0.13, rounds=10, level=0.0):
    """Eb/N0 in dB, for a fading with mean power 1, at which each block is just decoded, within ``near``/2. ``amplitude``: blocks by ``6 (k + 4)`` sent bits; ``guess``: where to
    begin the search; ``ideal`` and ``level``: what the receiver knows (:func:`receive`)."""
    n = amplitude.shape[1] // 6
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 2, (len(amplitude), n - 4)).astype(np.int8)
    guess = np.clip(np.broadcast_to(np.asarray(guess, float), len(data)), low + 1, high - 1).copy()
    return _needed(data, np.ascontiguousarray(amplitude, np.float64).reshape(-1, n, 6), rng.standard_normal((len(amplitude), n, 6)), permutation(n - 4), AFTER, CHECKS,
                   guess, float(low), float(high), float(near), rounds, bool(ideal), float(level))


@njit(parallel=True, cache=True)
def _lost(data, amplitude, noise, order, after, checks, sigma, rounds, ideal, level):
    out = np.empty(len(data), np.bool_)
    for i in prange(len(data)):
        x, soft = encode(data[i], order, after, checks), np.empty((data.shape[1] + 4, 6))
        receive(x, amplitude[i], noise[i], sigma, soft, ideal, level)
        out[i] = not decode(soft, data[i], order, after, checks, rounds)
    return out


def lost(amplitude, eb_n0_db, seed=1, ideal=False, rounds=10, level=0.0):
    """Which blocks are lost at this Eb/N0 in dB, the mean over all of the fading. ``amplitude``, ``ideal`` and ``level`` as in :func:`needed`."""
    n = amplitude.shape[1] // 6
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 2, (len(amplitude), n - 4)).astype(np.int8)
    return _lost(data, np.ascontiguousarray(amplitude, np.float64).reshape(-1, n, 6), rng.standard_normal((len(amplitude), n, 6)), permutation(n - 4), AFTER, CHECKS,
                 math.sqrt(3 / 10 ** (eb_n0_db / 10)), rounds, bool(ideal), float(level))
