"""Link metrics and exact uncoded error rates.

:func:`ber_awgn` is the exact bit error rate of the TS 38.211 Gray mappings with nearest-point
decisions in AWGN, computed from first principles: each axis is a Gray-coded PAM, and for every
transmitted level and bit the probability of landing in a decision region with the other bit
value is a difference of Gaussian tail probabilities. :func:`ber_rayleigh` averages it over
flat Rayleigh fading (unit mean power) by numerical integration.
"""
from __future__ import annotations

import math

import numpy as np

from .modulation import BITS, axis_levels, scheme_name

_erfc = np.vectorize(math.erfc, otypes=[float])


def _q(x):
    return 0.5 * _erfc(np.asarray(x, float) / math.sqrt(2))


def ber(bits_tx, bits_rx) -> float:
    a, b = np.asarray(bits_tx).ravel(), np.asarray(bits_rx).ravel()
    return float(np.mean(a != b)) if a.size else 0.0


def evm(x_ref, x_hat, percent: bool = True) -> float:
    """RMS error vector magnitude relative to the RMS reference power."""
    r, h = np.asarray(x_ref).ravel(), np.asarray(x_hat).ravel()
    e = np.sqrt(np.mean(np.abs(h - r) ** 2) / np.mean(np.abs(r) ** 2))
    return float(100 * e if percent else e)


def _axis_ber(levels, labels, sigma):
    order = np.argsort(levels)
    lv, lab = levels[order], labels[order]
    th = np.concatenate([[-np.inf], 0.5 * (lv[1:] + lv[:-1]), [np.inf]])
    m = lab.shape[1]
    tot = np.zeros(np.shape(sigma))
    for i, a in enumerate(lv):
        # probability of each decision region given level a
        cdf = 1 - _q((th[None, :] - a) / np.asarray(sigma)[..., None]) if np.ndim(sigma) else \
            1 - _q((th - a) / sigma)
        pr = np.diff(cdf, axis=-1)
        for j in range(m):
            wrong = lab[:, j] != lab[i, j]
            tot = tot + pr[..., wrong].sum(-1)
    return tot / (lv.size * m)


def ber_awgn(scheme: str, snr_db) -> np.ndarray:
    """Exact uncoded BER versus Es/N0 (dB) with unit-energy symbols."""
    sch = scheme_name(scheme)
    snr = 10 ** (np.asarray(snr_db, float) / 10)
    n0 = 1 / snr
    if sch in ("bpsk", "pi/2-bpsk"):
        return _q(np.sqrt(2 * snr))
    lv, lab = axis_levels(sch)
    sigma = np.sqrt(n0 / 2)
    return np.asarray(_axis_ber(lv, lab, sigma))


def ser_awgn(scheme: str, snr_db) -> np.ndarray:
    """Exact symbol error rate of square QAM (and BPSK) in AWGN."""
    sch = scheme_name(scheme)
    snr = 10 ** (np.asarray(snr_db, float) / 10)
    if sch in ("bpsk", "pi/2-bpsk"):
        return _q(np.sqrt(2 * snr))
    M = 2 ** BITS[sch]
    L = round(math.sqrt(M))
    d = np.sqrt(3 * snr / (2 * (M - 1)))                        # half distance / sigma, per axis
    p = 2 * (1 - 1 / L) * _q(np.sqrt(2) * d)
    return 1 - (1 - p) ** 2


def ber_rayleigh(scheme: str, snr_db, n: int = 1500) -> np.ndarray:
    """Uncoded BER in flat Rayleigh fading with perfect CSI (mean Es/N0 = ``snr_db``).

    Integrates the AWGN BER over the exponential SNR distribution on a logarithmic grid."""
    u = np.linspace(-25, 3.5, n)
    x = np.exp(u)
    w = np.exp(-x) * x * (u[1] - u[0])
    w[[0, -1]] *= 0.5
    s = np.atleast_1d(np.asarray(snr_db, float))
    out = np.array([np.sum(w * ber_awgn(scheme, v + 10 * np.log10(x))) for v in s])
    return out if np.ndim(snr_db) else out[0]
