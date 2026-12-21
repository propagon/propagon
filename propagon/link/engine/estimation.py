"""Pilot-based channel estimation on tensors: least squares at the pilots, then linear or
LMMSE interpolation over frequency and linear interpolation over time.

A pilot pattern is a set of (subcarrier, symbol) positions per transmit stream with known
symbols, the other streams silent there (as for DM-RS ports in different CDM groups, or any
custom 6G pilot grid). :func:`ls_estimate` divides out the pilots; :func:`interpolate` fills
the grid from them with fixed interpolation matrices, so the whole estimator is a few batched
matrix products, differentiable in the received grid. :class:`PilotPattern` holds a pattern;
NR DM-RS estimation with CDM despreading stays in :func:`propagon.link.estimate_channel`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..estimation import _interp_matrix, frequency_correlation
from ._core import ctensor


@dataclass
class PilotPattern:
    """Pilot positions and symbols per stream: ``subcarriers[t]`` (n_k,), ``symbols[t]`` (n_s,)
    and ``values[t]`` (n_s, n_k), on a grid of ``n_sc`` x ``n_symbols``."""

    n_sc: int
    n_symbols: int
    subcarriers: list
    symbols: list
    values: list

    @property
    def n_streams(self) -> int:
        return len(self.subcarriers)

    def mask(self) -> np.ndarray:
        """Boolean ``(n_streams, n_sc, n_symbols)``: where each stream sends a pilot."""
        m = np.zeros((self.n_streams, self.n_sc, self.n_symbols), bool)
        for t in range(self.n_streams):
            m[t][np.ix_(self.subcarriers[t], self.symbols[t])] = True
        return m

    def grid(self, dtype=torch.complex128, device=None) -> torch.Tensor:
        """The pilots on an otherwise empty grid ``(n_streams, n_sc, n_symbols)``."""
        g = np.zeros((self.n_streams, self.n_sc, self.n_symbols), complex)
        for t in range(self.n_streams):
            g[t][np.ix_(self.subcarriers[t], self.symbols[t])] = np.asarray(self.values[t]).T
        return torch.as_tensor(g, device=device).to(dtype)

    @classmethod
    def block(cls, n_sc: int, n_symbols: int, n_streams: int = 1, k_step: int = 2, symbols=(2, 11),
              rng=None) -> "PilotPattern":
        """A comb pattern: every ``k_step``-th subcarrier (stream t offset by t) on ``symbols``,
        random QPSK values."""
        rng = np.random.default_rng(rng)
        if n_streams > k_step:
            raise ValueError("at most k_step streams fit in a comb")
        sc, sy, va = [], [], []
        for t in range(n_streams):
            k = np.arange(t, n_sc, k_step)
            s = np.asarray(symbols, int)
            v = (rng.choice([-1, 1], (s.size, k.size)) + 1j * rng.choice([-1, 1], (s.size, k.size))) / np.sqrt(2)
            sc.append(k), sy.append(s), va.append(v)
        return cls(n_sc, n_symbols, sc, sy, va)


def ls_estimate(y, pattern: PilotPattern):
    """Least-squares estimates at the pilots: list over streams of ``(..., n_rx, n_s, n_k)``."""
    yt = ctensor(y)
    out = []
    for t in range(pattern.n_streams):
        k = torch.as_tensor(pattern.subcarriers[t], device=yt.device)
        s = torch.as_tensor(pattern.symbols[t], device=yt.device)
        v = torch.as_tensor(np.asarray(pattern.values[t]), device=yt.device).to(yt.dtype)
        yp = yt[..., k, :][..., s]                                           # (..., R, n_k, n_s)
        out.append(yp.transpose(-1, -2) / v)                                 # (..., R, n_s, n_k)
    return out


def interpolate(h_ls, pattern: PilotPattern, frequency: str = "linear", delay_spread: float | None = None,
                scs: float | None = None, n0: float = 0.0) -> torch.Tensor:
    """Full-grid estimate ``(..., n_symbols, n_sc, n_rx, n_streams)`` from :func:`ls_estimate`.

    ``frequency`` is ``"linear"`` (edges held) or ``"lmmse"`` (needs ``delay_spread`` in s,
    ``scs`` in Hz and the noise variance ``n0``: Wiener filter with the exponential delay
    profile of :func:`propagon.link.estimation.frequency_correlation`); time is linear between
    the pilot symbols, held outside them.
    """
    outs = []
    for t, h in enumerate(h_ls):
        kp = np.asarray(pattern.subcarriers[t])
        sp = np.asarray(pattern.symbols[t])
        kd = np.arange(pattern.n_sc)
        if frequency == "linear":
            Wf = _interp_matrix(kp, kd)
        elif frequency == "lmmse":
            if delay_spread is None or scs is None:
                raise ValueError("LMMSE interpolation needs delay_spread and scs")
            r = lambda a, b: frequency_correlation((a[:, None] - b[None, :]) * scs, delay_spread)
            Rpp, Rdp = r(kp, kp), r(kd, kp)
            Wf = Rdp @ np.linalg.inv(Rpp + max(n0, 1e-6) * np.eye(kp.size))
        else:
            raise ValueError("frequency must be 'linear' or 'lmmse'")
        Wt = _interp_matrix(sp, np.arange(pattern.n_symbols))
        Wf_t = torch.as_tensor(Wf, device=h.device).to(h.dtype)
        Wt_t = torch.as_tensor(Wt, device=h.device).to(h.dtype)
        full = torch.einsum("kp,...rsp,ls->...lkr", Wf_t, h, Wt_t)            # (..., S, K, R)
        outs.append(full)
    return torch.stack(outs, dim=-1)


class LSEstimator(torch.nn.Module):
    """Block form: received grid ``(..., n_rx, n_sc, n_symbols)`` -> channel estimate."""

    def __init__(self, pattern: PilotPattern, frequency: str = "linear", delay_spread=None, scs=None, n0=0.0):
        super().__init__()
        self.pattern, self.frequency = pattern, frequency
        self.delay_spread, self.scs, self.n0 = delay_spread, scs, n0

    def forward(self, y):
        return interpolate(ls_estimate(y, self.pattern), self.pattern, self.frequency, self.delay_spread,
                           self.scs, self.n0)
