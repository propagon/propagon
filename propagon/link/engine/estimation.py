"""Pilot-based channel estimation on tensors: least squares at the pilots, then nearest,
linear or LMMSE interpolation over frequency and nearest, linear, averaged or LMMSE over time.

A pilot pattern is a set of (subcarrier, symbol) positions per transmit stream with known
symbols, the other streams silent there (as for DM-RS ports in different CDM groups, or any
custom 6G pilot grid). :func:`ls_estimate` divides out the pilots; :func:`interpolate` fills
the grid from them with fixed interpolation matrices, so the whole estimator is a few batched
matrix products, differentiable in the received grid. :class:`PilotPattern` holds a pattern;
NR DM-RS estimation with CDM despreading stays in :func:`propagon.link.estimate_channel`.
"""
from __future__ import annotations

import numpy as np
import torch

from ..estimation import _interp_matrix, frequency_correlation
from ..pilots import PilotPattern, _linear, _nearest, _wiener
from ._core import ctensor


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
                scs: float | None = None, n0: float = 0.0, time: str = "linear", freq_cov=None,
                time_cov=None, edges: str = "hold") -> torch.Tensor:
    """Full-grid estimate ``(..., n_symbols, n_sc, n_rx, n_streams)`` from :func:`ls_estimate`.

    ``frequency``: ``"nearest"``, ``"linear"`` (edges held) or ``"lmmse"`` (Wiener filter with
    ``freq_cov`` (n_sc, n_sc), or the exponential profile of ``delay_spread`` in s at ``scs``
    Hz, and the noise variance ``n0``).  ``time``: ``"nearest"``, ``"linear"``, ``"average"``
    (mean of the pilot symbols) or ``"lmmse"`` (needs ``time_cov``).  ``edges``: linear
    interpolation holds (``"hold"``) or extrapolates (``"extrapolate"``) beyond the pilots.  Fixed matrices, so the
    estimator is a few batched products, differentiable in the received grid.  With
    ``"lmmse"`` on both axes and equal pilot powers it equals
    :func:`propagon.link.pilots.interpolate` (``method="lmmse"``).
    """
    outs = []
    for t, h in enumerate(h_ls):
        kp = np.asarray(pattern.subcarriers[t])
        sp = np.asarray(pattern.symbols[t])
        vals = np.abs(np.asarray(pattern.values[t])) ** 2
        kd, sd = np.arange(pattern.n_sc), np.arange(pattern.n_symbols)
        ef = None
        if frequency == "linear":
            Wf = _linear(kp, kd, edges)
        elif frequency == "nearest":
            Wf = _nearest(kp, kd)
        elif frequency == "lmmse":
            if freq_cov is None:
                if delay_spread is None or scs is None:
                    raise ValueError("LMMSE interpolation needs freq_cov, or delay_spread and scs")
                freq_cov = frequency_correlation((kd[:, None] - kd[None, :]) * scs, delay_spread)
            Wf, ef = _wiener(np.asarray(freq_cov, complex), kp, np.full(kp.size, max(n0, 1e-6)) / vals.mean())
        else:
            raise ValueError("frequency must be 'nearest', 'linear' or 'lmmse'")
        if time == "linear":
            Wt = _linear(sp, sd, edges)
        elif time == "nearest":
            Wt = _nearest(sp, sd)
        elif time == "average":
            Wt = np.full((pattern.n_symbols, sp.size), 1.0 / sp.size)
        elif time == "lmmse":
            if time_cov is None:
                raise ValueError("time='lmmse' needs time_cov")
            if ef is None:
                raise ValueError("time='lmmse' needs frequency='lmmse'")
            pw = np.real(np.diag(np.asarray(freq_cov)))
            sc = pw / np.maximum(pw - ef, 1e-12)                 # unbias the frequency pass
            Wts = [_wiener(np.asarray(time_cov, complex), sp, np.full(sp.size, e * c))[0] * c for e, c in zip(ef, sc)]
            Wt = np.stack(Wts)                                                   # (K, S, n_s)
        else:
            raise ValueError("time must be 'nearest', 'linear', 'average' or 'lmmse'")
        Wf_t = torch.as_tensor(Wf, device=h.device).to(h.dtype)
        Wt_t = torch.as_tensor(Wt, device=h.device).to(h.dtype)
        hf = torch.einsum("kp,...rsp->...rsk", Wf_t, h)                          # (..., R, n_s, K)
        if Wt.ndim == 3:
            full = torch.einsum("kls,...rsk->...lkr", Wt_t, hf)
        else:
            full = torch.einsum("ls,...rsk->...lkr", Wt_t, hf)
        outs.append(full)
    return torch.stack(outs, dim=-1)


class LSEstimator(torch.nn.Module):
    """Block form: received grid ``(..., n_rx, n_sc, n_symbols)`` -> channel estimate."""

    def __init__(self, pattern: PilotPattern, frequency: str = "linear", delay_spread=None, scs=None, n0=0.0,
                 time: str = "linear", freq_cov=None, time_cov=None):
        super().__init__()
        self.pattern, self.frequency, self.time = pattern, frequency, time
        self.delay_spread, self.scs, self.n0 = delay_spread, scs, n0
        self.freq_cov, self.time_cov = freq_cov, time_cov

    def forward(self, y):
        return interpolate(ls_estimate(y, self.pattern), self.pattern, self.frequency, self.delay_spread,
                           self.scs, self.n0, self.time, self.freq_cov, self.time_cov)
