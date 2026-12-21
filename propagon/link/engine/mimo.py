"""Equalisation and soft MIMO detection on tensors.

:func:`equalize` mirrors :func:`propagon.link.equalize` (ZF / unbiased MMSE per resource
element) and :func:`detect` mirrors :func:`propagon.link.detect` (ZF, MMSE, max-log ML and
K-best sphere decoding), batched over leading axes. The linear detectors and ML are
differentiable in ``y``, ``H`` and ``n0``; K-best is differentiable in its metrics for the
paths it keeps.
"""
from __future__ import annotations

import itertools

import torch

from .. import modulation as _np_mod
from ._core import ctensor, rtensor
from .mapping import constellation, demodulate
from ..detection import KBEST_LLR_MAX


def layer_map(d, n_layers: int) -> torch.Tensor:
    """Symbols of one codeword (last axis) onto ``n_layers`` layers: ``(..., v, M / v)``."""
    d = ctensor(d) if not isinstance(d, torch.Tensor) else d
    v = int(n_layers)
    if not 1 <= v <= 4:
        raise ValueError("one codeword carries 1 to 4 layers (TS 38.211 Table 7.3.1.3-1)")
    if d.shape[-1] % v:
        raise ValueError(f"{d.shape[-1]} symbols do not split onto {v} layers")
    return d.reshape(d.shape[:-1] + (-1, v)).transpose(-1, -2)


def layer_demap(x) -> torch.Tensor:
    return x.transpose(-1, -2).reshape(x.shape[:-2] + (-1,))


def _linear(y, H, n0, method):
    """y (..., R), H (..., R, U), n0 (...) -> x (..., U), var (..., U)."""
    Hh = H.conj().transpose(-1, -2)
    A = Hh @ H
    U = H.shape[-1]
    eye = torch.eye(U, dtype=H.dtype, device=H.device)
    if method == "zf":
        Ai = torch.linalg.inv(A + 1e-12 * eye)
        x = (Ai @ (Hh @ y[..., None]))[..., 0]
        var = n0[..., None] * torch.diagonal(Ai, dim1=-2, dim2=-1).real
    elif method == "mmse":
        G = torch.linalg.solve(A + n0[..., None, None].to(H.dtype) * eye, Hh)
        mu = torch.clamp(torch.diagonal(G @ H, dim1=-2, dim2=-1).real, 1e-12, 1 - 1e-12)
        x = (G @ y[..., None])[..., 0] / mu
        var = (1 - mu) / mu
    else:
        raise ValueError("method must be 'zf' or 'mmse'")
    return x, var


def equalize(y, H, n0, method: str = "mmse"):
    """Equalise received grids ``y (..., n_rx, n_sc, n_symbols)`` with ``H (..., n_symbols, n_sc,
    n_rx, n_layers)``; returns ``(x_hat, noise_var)``, each ``(..., n_layers, n_sc, n_symbols)``.

    ``n0`` is a scalar or a tensor broadcasting against the leading axes.
    """
    y = ctensor(y)
    if y.dim() == 2:
        y = y[None]
    Ht = ctensor(H, like=y)
    Y = y.movedim(-3, -1).transpose(-3, -2)                        # (..., S, K, R)
    n0 = torch.clamp(rtensor(n0, like=y), min=1e-30)
    n0 = n0.reshape(n0.shape + (1, 1)) if n0.dim() else n0
    lead = torch.broadcast_shapes(Y.shape[:-1], Ht.shape[:-2], n0.shape)
    x, var = _linear(Y.expand(lead + Y.shape[-1:]), Ht.expand(lead + Ht.shape[-2:]), n0.expand(lead), method)
    # (..., S, K, U) -> (..., U, K, S)
    return x.movedim(-1, -3).transpose(-2, -1), var.movedim(-1, -3).transpose(-2, -1)


def _symbol_llrs(m, lab, n0):
    """Max-log LLRs (..., q) from metrics ``m (..., M)`` per constellation point."""
    fin = torch.isfinite(m)
    big = torch.where(fin, m, torch.tensor(-float("inf"), dtype=m.dtype, device=m.device)).amax(-1, keepdim=True)
    n0 = torch.as_tensor(n0, dtype=m.dtype, device=m.device)
    big = torch.maximum(big, m.amin(-1, keepdim=True) + KBEST_LLR_MAX * n0[..., None])
    m = torch.where(fin, m, big)
    one = lab.T.bool()                                              # (q, M)
    inf = torch.tensor(float("inf"), dtype=m.dtype, device=m.device)
    m1 = torch.where(one, m[..., None, :], inf).amin(-1)
    m0 = torch.where(~one, m[..., None, :], inf).amin(-1)
    return (m1 - m0) / n0[..., None]


def _ml(y, H, n0, pts, lab, max_hypotheses):
    R, U = H.shape[-2:]
    M = pts.numel()
    nh = M ** U
    if nh > max_hypotheses:
        raise ValueError(f"ML over {nh} hypotheses: use method='kbest' (or raise max_hypotheses)")
    idx = torch.tensor(list(itertools.product(range(M), repeat=U)), device=y.device)
    X = pts[idx]                                                    # (nh, U)
    e = y[..., :, None] - H @ X.T                                   # (..., R, nh)
    d = (e.real ** 2 + e.imag ** 2).sum(-2)
    d = d.reshape(d.shape[:-1] + (M,) * U)
    lead = d.dim() - U
    outs = []
    for u in range(U):
        dims = tuple(lead + w for w in range(U) if w != u)
        mu = d.amin(dim=dims) if dims else d
        outs.append(_symbol_llrs(mu, lab, n0))
    return torch.stack(outs, dim=-2)


def _kbest(y, H, n0, pts, lab, k):
    n, R, U = H.shape
    M = pts.numel()
    if R < U:
        raise ValueError("K-best needs at least as many receive antennas as layers")
    order = torch.argsort((H.abs() ** 2).sum(1), dim=1, stable=True)
    Hp = torch.gather(H, 2, order[:, None, :].expand(n, R, U))
    Q, Rm = torch.linalg.qr(Hp)
    z = torch.einsum("nru,nr->nu", Q.conj(), y)
    ar = torch.arange(n, device=y.device)[:, None]
    if U == 1:
        d = (z[:, :1] - Rm[:, 0, 0, None] * pts[None]).abs() ** 2
        return _symbol_llrs(d, lab, n0)[:, None]
    d = (z[:, U - 1, None] - Rm[:, U - 1, U - 1, None] * pts[None]).abs() ** 2
    paths = torch.arange(M, device=y.device).expand(n, M)[..., None]
    if k < M:
        sel = torch.topk(d, k, dim=1, largest=False).indices
        d, paths = d[ar, sel], paths[ar, sel]
    for i in range(U - 2, 0, -1):
        sym = pts[paths.flip(-1)]
        c = torch.einsum("nj,npj->np", Rm[:, i, i + 1:], sym)
        cand = d[..., None] + (z[:, i, None, None] - c[..., None] - Rm[:, i, i, None, None] * pts).abs() ** 2
        P = paths.shape[1]
        new = torch.cat([paths[:, :, None, :].expand(n, P, M, paths.shape[2]),
                         torch.arange(M, device=y.device)[None, None, :, None].expand(n, P, M, 1)], dim=3)
        cand, new = cand.reshape(n, P * M), new.reshape(n, P * M, -1)
        if k < P * M:
            sel = torch.topk(cand, k, dim=1, largest=False).indices
            d, paths = cand[ar, sel], new[ar, sel]
        else:
            d, paths = cand, new
    sym = pts[paths.flip(-1)]
    c = torch.einsum("nj,npj->np", Rm[:, 0, 1:], sym)
    full = d[..., None] + (z[:, 0, None, None] - c[..., None] - Rm[:, 0, 0, None, None] * pts).abs() ** 2
    q = lab.shape[1]
    out = torch.empty((n, U, q), dtype=full.dtype, device=y.device)
    m0 = full.amin(1)
    best_p = full.amin(2)
    inf = torch.tensor(float("inf"), dtype=full.dtype, device=y.device)
    out[ar[:, 0], order[:, 0]] = _symbol_llrs(m0, lab, n0)
    for t in range(1, U):
        col = paths[..., U - 1 - t]
        mt = torch.where(col[..., None] == torch.arange(M, device=y.device), best_p[..., None], inf).amin(1)
        out[ar[:, 0], order[:, t]] = _symbol_llrs(mt, lab, n0)
    return out


def detect(y, H, n0, scheme: str, method: str = "mmse", k: int = 16, demapper: str = "maxlog",
           max_hypotheses: int = 1 << 16) -> torch.Tensor:
    """LLRs ``(..., n_layers, q)`` of ``y (..., n_rx)`` with ``H (..., n_rx, n_layers)``.

    Same methods and conventions as :func:`propagon.link.detect`; ``n0`` broadcasts against the
    leading axes.
    """
    y = ctensor(y)
    if y.dim() == 1:
        y = y[:, None]
    Ht = ctensor(H, like=y)
    if Ht.dim() == y.dim():                                         # one layer: (..., n_rx)
        Ht = Ht[..., None]
    sch = _np_mod.scheme_name(scheme)
    q = _np_mod.BITS[sch]
    lead = torch.broadcast_shapes(y.shape[:-1], Ht.shape[:-2])
    y = y.expand(lead + y.shape[-1:])
    Ht = Ht.expand(lead + Ht.shape[-2:])
    n0v = torch.clamp(torch.broadcast_to(rtensor(n0, like=y), lead), min=1e-30)
    U = Ht.shape[-1]
    if method in ("zf", "mmse"):
        x, var = _linear(y, Ht, n0v, method)
        L = demodulate(x, sch, var, demapper)                       # (..., U q) layer-major
        return L.reshape(lead + (U, q))
    if sch == "pi/2-bpsk":
        raise ValueError("ML and K-best detection support BPSK and QAM, not pi/2-BPSK")
    pts, lab = constellation(sch, y.dtype, y.device)
    if method == "ml":
        return _ml(y, Ht, n0v, pts, lab, max_hypotheses)
    if method == "kbest":
        R = Ht.shape[-2]
        out = _kbest(y.reshape(-1, R), Ht.reshape(-1, R, U), n0v.reshape(-1), pts, lab, max(1, int(k)))
        return out.reshape(lead + (U, q))
    raise ValueError("method must be 'zf', 'mmse', 'ml' or 'kbest'")


class Equalizer(torch.nn.Module):
    def __init__(self, method: str = "mmse"):
        super().__init__()
        self.method = method

    def forward(self, y, H, n0):
        return equalize(y, H, n0, self.method)


class Detector(torch.nn.Module):
    def __init__(self, scheme: str, method: str = "mmse", k: int = 16, demapper: str = "maxlog"):
        super().__init__()
        self.scheme, self.method, self.k, self.demapper = scheme, method, int(k), demapper

    def forward(self, y, H, n0):
        return detect(y, H, n0, self.scheme, self.method, self.k, self.demapper)
