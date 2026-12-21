"""NR LDPC codes on tensors (TS 38.212 Clauses 5.2.2, 5.3.2, 5.4.2).

Same base graphs, lifting sizes, encoder, decoders and rate matching as
:mod:`propagon.link.ldpc`, on any device and batched over leading axes:

* :func:`ldpc_encode` - systematic encoding; the extension parities of all rows come out of
  one gather and one segmented sum;
* :func:`ldpc_decode` - layered decoding (``schedule="layered"``: the NumPy decoder's order and
  results, exact sum-product or min-sum variants, early stopping per block) or flooding
  (``"flooding"``: every check at once, one gather per iteration, the faster schedule on a
  GPU); both are differentiable with respect to the LLRs and to the min-sum ``alpha`` and
  ``beta``, so they can sit inside a trained chain;
* :func:`ldpc_rate_match` / :func:`ldpc_rate_recover` and :func:`ldpc_observable`.
"""
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch

from .. import ldpc as _np
from ._core import rtensor, tensor

LLR_KNOWN = _np.LLR_KNOWN
ldpc_segmentation = _np.ldpc_segmentation
ldpc_k0 = _np.ldpc_k0
lifting_sizes = _np.lifting_sizes


class _TGraph:
    """Index tensors of one lifted graph on one device."""

    def __init__(self, bg: int, Z: int, device):
        g = _np._graph(bg, Z)
        self.g, self.Z, self.device = g, Z, device
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.int64, device=device)
        self.var_idx = t(g.var_idx)                                      # (E, Z)
        self.row_ptr = [int(x) for x in g.row_ptr]
        self.edge_row = t(g.edge_row)
        # encoder plan
        kb, c = g.kb, g.edge_col
        core = set(range(kb, kb + 4))
        self.core_rows = list(g.core_rows)
        self.lam_edges = {i: t([e for e in range(g.row_ptr[i], g.row_ptr[i + 1]) if c[e] not in core])
                          for i in self.core_rows}
        self.peel = []
        for i, col in g.peel:
            es = list(range(g.row_ptr[i], g.row_ptr[i + 1]))
            e_u = next(e for e in es if c[e] == col)
            self.peel.append((t([e for e in es if c[e] != col]), col, int(g.edge_shift[e_u])))
        ext = [(e, i) for i in range(4, g.rows) for e in range(g.row_ptr[i], g.row_ptr[i + 1]) if c[e] != kb + i]
        self.ext_edges = t([e for e, _ in ext])
        self.ext_rows = t([i - 4 for _, i in ext])
        diag = [next(e for e in range(g.row_ptr[i], g.row_ptr[i + 1]) if c[e] == kb + i) for i in range(4, g.rows)]
        z = np.arange(Z)
        self.ext_unroll = t((z[None, :] - g.edge_shift[diag][:, None]) % Z)     # (rows-4, Z)
        self.deg = np.diff(g.row_ptr)                                    # row degrees (flooding)


@lru_cache(maxsize=64)
def _tgraph(bg: int, Z: int, device: str) -> _TGraph:
    return _TGraph(int(bg), int(Z), torch.device(device))


def _graph_for(bg, Z, x):
    return _tgraph(int(bg), int(Z), str(x.device))


def _roll(t, shift):
    """np.roll(t, shift) on the last axis."""
    return torch.roll(t, int(shift), dims=-1)


def ldpc_encode(bits, bg: int, Z: int) -> torch.Tensor:
    """Encode ``c`` (..., K) into ``d`` (..., N) (int8); filler bits must be 0."""
    c = tensor(bits)
    tg = _graph_for(bg, Z, c)
    g = tg.g
    if c.shape[-1] != g.K:
        raise ValueError(f"expected K = {g.K} bits per block, got {c.shape[-1]}")
    lead = c.shape[:-1]
    n = int(np.prod(lead)) if lead else 1
    kb = g.kb
    x = torch.zeros((n, g.cols * Z), dtype=torch.int64, device=c.device)
    x[:, :g.K] = c.reshape(n, g.K).to(torch.int64)

    def esum(edges):
        return torch.remainder(x[:, tg.var_idx[edges]].sum(1), 2)        # (n, Z)

    s = torch.zeros((n, Z), dtype=torch.int64, device=c.device)
    for i in tg.core_rows:
        s = s + esum(tg.lam_edges[i])
    x[:, kb * Z:(kb + 1) * Z] = _roll(torch.remainder(s, 2), g.p0_shift)
    for edges, col, shift in tg.peel:
        x[:, col * Z:(col + 1) * Z] = _roll(esum(edges), shift)
    nr = g.rows - 4
    vals = x[:, tg.var_idx[tg.ext_edges]]                                 # (n, e, Z)
    t = torch.zeros((n, nr, Z), dtype=torch.int64, device=c.device).index_add_(1, tg.ext_rows, vals)
    t = torch.remainder(t, 2)
    t = torch.gather(t, 2, tg.ext_unroll[None].expand(n, nr, Z))
    x[:, (kb + 4) * Z:] = t.reshape(n, nr * Z)
    return x[:, 2 * Z:].to(torch.int8).reshape(lead + (g.N,))


def syndrome(x, bg: int, Z: int) -> torch.Tensor:
    """Parity checks ``(..., rows Z)`` of full codewords ``x`` (..., cols Z) (zero for a codeword)."""
    xt = tensor(x)
    tg = _graph_for(bg, Z, xt)
    g = tg.g
    lead = xt.shape[:-1]
    v = xt.reshape(-1, g.cols * Z).to(torch.int64)[:, tg.var_idx]         # (n, E, Z)
    s = torch.zeros((v.shape[0], g.rows, Z), dtype=torch.int64, device=xt.device).index_add_(1, tg.edge_row, v)
    return torch.remainder(s, 2).reshape(lead + (g.rows * Z,))


class LDPCResult(NamedTuple):
    bits: torch.Tensor        # (..., K) hard decisions (int8)
    llr: torch.Tensor         # (..., K) a-posteriori LLRs (differentiable)
    iterations: torch.Tensor  # (...) iterations used
    converged: torch.Tensor   # (...) all parity checks satisfied


def _tiny(dtype):
    return torch.finfo(dtype).tiny


def _check_update(Q, algorithm, alpha, beta, dim=0):
    """Extrinsic check messages along ``dim`` (the edges of one check)."""
    if algorithm == "bp":
        t = torch.tanh(0.5 * Q)
        if torch.is_grad_enabled() and t.requires_grad:
            # extrinsic product from prefix and suffix products: no division, so gradients stay
            # finite where a message is exactly zero (punctured bits); equal to rounding
            one = torch.ones_like(t.narrow(dim, 0, 1))
            pre = torch.cumprod(torch.cat([one, t.narrow(dim, 0, t.shape[dim] - 1)], dim), dim)
            rev = torch.flip(t, (dim,))
            suf = torch.flip(torch.cumprod(torch.cat([one, rev.narrow(dim, 0, t.shape[dim] - 1)], dim), dim), (dim,))
            p = pre * suf
        else:
            t = torch.where(t == 0, torch.full_like(t, _tiny(t.dtype)), t)
            p = torch.prod(t, dim=dim, keepdim=True) / t
        eps = torch.finfo(t.dtype).eps
        p = torch.clamp(p, -1.0 + eps, 1.0 - eps)
        return torch.log((1.0 + p) / (1.0 - p))
    a = Q.abs()
    neg = Q < 0
    flip = neg ^ (torch.remainder(neg.sum(dim, keepdim=True), 2) == 1)
    m1, i1 = a.min(dim, keepdim=True)
    is1 = a == m1
    m2 = torch.where(is1, torch.full_like(a, float("inf")), a).amin(dim, keepdim=True)
    m2 = torch.where(is1.sum(dim, keepdim=True) > 1, m1, m2)
    mag = torch.where(is1, m2, m1)
    if algorithm == "nms":
        mag = mag * alpha
    elif algorithm == "oms":
        mag = torch.clamp(mag - beta, min=0.0)
    elif algorithm != "ms":
        raise ValueError("algorithm must be 'bp', 'nms', 'oms' or 'ms'")
    return torch.where(flip, -mag, mag)


def _n_rows(L, g, Z):
    used = torch.nonzero(torch.any(L.reshape(g.cols, -1) != 0, dim=1)).flatten()
    last = int(used.max()) if used.numel() else g.kb + 3
    return min(g.rows, max(4, last - g.kb + 1))


def ldpc_decode(llr, bg: int, Z: int, n_filler: int = 0, max_iter: int = 20, algorithm: str = "bp",
                alpha=0.75, beta=0.5, early_stop: bool = True, schedule: str = "layered") -> LDPCResult:
    """Decode rate-recovered LLRs ``llr`` (..., N) of ``d``; see :func:`propagon.link.ldpc_decode`.

    ``schedule="layered"`` gives the NumPy decoder's results; ``"flooding"`` updates every check
    at once. ``alpha`` / ``beta`` may be tensors (trainable). Early-stopped blocks keep the LLRs
    of the iteration where all their checks first held.
    """
    if algorithm not in ("bp", "nms", "oms", "ms"):
        raise ValueError("algorithm must be 'bp', 'nms', 'oms' or 'ms'")
    if schedule not in ("layered", "flooding"):
        raise ValueError("schedule must be 'layered' or 'flooding'")
    y = rtensor(llr)
    tg = _graph_for(bg, Z, y)
    g = tg.g
    if y.shape[-1] != g.N:
        raise ValueError(f"expected N = {g.N} LLRs per block, got {y.shape[-1]}")
    lead = y.shape[:-1]
    y = y.reshape(-1, g.N)
    if algorithm != "bp" and y.dtype == torch.float64:
        y = y.to(torch.float32)                  # min-sum runs in single precision, as in NumPy
    n = y.shape[0]
    dt = y.dtype
    L = torch.cat([torch.zeros((2 * Z, n), dtype=dt, device=y.device), y.T], dim=0)
    if n_filler:
        known = torch.zeros((g.cols * Z, 1), dtype=torch.bool, device=y.device)
        known[g.K - n_filler:g.K] = True
        L = torch.where(known, torch.full_like(L, LLR_KNOWN), L)
    n_rows = _n_rows(L, g, Z)
    ptr = tg.row_ptr
    e_end = ptr[n_rows]
    vidx = tg.var_idx[:e_end]
    active = torch.arange(n, device=y.device)
    out = torch.zeros((g.K, n), dtype=dt, device=y.device)
    iters = torch.full((n,), int(max_iter), dtype=torch.int32, device=y.device)
    conv = torch.zeros(n, dtype=torch.bool, device=y.device)
    if schedule == "layered":
        R = [torch.zeros((ptr[i + 1] - ptr[i], Z, n), dtype=dt, device=y.device) for i in range(n_rows)]
    else:
        # edges regrouped so that rows of equal degree are contiguous: one check update per
        # distinct degree, no padding
        deg = tg.deg[:n_rows]
        groups = [np.flatnonzero(deg == dd) for dd in np.unique(deg)]
        perm = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for grp in groups for i in grp])
        sizes = [(len(grp), int(deg[grp[0]])) for grp in groups]
        vperm = tg.var_idx[torch.as_tensor(perm, device=y.device)]       # (E, Z)
        flat = vperm.reshape(-1)
        ch = L
        Rp = torch.zeros((e_end, Z, n), dtype=dt, device=y.device)
    for it in range(1, int(max_iter) + 1):
        if schedule == "layered":
            graph = torch.is_grad_enabled() and (L.requires_grad or isinstance(alpha, torch.Tensor) and
                                                 alpha.requires_grad or isinstance(beta, torch.Tensor) and
                                                 beta.requires_grad)
            for i in range(n_rows):
                idx = tg.var_idx[ptr[i]:ptr[i + 1]]
                Q = L[idx] - R[i]
                Rn = _check_update(Q, algorithm, alpha, beta)
                L = L.index_put((idx,), Q + Rn) if graph else L.index_put_((idx,), Q + Rn)
                R[i] = Rn
        else:
            Q = L[vperm] - Rp                                            # (E, Z, n)
            parts, e0 = [], 0
            for r, dd in sizes:
                q = Q[e0:e0 + r * dd].reshape((r, dd) + Q.shape[1:])
                parts.append(_check_update(q, algorithm, alpha, beta, dim=1).reshape((r * dd,) + Q.shape[1:]))
                e0 += r * dd
            Rp = torch.cat(parts, dim=0)
            L = ch.index_add(0, flat, Rp.reshape(-1, Rp.shape[-1]))
        if not early_stop and it < max_iter:
            continue
        hard = (L < 0).to(torch.int64)
        s = torch.zeros((n_rows, Z, L.shape[1]), dtype=torch.int64, device=y.device)
        s = s.index_add_(0, tg.edge_row[:e_end], hard[vidx])
        ok = ~torch.any(torch.remainder(s, 2).bool(), dim=(0, 1))
        if it == max_iter:
            out = _put_cols(out, active, L[:g.K])
            conv = conv.index_put((active,), ok)
            break
        if bool(ok.any()):
            done = active[ok]
            out = _put_cols(out, done, L[:g.K, ok])
            iters = iters.index_put((done,), torch.tensor(it, dtype=torch.int32, device=y.device))
            conv = conv.index_put((done,), torch.ones_like(done, dtype=torch.bool))
            keep = ~ok
            active, L = active[keep], L[:, keep]
            if schedule == "layered":
                R = [r[:, :, keep] for r in R]
            else:
                ch, Rp = ch[:, keep], Rp[..., keep]
            if active.numel() == 0:
                break
    out = out.T
    bits = (out < 0).to(torch.int8)
    return LDPCResult(bits.reshape(lead + (g.K,)), out.reshape(lead + (g.K,)), iters.reshape(lead),
                      conv.reshape(lead))


def _put_cols(out, cols, vals):
    """``out[:, cols] = vals`` without an in-place write (keeps the graph for autograd)."""
    return out.index_copy(1, cols, vals)


def ldpc_observable(llr, bg: int, Z: int, n_filler: int = 0, max_iter: int = 20) -> torch.Tensor:
    """Bits of ``c`` (..., K) that channel information reaches (erasure decoding), as
    :func:`propagon.link.ldpc_observable`."""
    y = tensor(llr)
    tg = _graph_for(bg, Z, y)
    g = tg.g
    lead = y.shape[:-1]
    y = y.reshape(-1, g.N)
    n = y.shape[0]
    known = torch.zeros((g.cols * Z, n), dtype=torch.bool, device=y.device)
    known[2 * Z:] = (y != 0).T
    if n_filler:
        known[g.K - n_filler:g.K] = True
    used = torch.nonzero(torch.any(known.reshape(g.cols, Z * n), dim=1)).flatten()
    last = int(used.max()) if used.numel() else g.kb + 3
    n_rows = min(g.rows, max(4, last - g.kb + 1))
    ptr = tg.row_ptr
    for _ in range(int(max_iter)):
        changed = False
        for i in range(n_rows):
            idx = tg.var_idx[ptr[i]:ptr[i + 1]]
            k = known[idx]
            one = (~k).sum(0) == 1
            if bool(one.any()):
                known[idx] = k | one[None]
                changed = True
        if not changed:
            break
    return known[:g.K].T.reshape(lead + (g.K,))


# --- rate matching ---------------------------------------------------------------------------
def _sel(E, rv, bg, Z, n_filler, ncb, device):
    idx, nv = _np._selection(int(E), int(rv), int(bg), int(Z), int(n_filler), _np._ncb(bg, Z, ncb))
    return torch.as_tensor(idx, device=device), nv


def ldpc_rate_match(d, E: int, rv: int, Qm: int, bg: int, Z: int, n_filler: int = 0, ncb=None) -> torch.Tensor:
    """Bit selection and interleaving: ``d`` (..., N) -> ``f`` (..., E)."""
    E, Qm = int(E), int(Qm)
    if E % Qm:
        raise ValueError("E must be a multiple of Qm")
    dt = tensor(d)
    idx, _ = _sel(E, rv, bg, Z, n_filler, ncb, dt.device)
    e = dt[..., idx]
    lead = e.shape[:-1]
    return e.reshape(lead + (Qm, E // Qm)).transpose(-1, -2).reshape(lead + (E,))


def ldpc_rate_recover(llr, rv: int, Qm: int, bg: int, Z: int, n_filler: int = 0, ncb=None,
                      buffer=None) -> torch.Tensor:
    """Soft inverse of :func:`ldpc_rate_match` (repeats add, unsent bits 0, filler known), with
    optional HARQ ``buffer`` (..., N) to add to. Differentiable."""
    f = rtensor(llr)
    E, Qm = f.shape[-1], int(Qm)
    lead = f.shape[:-1]
    e = f.reshape(lead + (E // Qm, Qm)).transpose(-1, -2).reshape(lead + (E,))
    N = (66 if int(bg) == 1 else 50) * int(Z)
    idx, _ = _sel(E, rv, bg, Z, n_filler, ncb, f.device)
    base = torch.zeros(lead + (N,), dtype=f.dtype, device=f.device) if buffer is None else rtensor(buffer, like=f)
    out = base.index_add(-1, idx, e)
    if n_filler:
        K = _np._DIMS[int(bg)][2] * int(Z)
        m = torch.zeros(N, dtype=torch.bool, device=f.device)
        m[K - int(n_filler) - 2 * int(Z):K - 2 * int(Z)] = True
        out = torch.where(m, torch.full_like(out, LLR_KNOWN), out)
    return out


class LDPCEncoder(torch.nn.Module):
    def __init__(self, bg: int, Z: int):
        super().__init__()
        self.bg, self.Z = int(bg), int(Z)

    def forward(self, bits):
        return ldpc_encode(bits, self.bg, self.Z)


class LDPCDecoder(torch.nn.Module):
    """Block form of :func:`ldpc_decode`; with ``trainable=True`` the min-sum ``alpha`` (nms) or
    ``beta`` (oms) is a parameter."""

    def __init__(self, bg: int, Z: int, n_filler: int = 0, max_iter: int = 20, algorithm: str = "bp",
                 alpha: float = 0.75, beta: float = 0.5, early_stop: bool = True, schedule: str = "layered",
                 trainable: bool = False):
        super().__init__()
        self.bg, self.Z, self.n_filler, self.max_iter = int(bg), int(Z), int(n_filler), int(max_iter)
        self.algorithm, self.early_stop, self.schedule = algorithm, bool(early_stop), schedule
        self.alpha = torch.nn.Parameter(torch.tensor(float(alpha), dtype=torch.float64), requires_grad=trainable)
        self.beta = torch.nn.Parameter(torch.tensor(float(beta), dtype=torch.float64), requires_grad=trainable)

    def forward(self, llr) -> LDPCResult:
        return ldpc_decode(llr, self.bg, self.Z, self.n_filler, self.max_iter, self.algorithm, self.alpha,
                           self.beta, self.early_stop, self.schedule)
