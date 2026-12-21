"""NR polar codes on tensors (TS 38.212 Clauses 5.3.1 and 5.4.1).

Code construction is shared with :mod:`propagon.link.polar` (:func:`polar_code`); encoding,
rate matching, rate recovery and successive-cancellation list decoding run on tensors,
batched over code blocks and list paths, with the NumPy decoder's recursion, path metrics and
frozen-subtree shortcut. ``list_size=1`` is SC decoding; with ``exact=True`` and one path the
decoder output (the LLR path) is differentiable.
"""
from __future__ import annotations

import numpy as np
import torch

from .. import polar as _np
from ._core import rtensor, tensor

polar_code = _np.polar_code
PolarCode = _np.PolarCode
LLR_KNOWN = _np.LLR_KNOWN


def _transform(u: torch.Tensor) -> torch.Tensor:
    """x = u G_N over GF(2) on the last axis."""
    x = u.to(torch.int8)
    lead, N = x.shape[:-1], x.shape[-1]
    h = 1
    while h < N:
        v = x.reshape(lead + (N // (2 * h), 2, h))
        x = torch.stack([v[..., 0, :] ^ v[..., 1, :], v[..., 1, :]], dim=-2).reshape(lead + (N,))
        h *= 2
    return x


def polar_encode(bits, code: PolarCode) -> torch.Tensor:
    """Encode ``c`` (..., K) into ``d`` (..., N) (int8)."""
    c = tensor(bits).to(torch.int8)
    if c.shape[-1] != code.K:
        raise ValueError(f"expected K = {code.K} bits, got {c.shape[-1]}")
    lead = c.shape[:-1]
    c = c.reshape(-1, code.K)
    dev = c.device
    cp = c[:, torch.as_tensor(code.interleaver, device=dev)]
    u = torch.zeros((c.shape[0], code.N), dtype=torch.int8, device=dev)
    if code.n_pc == 0:
        u[:, torch.as_tensor(code.data, device=dev)] = cp
    else:
        pcs = set(code.pc.tolist())
        reg = torch.zeros((c.shape[0], 5), dtype=torch.int8, device=dev)
        k = 0
        for n in code.info.tolist():
            h = (n + 1) % 5
            if n in pcs:
                u[:, n] = reg[:, h]
            else:
                u[:, n] = cp[:, k]
                reg[:, h] ^= u[:, n]
                k += 1
    return _transform(u).reshape(lead + (code.N,))


def polar_rate_match(d, code: PolarCode) -> torch.Tensor:
    dt = tensor(d)
    return dt[..., torch.as_tensor(code.output, device=dt.device)]


def polar_rate_recover(llr, code: PolarCode) -> torch.Tensor:
    """LLRs (..., E) -> LLRs of ``d`` (..., N): repeats add, punctured 0, shortened known."""
    f = rtensor(llr)
    if f.shape[-1] != code.E:
        raise ValueError(f"expected E = {code.E} LLRs, got {f.shape[-1]}")
    out = torch.zeros(f.shape[:-1] + (code.N,), dtype=f.dtype, device=f.device)
    out = out.index_add(-1, torch.as_tensor(code.output, device=f.device), f)
    if code.known.size:
        m = torch.zeros(code.N, dtype=torch.bool, device=f.device)
        m[torch.as_tensor(code.known, device=f.device)] = True
        out = torch.where(m, torch.full_like(out, LLR_KNOWN), out)
    return out


class _SCL:
    def __init__(self, code: PolarCode, list_size: int, exact: bool):
        self.code, self.L, self.exact = code, int(list_size), bool(exact)
        nonfrozen = (~code.frozen).astype(int)
        self.cnt = np.concatenate([[0], np.cumsum(nonfrozen)])
        self.is_pc = np.zeros(code.N, bool)
        self.is_pc[code.pc] = True

    def f(self, a, b):
        if self.exact:
            t = torch.tanh(0.5 * a) * torch.tanh(0.5 * b)
            return 2.0 * torch.atanh(torch.clamp(t, -1 + 1e-12, 1 - 1e-12))
        return torch.copysign(torch.minimum(a.abs(), b.abs()), a * b)

    @staticmethod
    def g(a, b, u):
        return torch.where(u.bool(), b - a, b + a)

    def pen(self, a, u):
        x = torch.where(u.bool(), -a, a)
        if self.exact:
            return torch.nn.functional.softplus(-x)
        return torch.where(x < 0, -x, torch.zeros_like(x))

    @staticmethod
    def take(x, perm):
        return torch.gather(x, 1, perm[:, :, None].expand(-1, -1, x.shape[2]))

    def node(self, a, lo, size):
        if self.cnt[lo + size] == self.cnt[lo]:
            self.pm = self.pm + self.pen(a, torch.zeros((), dtype=torch.int8, device=a.device)).sum(-1)
            return torch.zeros(a.shape, dtype=torch.int8, device=a.device), None
        if size == 1:
            return self.leaf(a[..., 0], lo)
        h = size // 2
        a1, a2 = a[..., :h], a[..., h:]
        bl, pl = self.node(self.f(a1, a2), lo, h)
        if pl is not None:
            a1, a2 = self.take(a1, pl), self.take(a2, pl)
        br, pr = self.node(self.g(a1, a2, bl), lo + h, h)
        if pr is not None:
            bl = self.take(bl, pr)
        perm = pl if pr is None else (pr if pl is None else torch.gather(pl, 1, pr))
        return torch.cat([bl ^ br, br], dim=-1), perm

    def leaf(self, a, i):
        h = (i + 1) % 5
        if self.is_pc[i]:
            u = self.reg[:, :, h].clone()
            self.pm = self.pm + self.pen(a, u)
            return u[..., None], None
        L = self.L
        z = torch.zeros((), dtype=torch.int8, device=a.device)
        cand = torch.cat([self.pm + self.pen(a, z), self.pm + self.pen(a, z + 1)], dim=1)
        if L == 1:
            sel = torch.argmin(cand, dim=1, keepdim=True)
        else:
            sel = torch.topk(cand, L, dim=1, largest=False, sorted=False).indices
        self.pm = torch.gather(cand, 1, sel)
        parent = sel % L
        u = (sel >= L).to(torch.int8)
        if self.code.n_pc:
            self.reg = self.take(self.reg, parent)
            self.reg[:, :, h] ^= u
        return u[..., None], parent

    def run(self, llr):
        B, N = llr.shape
        self.pm = torch.full((B, self.L), float("inf"), dtype=llr.dtype, device=llr.device)
        self.pm[:, 0] = 0.0
        self.reg = torch.zeros((B, self.L, 5), dtype=torch.int8, device=llr.device)
        a = llr[:, None, :].expand(B, self.L, N)
        x, _ = self.node(a, 0, N)
        return x, self.pm


def polar_decode(llr, code: PolarCode, list_size: int = 8, exact: bool = False):
    """SCL decoding of LLRs of ``d`` (..., N): ``(candidates (..., L, K), metrics (..., L))``,
    best path first, as :func:`propagon.link.polar_decode`."""
    y = rtensor(llr)
    if y.shape[-1] != code.N:
        raise ValueError(f"expected N = {code.N} LLRs, got {y.shape[-1]}")
    lead = y.shape[:-1]
    x, pm = _SCL(code, list_size, exact).run(y.reshape(-1, code.N))
    order = torch.argsort(pm, dim=1, stable=True)
    x = torch.gather(x, 1, order[:, :, None].expand(-1, -1, x.shape[2]))
    pm = torch.gather(pm, 1, order)
    u = _transform(x)
    dev = y.device
    cp = u[..., torch.as_tensor(code.data, device=dev)]
    c = torch.empty_like(cp)
    c[..., torch.as_tensor(code.interleaver, device=dev)] = cp
    L = int(list_size)
    return c.reshape(lead + (L, code.K)), pm.reshape(lead + (L,))


def select_path(candidates, metrics, ok):
    """CA-SCL choice: the most likely candidate whose check ``ok`` holds, else the most likely."""
    ok = ok & torch.isfinite(metrics)
    first = torch.argmax(ok.to(torch.int8), dim=-1)
    passed = torch.gather(ok, -1, first[..., None])[..., 0]
    pick = torch.where(passed, first, torch.zeros_like(first))
    idx = pick[..., None, None].expand(pick.shape + (1, candidates.shape[-1]))
    return torch.gather(candidates, -2, idx)[..., 0, :], passed
