"""The DL-SCH / UL-SCH coding chain on tensors (TS 38.212 Clauses 7.2 and 6.2).

:func:`sch_encode` and :func:`sch_decode` match :func:`propagon.link.sch_encode` /
:func:`propagon.link.sch_decode` (TB CRC, segmentation with code block CRCs, LDPC, rate matching
per redundancy version, HARQ soft buffers, the erasure rule for unobserved bits) for a batch of
transport blocks on any device. The soft path (rate recovery and the decoder's LLRs) is
differentiable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..sch import SCHLayout, base_graph, lbrm_prb, mcs, mcs_table, sch_layout, tbs_lbrm, transport_block_size
from ._core import rtensor, tensor
from .crc import crc_attach, crc_check
from .ldpc import ldpc_decode, ldpc_encode, ldpc_observable, ldpc_rate_match, ldpc_rate_recover

__all__ = ["sch_encode", "sch_decode", "sch_combine", "SCHResult", "sch_layout", "SCHLayout", "mcs",
           "mcs_table", "transport_block_size", "base_graph", "lbrm_prb", "tbs_lbrm"]


def _cb_bits(tb, lay: SCHLayout):
    B = tb.shape[0]
    b = crc_attach(tb, lay.crc)
    if lay.C == 1:
        cb = b[:, None, :]
    else:
        cb = crc_attach(b.reshape(B, lay.C, lay.Kp - 24), "24B")
    return torch.cat([cb, torch.zeros((B, lay.C, lay.n_filler), dtype=torch.int8, device=tb.device)], dim=2)


def sch_encode(bits, R, G: int, Qm: int, n_layers: int = 1, rv: int = 0, tbs_lbrm=None) -> torch.Tensor:
    """Transport blocks ``(..., A)`` -> ``G`` coded bits ``(..., G)`` (int8) of redundancy version ``rv``."""
    tb = tensor(bits).to(torch.int8)
    lead, A = tb.shape[:-1], tb.shape[-1]
    tb = tb.reshape(-1, A)
    lay = sch_layout(A, R, G, Qm, n_layers, tbs_lbrm)
    c = _cb_bits(tb, lay)
    d = ldpc_encode(c, lay.bg, lay.Z)
    parts = [ldpc_rate_match(d[:, r], lay.E[r], rv, Qm, lay.bg, lay.Z, lay.n_filler, lay.ncb) for r in range(lay.C)]
    return torch.cat(parts, dim=1).reshape(lead + (lay.G,))


@dataclass
class SCHResult:
    bits: torch.Tensor        # (..., A) decoded transport blocks
    tb_ok: torch.Tensor       # (...) transport block CRC passed
    cb_ok: torch.Tensor       # (..., C)
    iterations: torch.Tensor  # (..., C)
    buffer: torch.Tensor      # (..., C, N) soft buffer for HARQ combining
    llr: torch.Tensor         # (..., C, K) a-posteriori LLRs of the code blocks (differentiable)
    layout: SCHLayout


def sch_combine(llr, A: int, R, Qm: int, n_layers: int = 1, rv: int = 0, tbs_lbrm=None, buffer=None):
    """Rate-recover LLRs ``(..., G)`` into the soft buffer ``(..., C, N)`` without decoding."""
    y = rtensor(llr)
    lead, G = y.shape[:-1], y.shape[-1]
    y = y.reshape(-1, G)
    B = y.shape[0]
    lay = sch_layout(A, R, G, Qm, n_layers, tbs_lbrm)
    starts = np.concatenate([[0], np.cumsum(lay.E)])
    buf = None if buffer is None else rtensor(buffer, like=y).reshape(B, lay.C, lay.N)
    soft = torch.stack([ldpc_rate_recover(y[:, starts[r]:starts[r + 1]], rv, Qm, lay.bg, lay.Z, lay.n_filler,
                                          lay.ncb, None if buf is None else buf[:, r]) for r in range(lay.C)], dim=1)
    return soft.reshape(lead + (lay.C, lay.N))


def sch_decode(llr, A: int, R, Qm: int, n_layers: int = 1, rv: int = 0, tbs_lbrm=None, buffer=None,
               max_iter: int = 20, algorithm: str = "bp", **kw) -> SCHResult:
    """Decode LLRs ``(..., G)`` of one transmission of a batch of transport blocks.

    Extra keywords go to :func:`propagon.link.engine.ldpc_decode` (``schedule``, ``alpha``,
    ``beta``, ``early_stop``).
    """
    y = rtensor(llr)
    lead, G = y.shape[:-1], y.shape[-1]
    B = int(np.prod(lead)) if lead else 1
    lay = sch_layout(A, R, G, Qm, n_layers, tbs_lbrm)
    soft = sch_combine(y.reshape(B, G), A, R, Qm, n_layers, rv, tbs_lbrm,
                       None if buffer is None else rtensor(buffer, like=y).reshape(B, lay.C, lay.N))
    res = ldpc_decode(soft, lay.bg, lay.Z, lay.n_filler, max_iter=max_iter, algorithm=algorithm, **kw)
    cb = res.bits[..., :lay.Kp]
    seen = torch.all(ldpc_observable(soft.detach(), lay.bg, lay.Z, lay.n_filler, max_iter)[..., :lay.Kp], dim=-1)
    if lay.C == 1:
        b = cb[:, 0]
        cb_ok = res.converged & seen
    else:
        cb_ok = crc_check(cb, "24B") & seen
        b = cb[..., :-24].reshape(B, -1)
    tb_ok = crc_check(b, lay.crc) & torch.all(seen, dim=-1)
    bits = b[:, :int(A)]
    return SCHResult(bits.reshape(lead + (int(A),)), tb_ok.reshape(lead), cb_ok.reshape(lead + (lay.C,)),
                     res.iterations.reshape(lead + (lay.C,)), soft.reshape(lead + (lay.C, lay.N)),
                     res.llr.reshape(lead + (lay.C, lay.K)), lay)
