"""CRCs (TS 38.212 Clause 5.1) and scrambling (TS 38.211 Clause 7.3.1.1) on tensors."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from .. import crc as _np_crc
from .. import sequences as _np_seq
from ._core import rtensor, tensor


def crc_length(poly) -> int:
    return _np_crc.crc_length(poly)


def crc_parity(bits, poly) -> torch.Tensor:
    """CRC parity bits ``(..., L)`` of the last axis of ``bits`` (0/1, any batch shape)."""
    name = _np_crc._name(poly)
    L = _np_crc.POLYNOMIALS[name][0]
    a = tensor(bits)
    dev = a.device
    lead, A = a.shape[:-1], a.shape[-1]
    a = a.reshape(-1, A).to(torch.float64)
    if A == 0:
        return torch.zeros(lead + (L,), dtype=torch.int8, device=dev)
    width = min(_np_crc._BLOCK, 1 << int(np.ceil(np.log2(max(A, 2)))))
    nb = -(-A // width)
    if nb * width > A:
        a = torch.nn.functional.pad(a, (nb * width - A, 0))
    a = a.reshape(a.shape[0], nb, width)
    rows, shift = _np_crc._matrices(name, width)
    rows = torch.as_tensor(rows, dtype=torch.float64, device=dev)
    shift = torch.as_tensor(shift, dtype=torch.float64, device=dev)
    state = torch.zeros((a.shape[0], L), dtype=torch.float64, device=dev)
    for b in range(nb):
        state = torch.remainder(state @ shift + a[:, b] @ rows, 2.0)
    return state.to(torch.int8).reshape(lead + (L,))


def crc_attach(bits, poly) -> torch.Tensor:
    """``[a, p]``: blocks with their CRC appended (int8)."""
    a = tensor(bits).to(torch.int8)
    return torch.cat([a, crc_parity(a, poly)], dim=-1)


def crc_check(bits, poly) -> torch.Tensor:
    """True where a CRC-attached block (last axis) has a zero remainder."""
    b = tensor(bits).to(torch.int8)
    L = crc_length(poly)
    return torch.all(crc_parity(b[..., :-L], poly) == b[..., -L:], dim=-1)


@lru_cache(maxsize=256)
def _gold(c_init: int, length: int) -> np.ndarray:
    return np.asarray(_np_seq.gold_sequence(c_init, length), np.int8)


def gold_sequence(c_init, length: int, device=None) -> torch.Tensor:
    """Pseudo-random sequence c(n) of TS 38.211 Clause 5.2.1 (int8)."""
    return torch.as_tensor(_gold(int(c_init), int(length)), device=device)


def scramble(bits, c_init: int) -> torch.Tensor:
    """Scrambled bits ``(b + c) mod 2`` along the last axis."""
    b = tensor(bits)
    c = gold_sequence(c_init, b.shape[-1], b.device)
    return torch.remainder(b.to(torch.int64) + c, 2).to(torch.int8)


def descramble(llr, c_init: int) -> torch.Tensor:
    """LLRs of the unscrambled bits: the sign of each LLR flips where c(n) = 1 (differentiable)."""
    y = rtensor(llr)
    c = gold_sequence(c_init, y.shape[-1], y.device)
    return y * (1 - 2 * c.to(y.dtype))
