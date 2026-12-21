"""Linear block codes on tensors: encoding on the device, OSD and ML decoding via NumPy."""
from __future__ import annotations

import numpy as np
import torch

from .. import linear as _np_linear
from ..linear import (
    LinearCode,
    bch_code,
    golay_code,
    hamming_code,
    linear_code,
    rm_code,
)
from ._core import tensor

__all__ = [
    "LinearCode",
    "bch_code",
    "golay_code",
    "hamming_code",
    "linear_code",
    "linear_encode",
    "ml_decode",
    "osd_decode",
    "rm_code",
]


def linear_encode(bits, code: LinearCode) -> torch.Tensor:
    """``c = u G mod 2`` on the device of ``bits``."""
    u = tensor(bits)
    G = torch.as_tensor(code.G.astype(np.int64), device=u.device)
    return ((u.to(torch.int64) @ G) % 2).to(torch.int8)


def _via_numpy(fn, llr, *args, **kw):
    dev = llr.device if isinstance(llr, torch.Tensor) else None
    x = llr.detach().cpu().numpy() if isinstance(llr, torch.Tensor) else np.asarray(llr)
    return torch.as_tensor(fn(x, *args, **kw), device=dev)


def osd_decode(llr, code: LinearCode, order: int = 2, return_codeword: bool = False) -> torch.Tensor:
    """Tensor form of :func:`propagon.link.linear.osd_decode` (runs on the CPU, no gradient)."""
    return _via_numpy(_np_linear.osd_decode, llr, code, order, return_codeword)


def ml_decode(llr, code: LinearCode, return_codeword: bool = False) -> torch.Tensor:
    """Tensor form of :func:`propagon.link.linear.ml_decode`."""
    return _via_numpy(_np_linear.ml_decode, llr, code, return_codeword)
