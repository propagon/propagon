"""Tensor helpers shared by the PyTorch engine of Propagon Link."""
from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError as e:  # pragma: no cover - exercised only without torch
    raise ImportError("propagon.link.engine needs PyTorch: pip install propagon[torch] "
                      "(or pip install torch)") from e

_COMPLEX = {torch.float32: torch.complex64, torch.float64: torch.complex128,
            torch.complex64: torch.complex64, torch.complex128: torch.complex128}
_REAL = {torch.complex64: torch.float32, torch.complex128: torch.float64,
         torch.float32: torch.float32, torch.float64: torch.float64}

#: Real dtype used when a NumPy array or Python number enters the engine (NumPy's float64, so
#: results equal the NumPy blocks; set ``torch.float32`` for speed on a GPU).
DEFAULT_DTYPE = torch.float64


def set_default_dtype(dtype) -> None:
    """Real precision for inputs that are not already tensors: ``torch.float32`` or ``float64``."""
    global DEFAULT_DTYPE
    dtype = {"single": torch.float32, "double": torch.float64}.get(dtype, dtype)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")
    DEFAULT_DTYPE = dtype


def complex_of(dtype):
    return _COMPLEX.get(dtype, torch.complex128)


def real_of(dtype):
    return _REAL.get(dtype, torch.float64)


def tensor(x, dtype=None, device=None):
    """``x`` as a tensor; NumPy and Python values get the default precision (complex if needed)."""
    if isinstance(x, torch.Tensor):
        if dtype is not None and x.dtype != dtype:
            x = x.to(dtype)
        return x if device is None else x.to(device)
    a = np.asarray(x)
    if dtype is None:
        if np.iscomplexobj(a):
            dtype = complex_of(DEFAULT_DTYPE)
        elif a.dtype.kind in "biu":
            dtype = torch.int64
        else:
            dtype = DEFAULT_DTYPE
    return torch.as_tensor(np.ascontiguousarray(a), device=device).to(dtype)


def ctensor(x, like=None, device=None):
    """Complex tensor of ``x``, in the complex precision of ``like`` when given."""
    if like is not None:
        t = tensor(x, device=device if device is not None else like.device)
        return t.to(complex_of(like.dtype)) if not t.is_complex() or t.dtype != complex_of(like.dtype) else t
    t = tensor(x, device=device)
    return t if t.is_complex() else t.to(complex_of(t.dtype if t.is_floating_point() else DEFAULT_DTYPE))


def rtensor(x, like=None, device=None):
    """Real floating tensor of ``x`` (precision of ``like``, or the default)."""
    dev = device if device is not None else (like.device if like is not None else None)
    t = tensor(x, device=dev)
    want = real_of(like.dtype) if like is not None else (t.dtype if t.is_floating_point() else DEFAULT_DTYPE)
    return t.to(want) if t.dtype != want else t


def bits_tensor(x, device=None):
    """Bits as a tensor (keeps float dtypes so that relaxed bits stay differentiable)."""
    t = tensor(x, device=device)
    return t


def to_numpy(x):
    """A tensor (any device, with or without gradient) as a NumPy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def generator(seed=None, device=None):
    """A ``torch.Generator`` on ``device`` seeded from ``seed`` (an int, a generator, or None)."""
    if isinstance(seed, torch.Generator):
        return seed
    g = torch.Generator(device=device if device is not None else "cpu")
    g.manual_seed(int(np.random.default_rng(seed).integers(0, 2**62)) if not isinstance(seed, int) else seed)
    return g
