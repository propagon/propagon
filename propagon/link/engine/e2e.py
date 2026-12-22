"""Trainable constellations and end-to-end learning (Link 3.4).

* :class:`Constellation` - ``2**q`` points (point ``i`` carries the bits of ``i``, MSB first, as
  :class:`propagon.link.constellations.Constellation`), trainable, normalised to unit energy and
  optionally centred; with ``probabilistic=True`` it also learns the symbol probabilities
  (probabilistic shaping; the energy is normalised under those probabilities);
* :func:`map_bits`, :func:`symbol_logits`, :func:`demap` (exact or max-log, with priors) for any
  points, differentiable with respect to the points and the received symbols;
* :class:`NeuralDemapper` - a small MLP from (Re y, Im y, noise level) to LLRs;
* :func:`train_geometric` - geometric shaping: points (and optionally a neural demapper)
  trained on AWGN with the binary cross-entropy, i.e. maximising the bit-metric decoding rate;
* :func:`train_probabilistic` - probabilistic shaping on a fixed QAM grid: symbol
  probabilities learned through Gumbel-softmax sampling, maximising H(X) minus the bit
  cross-entropies (the BMD rate with shaping);
* :func:`train_rl` - training the transmitter without a channel model (Aoudia and Hoydis,
  2019): the receiver learns by gradient, the transmitter by a policy gradient from the
  receiver's per-symbol losses, so the channel can be anything (a non-differentiable fibre,
  hardware);
* :func:`bmd_rate` - BMD rate estimate (bits per symbol) of a batch of LLRs.

LLRs are ln P0/P1 as everywhere in Propagon Link.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from ..constellations import Constellation as _NPConst
from ._core import DEFAULT_DTYPE, complex_of

__all__ = ["Constellation", "NeuralDemapper", "bmd_rate", "demap", "map_bits", "symbol_logits", "train_geometric",
           "train_probabilistic", "train_rl"]


def _labels(q, device=None):
    i = torch.arange(1 << q, device=device)
    return ((i[:, None] >> torch.arange(q - 1, -1, -1, device=device)) & 1).to(DEFAULT_DTYPE)


class Constellation(torch.nn.Module):
    """Trainable constellation. ``init``: a number of bits per symbol (random start), a NumPy
    :class:`~propagon.link.constellations.Constellation`, a scheme name ("16qam", "8psk" via
    ``Constellation.psk``) or an array of points."""

    def __init__(self, init, trainable: bool = True, normalize: bool = True, center: bool = False,
                 probabilistic: bool = False, generator=None):
        super().__init__()
        if isinstance(init, int):
            g = torch.Generator().manual_seed(0) if generator is None else generator
            p = torch.randn(1 << init, 2, dtype=DEFAULT_DTYPE, generator=g) / math.sqrt(2)
        else:
            if isinstance(init, str):
                init = _NPConst.from_scheme(init)
            pts = init.points if isinstance(init, _NPConst) else np.asarray(init, complex)
            p = torch.as_tensor(np.stack([pts.real, pts.imag], -1), dtype=DEFAULT_DTYPE)
        self.q = int(round(math.log2(p.shape[0])))
        self.raw = torch.nn.Parameter(p, requires_grad=trainable)
        self.normalize, self.center = normalize, center
        self.logits = torch.nn.Parameter(torch.zeros(p.shape[0], dtype=DEFAULT_DTYPE), requires_grad=probabilistic)
        self.probabilistic = probabilistic

    @property
    def M(self) -> int:
        return 1 << self.q

    @property
    def probs(self) -> torch.Tensor:
        return torch.softmax(self.logits, 0)

    @property
    def points(self) -> torch.Tensor:
        p = torch.complex(self.raw[:, 0], self.raw[:, 1])
        w = self.probs if self.probabilistic else torch.full((self.M,), 1 / self.M, dtype=DEFAULT_DTYPE, device=p.device)
        if self.center:
            p = p - (w * p).sum()
        if self.normalize:
            p = p / torch.sqrt((w * p.abs() ** 2).sum())
        return p

    def entropy(self) -> torch.Tensor:
        """H(X) in bits."""
        pr = self.probs
        return -(pr * torch.log2(pr)).sum()

    def numpy(self) -> _NPConst:
        """The current points as a NumPy constellation."""
        return _NPConst(self.points.detach().cpu().numpy())

    def forward(self, bits) -> torch.Tensor:
        return map_bits(bits, self.points)


def map_bits(bits, points) -> torch.Tensor:
    """Bits ``(..., n q)`` to symbols ``(..., n)`` with point ``i`` = label ``i``."""
    b = torch.as_tensor(bits)
    q = int(round(math.log2(points.shape[0])))
    b = b.reshape(b.shape[:-1] + (-1, q)).long()
    idx = (b * (1 << torch.arange(q - 1, -1, -1, device=b.device))).sum(-1)
    return points[idx]


def symbol_logits(y, n0, points, prior=None) -> torch.Tensor:
    """``-|y - s|^2 / n0`` ``(..., n, M)`` plus log bit priors."""
    y = torch.as_tensor(y)
    n0 = torch.as_tensor(n0, dtype=DEFAULT_DTYPE, device=y.device)
    lg = -(y[..., None] - points).abs() ** 2 / n0.reshape(n0.shape + (1,))
    if prior is not None:
        q = int(round(math.log2(points.shape[0])))
        L = torch.as_tensor(prior, dtype=DEFAULT_DTYPE).reshape(y.shape + (q,))
        lab = _labels(q, y.device)
        lp = lab * (-torch.nn.functional.softplus(L))[..., None, :] + (1 - lab) * (-torch.nn.functional.softplus(-L))[..., None, :]
        lg = lg + lp.sum(-1)
    return lg


def demap(y, n0, points, method: str = "exact", prior=None, log_probs=None) -> torch.Tensor:
    """LLRs ln P0/P1 ``(..., n q)``; ``log_probs`` adds log symbol probabilities (shaping)."""
    lg = symbol_logits(y, n0, points, prior)
    if log_probs is not None:
        lg = lg + log_probs
    q = int(round(math.log2(points.shape[0])))
    lab = _labels(q, lg.device).bool()
    neg = torch.tensor(-float("inf"), dtype=lg.dtype, device=lg.device)
    outs = []
    for b in range(q):
        a0 = torch.where(~lab[:, b], lg, neg)
        a1 = torch.where(lab[:, b], lg, neg)
        if method == "maxlog":
            outs.append(a0.amax(-1) - a1.amax(-1))
        else:
            outs.append(torch.logsumexp(a0, -1) - torch.logsumexp(a1, -1))
    out = torch.stack(outs, -1)
    return out.reshape(out.shape[:-2] + (-1,))


def bmd_rate(llr, bits, q: int, entropy=None) -> torch.Tensor:
    """BMD rate (bits per symbol) of LLRs ``(..., n q)`` for the sent ``bits``:
    ``H - sum_b E[log2(1 + exp(-(1 - 2b) L))]``, ``H = q`` (uniform) or ``entropy`` (shaping)."""
    s = 1 - 2 * torch.as_tensor(bits, dtype=DEFAULT_DTYPE)
    bce = torch.nn.functional.softplus(-s * llr).mean() * q / math.log(2)
    return (q if entropy is None else entropy) - bce


class NeuralDemapper(torch.nn.Module):
    """MLP demapper: inputs (Re y, Im y, 10 log10 n0 / 10), ``hidden`` units, ``layers`` layers."""

    def __init__(self, q: int, hidden: int = 64, layers: int = 3):
        super().__init__()
        mods, d = [], 3
        for _ in range(layers - 1):
            mods += [torch.nn.Linear(d, hidden, dtype=DEFAULT_DTYPE), torch.nn.ReLU()]
            d = hidden
        mods.append(torch.nn.Linear(d, q, dtype=DEFAULT_DTYPE))
        self.net = torch.nn.Sequential(*mods)
        self.q = q

    def forward(self, y, n0) -> torch.Tensor:
        y = torch.as_tensor(y)
        n0 = torch.as_tensor(n0, dtype=DEFAULT_DTYPE, device=y.device)
        f = torch.stack([y.real, y.imag, torch.broadcast_to(torch.log10(n0), y.shape).to(DEFAULT_DTYPE)], -1)
        out = self.net(f)
        return out.reshape(out.shape[:-2] + (-1,))


def _awgn(x, n0, gen):
    n = torch.randn(x.shape, dtype=complex_of(DEFAULT_DTYPE), device=x.device, generator=gen)
    return x + torch.sqrt(torch.as_tensor(n0, dtype=DEFAULT_DTYPE, device=x.device)) * n


def _snr_batch(batch, snr_db, gen):
    lo, hi = (snr_db, snr_db) if np.isscalar(snr_db) else snr_db
    s = lo + (hi - lo) * torch.rand(batch, 1, dtype=DEFAULT_DTYPE, generator=gen)
    return 10 ** (-s / 10)


def train_geometric(const: Constellation, snr_db=10.0, steps: int = 1000, batch: int = 128, n: int = 64,
                    lr: float = 1e-2, demapper=None, seed: int = 0, channel=None, log_every: int = 50,
                    callback=None):
    """Train the points (and ``demapper``, a :class:`NeuralDemapper`, if given; otherwise the
    exact demapper on the current points) with the bit cross-entropy on AWGN at ``snr_db``
    (a number or a ``(lo, hi)`` range drawn per example). ``channel(x, n0, gen)`` replaces AWGN.
    Returns the history ``[(step, BMD rate), ...]``."""
    gen = torch.Generator().manual_seed(seed)
    params = [p for p in const.parameters() if p.requires_grad]
    if demapper is not None:
        params += list(demapper.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    hist = []
    ch = channel or _awgn
    t0 = time.time()
    for it in range(steps):
        bits = torch.randint(0, 2, (batch, n * const.q), generator=gen).to(DEFAULT_DTYPE)
        n0 = _snr_batch(batch, snr_db, gen)
        x = map_bits(bits, const.points)
        y = ch(x, n0, gen)
        llr = demapper(y, n0) if demapper is not None else demap(y, n0, const.points)
        rate = bmd_rate(llr, bits, const.q)
        opt.zero_grad()
        (-rate).backward()
        opt.step()
        if it % log_every == 0 or it == steps - 1:
            hist.append((it, rate.item()))
            if callback:
                callback(it, rate.item(), time.time() - t0)
    return hist


def train_probabilistic(const: Constellation, snr_db=10.0, steps: int = 1000, batch: int = 128, n: int = 64,
                        lr: float = 5e-2, temperature: float = 1.0, seed: int = 0, log_every: int = 50,
                        geometric: bool = False):
    """Learn the symbol probabilities (and the points with ``geometric=True``) on AWGN,
    maximising ``H(X) - sum_b E[bce_b]`` (the BMD rate with shaping). Symbols are drawn with the
    straight-through Gumbel-softmax; the demapper is exact and knows the probabilities.
    ``const`` needs ``probabilistic=True``. Returns the history ``[(step, rate, H), ...]``."""
    gen = torch.Generator().manual_seed(seed)
    const.raw.requires_grad_(geometric)
    opt = torch.optim.Adam([p for p in const.parameters() if p.requires_grad], lr=lr)
    lab = _labels(const.q)
    hist = []
    for it in range(steps):
        lp = torch.log_softmax(const.logits, 0)
        u = torch.rand(batch, n, const.M, dtype=DEFAULT_DTYPE, generator=gen).clamp(1e-12, 1 - 1e-12)
        g = -torch.log(-torch.log(u))
        soft = torch.softmax((lp + g) / temperature, -1)
        hard = torch.nn.functional.one_hot(soft.argmax(-1), const.M).to(DEFAULT_DTYPE)
        oh = hard + soft - soft.detach()
        pts = const.points
        x = (oh.to(pts.dtype) * pts).sum(-1)
        bits = hard @ lab                                                     # (batch, n, q)
        n0 = _snr_batch(batch, snr_db, gen)[..., None].squeeze(-1)
        y = _awgn(x, n0, gen)
        llr = demap(y, n0, pts, log_probs=lp)
        H = const.entropy()
        rate = bmd_rate(llr, bits.reshape(batch, -1), const.q, entropy=H)
        opt.zero_grad()
        (-rate).backward()
        opt.step()
        if it % log_every == 0 or it == steps - 1:
            hist.append((it, rate.item(), H.item()))
    return hist


def train_rl(const: Constellation, demapper: NeuralDemapper, channel, n0, steps: int = 2000, batch: int = 128,
             n: int = 64, lr_tx: float = 5e-3, lr_rx: float = 5e-3, sigma: float = 0.15, seed: int = 0,
             log_every: int = 50):
    """Alternating training without a channel gradient: the receiver (``demapper``) on the
    bit cross-entropy, the transmitter by the policy gradient of a Gaussian exploration
    ``x + sqrt(sigma^2 / 2)`` noise (Aoudia and Hoydis, 2019). ``channel(x, gen)`` is any
    function, run under ``torch.no_grad``. Returns ``[(step, BMD rate), ...]``."""
    gen = torch.Generator().manual_seed(seed)
    opt_t = torch.optim.Adam([const.raw], lr=lr_tx)
    opt_r = torch.optim.Adam(demapper.parameters(), lr=lr_rx)
    hist = []
    for it in range(steps):
        # receiver step
        bits = torch.randint(0, 2, (batch, n * const.q), generator=gen).to(DEFAULT_DTYPE)
        with torch.no_grad():
            y = channel(map_bits(bits, const.points), gen)
        rate = bmd_rate(demapper(y, n0), bits, const.q)
        opt_r.zero_grad()
        (-rate).backward()
        opt_r.step()
        # transmitter step: per-symbol losses from the receiver as rewards
        bits = torch.randint(0, 2, (batch, n * const.q), generator=gen).to(DEFAULT_DTYPE)
        x = map_bits(bits, const.points)
        w = torch.randn(x.shape, dtype=x.dtype, generator=gen) * sigma
        xp = (math.sqrt(1 - sigma ** 2) * x + w).detach()
        with torch.no_grad():
            y = channel(xp, gen)
            s = 1 - 2 * bits
            loss = torch.nn.functional.softplus(-s * demapper(y, n0)).reshape(batch, n, const.q).sum(-1)
            loss = loss - loss.mean()
        logp = -(xp - math.sqrt(1 - sigma ** 2) * x).abs() ** 2 / sigma ** 2
        opt_t.zero_grad()
        (loss * logp).mean().backward()
        opt_t.step()
        if it % log_every == 0 or it == steps - 1:
            hist.append((it, rate.item()))
    return hist
