"""Superimposed pilots with a learned power split and a neural receiver (Link 3.3).

The pilots ride on top of the data on every resource element,
``x = sqrt(1 - alpha) x_d + sqrt(alpha) x_p``, so that no resource element is spent on pilots
alone; ``alpha`` (the pilot share of the energy) is a map over the grid that can be learned
together with a convolutional receiver that turns the received grid into LLRs (Ait Aoudia and
Hoydis, "End-to-end learning for OFDM: from neural receivers to pilotless communication",
IEEE TWC 2022).  Training maximises the bit-metric decoding rate (:func:`bmd_rate`).

* :class:`SuperimposedPilots` - the transmitter part: fixed QPSK pilots and a trainable
  ``alpha`` map (``sigmoid`` of free logits, or a fixed value).
* :class:`GridReceiver` - a residual CNN over the grid; inputs are the received grid of every
  antenna, the pilots scaled by ``sqrt(alpha)``, and ``log10 n0``; outputs ``q`` LLRs per
  resource element (``ln P0/P1``).
* :class:`SuperimposedSystem` - transmitter, TDL channel (:class:`TDLChannel`) and receiver as
  one module; :func:`train_superimposed` trains it; :meth:`SuperimposedSystem.llr` evaluates.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..numerology import Carrier
from .channel import TDLChannel
from .mapping import modulate


def bmd_rate(bits, llr) -> torch.Tensor:
    """Bit-metric decoding rate ``1 - mean BCE / ln 2`` (bits per bit) of LLRs ``ln P0/P1``."""
    b = bits.to(llr.dtype)
    # P(b = 1) = sigmoid(-llr)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(-llr, b, reduction="mean")
    return 1.0 - bce / math.log(2.0)


class SuperimposedPilots(torch.nn.Module):
    """Pilot grid ``(n_sc, n_symbols)`` (random QPSK from ``seed``) and the pilot share ``alpha``."""

    def __init__(self, n_sc: int, n_symbols: int = 14, alpha: float = 0.2, trainable: bool = True, seed: int = 1):
        super().__init__()
        rng = np.random.default_rng(seed)
        p = (rng.choice([-1, 1], (n_sc, n_symbols)) + 1j * rng.choice([-1, 1], (n_sc, n_symbols))) / np.sqrt(2)
        self.register_buffer("pilots", torch.as_tensor(p, dtype=torch.complex64))
        logit = torch.full((n_sc, n_symbols), math.log(alpha / (1 - alpha)), dtype=torch.float32)
        if trainable:
            self.logit = torch.nn.Parameter(logit)
        else:
            self.register_buffer("logit", logit)

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.logit)

    def forward(self, xd):
        a = self.alpha
        return torch.sqrt(1 - a) * xd + torch.sqrt(a) * self.pilots


class _Res(torch.nn.Module):
    def __init__(self, c, dilation=(1, 1)):
        super().__init__()
        self.n1 = torch.nn.GroupNorm(1, c)
        self.c1 = torch.nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation)
        self.n2 = torch.nn.GroupNorm(1, c)
        self.c2 = torch.nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation)

    def forward(self, x):
        z = self.c1(torch.relu(self.n1(x)))
        z = self.c2(torch.relu(self.n2(z)))
        return x + z


class GridReceiver(torch.nn.Module):
    """Residual CNN: received grid ``(B, n_rx, n_sc, n_symbols)`` -> LLRs ``(B, n_sc, n_symbols, q)``."""

    def __init__(self, n_rx: int, q: int, channels: int = 64, dilations=((1, 1), (2, 1), (4, 2), (8, 2), (1, 1))):
        super().__init__()
        self.q = q
        self.inp = torch.nn.Conv2d(2 * n_rx + 3, channels, 3, padding=1)
        self.blocks = torch.nn.Sequential(*[_Res(channels, d) for d in dilations])
        self.out = torch.nn.Conv2d(channels, q, 3, padding=1)

    def forward(self, y, known, n0):
        """``y`` (B, R, K, S) complex, ``known`` = sqrt(alpha) pilots (K, S), ``n0`` (B,)."""
        B = y.shape[0]
        K, S = y.shape[-2:]
        kn = known.expand(B, K, S)
        feats = torch.cat([y.real, y.imag, kn.real[:, None], kn.imag[:, None],
                           torch.log10(n0).reshape(B, 1, 1, 1).expand(B, 1, K, S)], dim=1).float()
        z = self.out(self.blocks(self.inp(feats)))
        return z.permute(0, 2, 3, 1)


class SuperimposedSystem(torch.nn.Module):
    """Bits -> QAM -> superimposed pilots -> TDL channel + noise -> neural receiver -> LLRs."""

    def __init__(self, n_rb: int = 6, scs_khz: float = 30.0, n_rx: int = 2, scheme: str = "qpsk",
                 model: str = "C", delay_spread: float = 300e-9, speed_kmh: float = 30.0, fc: float = 4e9,
                 alpha: float = 0.2, trainable_alpha: bool = True, channels: int = 64):
        super().__init__()
        from ..modulation import bits_per_symbol
        self.carrier = Carrier(n_rb=n_rb, scs_khz=scs_khz)
        self.n_sc, self.n_sym = self.carrier.n_sc, 14
        self.scheme, self.q, self.n_rx = scheme, bits_per_symbol(scheme), n_rx
        self.speed_kmh, self.fc = speed_kmh, fc
        fd = speed_kmh / 3.6 * fc / 299792458.0
        self.channel = TDLChannel(model, delay_spread, fd, n_rx=n_rx)
        self.pilots = SuperimposedPilots(self.n_sc, self.n_sym, alpha, trainable_alpha)
        self.receiver = GridReceiver(n_rx, self.q, channels)

    def set_speed(self, speed_kmh: float):
        self.speed_kmh = speed_kmh
        self.channel.max_doppler = speed_kmh / 3.6 * self.fc / 299792458.0

    def sample(self, batch: int, ebno_db, generator=None, rate: float = 1.0):
        """Bits ``(B, K, S, q)`` and received grid ``(B, R, K, S)`` with noise ``n0`` (B,)."""
        dev = self.pilots.logit.device
        ebno = torch.as_tensor(ebno_db, dtype=torch.float32, device=dev).expand(batch) if not torch.is_tensor(ebno_db) \
            or ebno_db.dim() == 0 else ebno_db.to(dev)
        n0 = 1.0 / (10 ** (ebno / 10) * self.q * rate)
        bits = torch.randint(0, 2, (batch, self.n_sc, self.n_sym, self.q), device=dev, generator=generator)
        xd = modulate(bits.reshape(batch, -1), self.scheme).to(torch.complex64).reshape(batch, self.n_sc, self.n_sym)
        x = self.pilots(xd)
        H = self.channel.frequency_response(self.carrier, batch, dtype=torch.complex64)[..., 0]   # (B, S, K, R)
        H = H.permute(0, 3, 2, 1)                                                     # (B, R, K, S)
        w = torch.complex(torch.randn(H.shape, device=dev, generator=generator),
                          torch.randn(H.shape, device=dev, generator=generator)) * torch.sqrt(n0 / 2).reshape(-1, 1, 1, 1)
        y = H * x[:, None] + w
        return bits, y, n0, H

    def llr(self, y, n0):
        known = torch.sqrt(self.pilots.alpha) * self.pilots.pilots
        return self.receiver(y, known, n0)

    def forward(self, batch: int, ebno_db, generator=None):
        bits, y, n0, _ = self.sample(batch, ebno_db, generator)
        return bmd_rate(bits, self.llr(y, n0))


def train_superimposed(system: SuperimposedSystem, steps: int = 2000, batch: int = 32, ebno_db=(0.0, 12.0),
                       lr: float = 1e-3, speeds_kmh=None, seed: int = 0, log_every: int = 100, callback=None):
    """Adam on ``-bmd_rate`` with Eb/N0 drawn uniformly in ``ebno_db`` (and speeds from
    ``speeds_kmh``, a (low, high) range, if given). Returns the history ``[(step, rate)]``."""
    gen = torch.Generator(device=system.pilots.logit.device).manual_seed(seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(system.parameters(), lr=lr)
    hist = []
    lo, hi = ebno_db
    for step in range(1, int(steps) + 1):
        if speeds_kmh is not None:
            system.set_speed(float(torch.empty(1).uniform_(*speeds_kmh, generator=gen)))
        eb = lo + (hi - lo) * torch.rand(batch, generator=gen, device=system.pilots.logit.device)
        rate = system(batch, eb, gen)
        opt.zero_grad()
        (-rate).backward()
        opt.step()
        if step % log_every == 0 or step == 1:
            hist.append((step, float(rate.detach())))
            if callback:
                callback(step, float(rate.detach()))
    return hist
