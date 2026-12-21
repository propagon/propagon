"""Optical fibre channel on tensors (Link 3.4).

:class:`SSFM` and :class:`EDFA` as :mod:`propagon.link.optical` (equal in double precision),
differentiable with respect to the signal and every fibre parameter, plus
:class:`LearnedDBP`: digital back-propagation with few steps per span whose step widths,
nonlinear coefficients and per-step dispersion phase corrections are trained on data
(learned DBP in the spirit of Haeger and Pfister, 2018), and :func:`cd_compensate`.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..optical import PLANCK
from ._core import DEFAULT_DTYPE, complex_of

__all__ = ["EDFA", "LearnedDBP", "SSFM", "cd_compensate"]


def _c(x):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x, complex))


def _freq(n, dt, device):
    return torch.as_tensor(np.fft.fftfreq(n, dt), dtype=DEFAULT_DTYPE, device=device)


def _hamming_edges(n, half, device):
    if half <= 0:
        return None
    w = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(2 * half) / (2 * half))
    return torch.as_tensor(np.concatenate([w[:half], np.ones(n - 2 * half), w[half:]]), device=device)


class SSFM(torch.nn.Module):
    """Split-step Fourier fibre (same arguments and units as :class:`propagon.link.optical.SSFM`);
    ``trainable=True`` makes alpha, beta_2 and gamma parameters."""

    def __init__(self, alpha=0.046, beta_2=-21.67, f_c=193.55e12, gamma=1.27, half_window_length=0, length=80.0,
                 n_ssfm=1, n_sp=1.0, sample_duration=1.0, t_norm=1e-12, amplification=False, attenuation=True,
                 dispersion=True, manakov=False, nonlinearity=True, phase_inc=1e-4, trainable=False):
        super().__init__()
        P = lambda v: torch.nn.Parameter(torch.tensor(float(v), dtype=DEFAULT_DTYPE), requires_grad=trainable)
        self.alpha, self.beta_2, self.gamma = P(alpha), P(beta_2), P(gamma)
        self.f_c, self.half_window_length, self.length, self.n_ssfm, self.n_sp = f_c, half_window_length, length, n_ssfm, n_sp
        self.sample_duration, self.t_norm = sample_duration, t_norm
        self.amplification, self.attenuation, self.dispersion = amplification, attenuation, dispersion
        self.manakov, self.nonlinearity, self.phase_inc = manakov, nonlinearity, phase_inc

    @property
    def raman_noise_power(self):
        p = PLANCK * self.f_c * self.alpha * self.length * self.n_sp / self.sample_duration / self.t_norm
        return p / 2 if self.manakov else p

    def _linear(self, q, dz, w):
        if self.dispersion:
            ph = -0.5 * self.beta_2 * dz * w ** 2
            q = torch.fft.ifft(torch.fft.fft(q) * torch.polar(torch.ones_like(ph), ph))
        g = 0.0
        if self.attenuation:
            g = g - self.alpha / 2 * dz
        if self.amplification:
            g = g + self.alpha / 2 * dz
        return q * torch.exp(torch.as_tensor(g, dtype=DEFAULT_DTYPE)) if self.attenuation or self.amplification else q

    def _nonlinear(self, q, dz):
        if not self.nonlinearity:
            return q
        p = (q.abs() ** 2).sum(-2, keepdim=True) * (8 / 9) if self.manakov else q.abs() ** 2
        ph = -self.gamma * p * dz
        return q * torch.polar(torch.ones_like(ph), ph)

    def _noise(self, q, dz, gen):
        if not self.amplification:
            return q
        s = torch.sqrt(self.raman_noise_power * dz / self.length / 2)
        n = torch.randn(q.shape, dtype=complex_of(DEFAULT_DTYPE), device=q.device, generator=gen)   # E|n|^2 = 1
        return q + s * math.sqrt(2.0) * n

    def forward(self, x, generator=None) -> torch.Tensor:
        q = _c(x).to(complex_of(DEFAULT_DTYPE))
        n = q.shape[-1]
        w = 2 * math.pi * _freq(n, self.sample_duration, q.device)
        win = _hamming_edges(n, self.half_window_length, q.device)
        W = (lambda v: v * win) if win is not None else (lambda v: v)
        if self.n_ssfm == "adaptive":
            rem = float(self.length)
            while rem >= 1e-3:
                dz = min(self.phase_inc / float(self.gamma) / float((q.abs() ** 2).max()), rem)
                q = self._noise(self._nonlinear(self._linear(W(q), dz, w), dz), dz, generator)
                rem -= dz
            return q
        dz = self.length / int(self.n_ssfm)
        q = self._linear(q, dz / 2, w)
        for _ in range(int(self.n_ssfm) - 1):
            q = self._linear(self._noise(self._nonlinear(W(q), dz), dz, generator), dz, w)
        q = self._noise(self._nonlinear(q, dz), dz, generator)
        return self._linear(q, dz / 2, w)


class EDFA(torch.nn.Module):
    """Lumped amplifier (as :class:`propagon.link.optical.EDFA`)."""

    def __init__(self, g=4.0, f=7.0, f_c=193.55e12, dt=1e-12, dual_polarization=False):
        super().__init__()
        self.g, self.f, self.f_c, self.dt, self.dual_polarization = g, f, f_c, dt, dual_polarization

    @property
    def noise_power(self) -> float:
        n_sp = 0.0 if self.g == 1 else self.f / 2 * self.g / (self.g - 1)
        p = 2 * n_sp * (self.g - 1) * PLANCK * self.f_c / self.dt
        return p / 2 if self.dual_polarization else p

    def forward(self, x, generator=None) -> torch.Tensor:
        x = _c(x).to(complex_of(DEFAULT_DTYPE))
        n = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)   # E|n|^2 = 1
        return math.sqrt(self.g) * x + math.sqrt(self.noise_power) * n


def cd_compensate(x, beta_2: float, length: float, sample_duration: float = 1.0) -> torch.Tensor:
    q = _c(x).to(complex_of(DEFAULT_DTYPE))
    w = 2 * math.pi * _freq(q.shape[-1], sample_duration, q.device)
    ph = 0.5 * beta_2 * length * w ** 2
    return torch.fft.ifft(torch.fft.fft(q) * torch.polar(torch.ones_like(ph), ph))


class LearnedDBP(torch.nn.Module):
    """Back-propagation through ``n_spans`` spans with ``steps`` steps per span, each step a
    linear (dispersion) step and a nonlinear phase step. Starts from ordinary DBP (equal step
    widths, the fibre's beta_2 and gamma) and learns per step: the dispersion length, a phase
    correction per frequency bin (smooth, ``n_basis`` cosine terms) and the nonlinear
    coefficient. The loss is typically the mean squared error to the sent signal."""

    def __init__(self, beta_2, gamma, alpha, length, n_spans, steps=1, sample_duration=1.0, n_basis=8,
                 trainable=True):
        super().__init__()
        K = n_spans * steps
        self.n_spans, self.steps, self.alpha, self.length = n_spans, steps, alpha, length
        self.sample_duration, self.beta_2 = sample_duration, beta_2
        dz = length / steps
        self.dz = torch.nn.Parameter(torch.full((K,), dz, dtype=DEFAULT_DTYPE), requires_grad=trainable)
        # effective nonlinear length of each step (attenuation inside the step), ordered backwards
        z0 = np.arange(steps) * dz
        leff = (np.exp(-alpha * z0) - np.exp(-alpha * (z0 + dz))) / alpha if alpha > 0 else np.full(steps, dz)
        self.gamma = torch.nn.Parameter(torch.as_tensor(np.tile(gamma * leff[::-1], n_spans), dtype=DEFAULT_DTYPE),
                                        requires_grad=trainable)
        self.coef = torch.nn.Parameter(torch.zeros(K, n_basis, dtype=DEFAULT_DTYPE), requires_grad=trainable)
        self.n_basis = n_basis

    def forward(self, y) -> torch.Tensor:
        """``y``: the received field after the last amplifier, normalised back to the launch power
        (each amplifier exactly made up its span's loss)."""
        q = _c(y).to(complex_of(DEFAULT_DTYPE))
        n = q.shape[-1]
        f = _freq(n, self.sample_duration, q.device)
        w = 2 * math.pi * f
        u = (f / f.abs().max()).abs()
        basis = torch.stack([torch.cos(math.pi * k * u) for k in range(self.n_basis)], 0)   # (n_basis, n)
        # backwards through each span: a dispersion step, then the nonlinear phase of that piece of
        # fibre, gamma * integral of exp(-alpha z) over the piece (the field is at launch power)
        for k in range(self.n_spans * self.steps):
            ph = 0.5 * self.beta_2 * self.dz[k] * w ** 2 + self.coef[k] @ basis
            q = torch.fft.ifft(torch.fft.fft(q) * torch.polar(torch.ones_like(ph), ph))
            phn = self.gamma[k] * q.abs() ** 2
            q = q * torch.polar(torch.ones_like(phn), phn)
        return q
