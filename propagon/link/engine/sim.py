"""End-to-end coded links on tensors: the batched simulator and a trainable link model.

:func:`run_coded` is :func:`propagon.link.run_coded` for the data-only slot (one layer on
``n_prb`` RBs, perfect channel knowledge, ZF/MMSE and the soft demapper, the DL-SCH chain) with
every slot and every SNR of a batch processed at once on the device. Given a ``channel`` or
``channel_factory`` it draws the transport blocks, channels and noise from the same NumPy
streams as the NumPy simulator and returns the same result; given ``fading`` (a
:class:`~propagon.link.engine.TDLChannel`) everything is drawn on the device.

:class:`CodedLink` is the same chain as a ``torch.nn.Module`` whose forward pass returns the
decoder's LLRs and a training loss, so any trainable block (the demapper's LLR scale, the
min-sum factor, a neural detector passed as ``detector``) learns end to end.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .. import channel as _np_ch
from ..modulation import random_bits as _np_random_bits
from ..modulation import scheme_name
from ..numerology import Carrier
from ..sim import CodedLinkResult, single_port
from ._core import real_of, rtensor
from .channel import complex_normal, snr_to_n0
from .mapping import demodulate, modulate
from .mimo import equalize
from .sch import mcs, sch_decode, sch_encode, sch_layout, transport_block_size

_SCHEMES = {1: "pi/2-bpsk", 2: "qpsk", 4: "16qam", 6: "64qam", 8: "256qam", 10: "1024qam"}


def _setup(carrier, mcs_index, table, n_prb):
    qm, R = mcs(mcs_index, table)
    sch = scheme_name(_SCHEMES[qm])
    sym = carrier.symbols_per_slot
    n_prb = carrier.n_rb if n_prb is None else int(n_prb)
    G = 12 * n_prb * sym * qm
    tbs = transport_block_size(qm, R, n_prb, n_symb=sym, n_dmrs_prb=0)
    return qm, R, sch, sym, n_prb, G, tbs


def run_coded(carrier: Carrier, mcs_index: int = 9, table: str = "qam64", snr_db=(0, 2, 4, 6, 8, 10),
              channel=None, n_blocks: int = 10, equalizer: str = "mmse", demapper: str = "maxlog",
              channel_factory=None, rng=None, normalize: bool = True, tx_weights=None, max_iter: int = 20,
              algorithm: str = "bp", n_prb: int | None = None, target_errors: int | None = None,
              batch: int | None = None, fading=None, device=None, schedule: str = "layered",
              dtype=torch.float64) -> CodedLinkResult:
    """BLER, BER and throughput per SNR of an LDPC-coded link, batched on ``device``.

    Arguments as in :func:`propagon.link.run_coded` (data-only slot, perfect channel knowledge).
    Without ``fading`` the slots use the NumPy simulator's random streams, so with the same
    ``rng`` the result equals NumPy's. ``fading`` (a :class:`~propagon.link.engine.TDLChannel`,
    or any callable ``fading(carrier, batch, generator=g)`` returning ``(batch, n_symbols,
    n_sc, n_rx, n_tx)``) draws channels, bits and noise on the device instead. ``schedule``
    picks the LDPC decoder's schedule; ``dtype`` the real precision.
    """
    t0 = time.time()
    dev = torch.device(device) if device is not None else torch.device("cpu")
    cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
    rng = np.random.default_rng(rng)
    base = int(rng.integers(0, 1 << 62))
    qm, R, sch, sym, n_prb, G, tbs = _setup(carrier, mcs_index, table, n_prb)
    lay = sch_layout(tbs, R, G, qm, 1)
    n_sc = 12 * n_prb
    lo = (carrier.n_sc - n_sc) // 2
    snrs = np.atleast_1d(np.asarray(snr_db, float))
    nb = max(1, int(n_blocks))
    if batch is None:
        batch = (1 << 21) // max(1, snrs.size * G)
        if target_errors:
            batch = min(batch, int(target_errors))
    batch = max(1, min(nb, int(batch)))
    errs = np.zeros(snrs.size)
    errs_b = np.zeros(snrs.size)
    raw = np.zeros(snrs.size)
    its = np.zeros(snrs.size)
    blocks = np.zeros(snrs.size, int)
    active = np.ones(snrs.size, bool)
    gen = torch.Generator(device=dev).manual_seed(base % (1 << 62)) if fading is not None else None
    done = 0
    while done < nb and active.any():
        act = np.flatnonzero(active)
        m = min(batch, nb - done)
        if fading is not None:
            tb = torch.randint(0, 2, (m, tbs), generator=gen, device=dev).to(torch.int8)
            H = fading(carrier, m, generator=gen).to(cdt)                         # (m, S, K, R, T)
            if H.shape[-1] > 1:
                w = torch.zeros(H.shape[-1], dtype=cdt, device=dev)
                if tx_weights is None:
                    w[0] = 1
                else:
                    w = torch.as_tensor(np.asarray(tx_weights, complex), device=dev).to(cdt)
                    w = w / torch.linalg.vector_norm(w)
                H = (H @ w)[..., None]
            if normalize:
                g = torch.sqrt((H.abs() ** 2).mean(dim=(1, 2, 3, 4), keepdim=True))
                H = H / g
            noise = complex_normal((m, H.shape[3], carrier.n_sc, sym), cdt, dev, gen)
        else:
            slot_rng = [np.random.default_rng([base, done + j]) for j in range(m)]
            tb = torch.as_tensor(np.stack([_np_random_bits(tbs, r) for r in slot_rng]), device=dev)
            Hs, ws = [], []
            for j in range(m):
                ch = channel_factory(slot_rng[j]) if channel_factory is not None else channel
                if ch is not None and ch.coeff.shape[2] > 1:
                    ch = single_port(ch, tx_weights)
                if ch is None:
                    Hj = np.ones((sym, carrier.n_sc, 1, 1), complex)
                else:
                    Hj = _np_ch.frequency_channel(ch, carrier, 1)
                    if normalize:
                        Hj = Hj / np.sqrt(np.mean(np.abs(Hj) ** 2) * Hj.shape[3])
                Hs.append(Hj)
                nr = np.random.default_rng([base, done + j, 1])
                shape = (Hj.shape[2], carrier.n_sc, sym)
                ws.append((nr.standard_normal(shape) + 1j * nr.standard_normal(shape)) / math.sqrt(2))
            H = torch.as_tensor(np.stack(Hs), device=dev).to(cdt)
            noise = torch.as_tensor(np.stack(ws), device=dev).to(cdt)
        cw = sch_encode(tb, R, G, qm)                                             # (m, G)
        x = modulate(cw, sch).to(cdt)
        grid = torch.zeros((m, 1, carrier.n_sc, sym), dtype=cdt, device=dev)
        grid[:, 0, lo:lo + n_sc] = x.reshape(m, sym, n_sc).transpose(1, 2)
        rx = torch.einsum("bskru,buks->brks", H, grid)
        n0 = torch.as_tensor(10.0 ** (-snrs[act] / 10), dtype=real_of(cdt), device=dev)   # (S,)
        y = rx[None] + torch.sqrt(n0)[:, None, None, None, None] * noise[None]    # (S, m, R, K, sym)
        xh, var = equalize(y, H[None], n0[:, None], equalizer)                    # (S, m, 1, K, sym)
        xh = xh[:, :, 0, lo:lo + n_sc].transpose(-1, -2).reshape(act.size, m, -1)
        var = var[:, :, 0, lo:lo + n_sc].transpose(-1, -2).reshape(act.size, m, -1)
        llr = demodulate(xh, sch, var, demapper)                                  # (S, m, G)
        raw[act] += ((llr < 0) != cw[None].bool()).sum(dim=(1, 2)).cpu().numpy()
        res = sch_decode(llr, tbs, R, qm, max_iter=max_iter, algorithm=algorithm, schedule=schedule)
        errs[act] += (~res.tb_ok).sum(1).cpu().numpy()
        errs_b[act] += (res.bits != tb[None]).sum(dim=(1, 2)).cpu().numpy()
        its[act] += res.iterations.to(torch.float64).mean(dim=2).sum(dim=1).cpu().numpy()
        blocks[act] += m
        done += m
        if target_errors:
            active &= errs < int(target_errors)
    n_run = np.maximum(blocks, 1)
    slot_s = 1e-3 / (carrier.scs_khz / 15)
    return CodedLinkResult(snr_db=snrs, bler=errs / n_run, ber=errs_b / (n_run * tbs), raw_ber=raw / (n_run * G),
                           throughput_mbps=tbs * (1 - errs / n_run) / slot_s / 1e6, iterations=its / n_run,
                           tbs=int(tbs), qm=int(qm), rate=float(R), effective_rate=tbs / G, G=int(G),
                           code_blocks=lay.C, base_graph=lay.bg, carrier=carrier, blocks=blocks,
                           seconds=time.time() - t0, layers=1, estimator="perfect", detector=equalizer,
                           tbs_codewords=(int(tbs),), bler_codewords=((errs / n_run).tolist(),))


class CodedLink(torch.nn.Module):
    """A trainable coded link: DL-SCH encoder, mapper, channel, detector, demapper, LDPC decoder.

    ``forward(batch, snr_db)`` draws ``batch`` transport blocks and channels on the module's
    device and returns a dict with ``loss`` (binary cross-entropy of the decoder's a-posteriori
    LLRs against the code block bits, natural log), ``llr`` (S, B, C, K), ``bits`` and ``tb_ok``.
    Trainable parts: ``llr_scale`` (the demapper output scale), ``alpha`` / ``beta`` of the
    min-sum decoder, and any ``torch.nn.Module`` passed as ``detector`` (called as
    ``detector(y, H, n0)`` with ``y (..., n_re, n_rx)``, ``H (..., n_re, n_rx, 1)``, returning
    LLRs ``(..., n_re, q)``).
    """

    def __init__(self, carrier: Carrier, mcs_index: int = 9, table: str = "qam64", fading=None,
                 n_prb: int | None = None, max_iter: int = 10, algorithm: str = "nms", alpha: float = 0.75,
                 beta: float = 0.5, schedule: str = "flooding", detector=None, demapper: str = "maxlog",
                 equalizer: str = "mmse", trainable: bool = True):
        super().__init__()
        self.carrier = carrier
        self.qm, self.R, self.sch, self.sym, self.n_prb, self.G, self.tbs = _setup(carrier, mcs_index, table, n_prb)
        self.lay = sch_layout(self.tbs, self.R, self.G, self.qm, 1)
        self.fading = fading
        self.max_iter, self.algorithm, self.schedule = int(max_iter), algorithm, schedule
        self.detector, self.demapper, self.equalizer = detector, demapper, equalizer
        self.llr_scale = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64), requires_grad=trainable)
        self.alpha = torch.nn.Parameter(torch.tensor(float(alpha), dtype=torch.float64), requires_grad=trainable)
        self.beta = torch.nn.Parameter(torch.tensor(float(beta), dtype=torch.float64), requires_grad=trainable)

    @property
    def device(self):
        return self.llr_scale.device

    def forward(self, batch: int, snr_db, generator=None, early_stop: bool = False):
        from .crc import crc_check
        from .ldpc import ldpc_decode
        from .mimo import _linear
        from .sch import _cb_bits, sch_combine
        dev = self.device
        cdt = torch.complex128
        m, sym, n_sc = int(batch), self.sym, 12 * self.n_prb
        K = self.carrier.n_sc
        lo = (K - n_sc) // 2
        tb = torch.randint(0, 2, (m, self.tbs), generator=generator, device=dev).to(torch.int8)
        cbits = _cb_bits(tb, self.lay)                                         # (m, C, K) with filler
        cw = sch_encode(tb, self.R, self.G, self.qm)
        x = modulate(cw, self.sch).to(cdt)
        if self.fading is None:
            H = torch.ones((m, sym, K, 1, 1), dtype=cdt, device=dev)
        else:
            H = self.fading(self.carrier, m, generator=generator).to(cdt)[..., :1]
            H = H / torch.sqrt((H.abs() ** 2).mean(dim=(1, 2, 3, 4), keepdim=True))
        Hd = H[:, :, lo:lo + n_sc]                                             # (m, sym, n_sc, R, 1)
        xs = x.reshape(m, sym, n_sc)
        snr = rtensor(snr_db).to(dev).reshape(-1)
        n0 = 10.0 ** (-snr / 10)
        noise = complex_normal((snr.numel(),) + Hd.shape[:-1], cdt, dev, generator)
        y = Hd[..., 0] * xs[..., None] + torch.sqrt(n0).reshape(-1, 1, 1, 1, 1) * noise   # (S, m, sym, n_sc, R)
        if self.detector is not None:
            llr = self.detector(y.reshape(snr.numel(), m, -1, y.shape[-1]),
                                Hd.reshape(m, -1, Hd.shape[-2], 1).expand(snr.numel(), -1, -1, -1, -1),
                                n0.reshape(-1, 1, 1).expand(-1, m, sym * n_sc)).reshape(snr.numel(), m, -1)
        else:
            Hn = Hd.expand((snr.numel(),) + Hd.shape)
            nn0 = n0.reshape(-1, 1, 1, 1).expand(-1, m, sym, n_sc)
            xh, var = _linear(y, Hn, nn0, self.equalizer)
            llr = demodulate(xh[..., 0].reshape(snr.numel(), m, -1), self.sch,
                             var[..., 0].reshape(snr.numel(), m, -1), self.demapper)
        llr = self.llr_scale * llr
        soft = sch_combine(llr, self.tbs, self.R, self.qm)                     # (S, m, C, N)
        res = ldpc_decode(soft, self.lay.bg, self.lay.Z, self.lay.n_filler, self.max_iter, self.algorithm,
                          self.alpha, self.beta, early_stop, self.schedule)
        target = cbits[None, :, :, :self.lay.Kp].to(res.llr.dtype)
        logits = -res.llr[..., :self.lay.Kp]                                   # LLR>0 means bit 0
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target.expand_as(logits))
        if self.lay.C == 1:
            b = res.bits[..., 0, :self.lay.Kp]
        else:
            b = res.bits[..., :self.lay.Kp - 24].reshape(snr.numel(), m, -1)
        tb_ok = crc_check(b, self.lay.crc)
        return {"loss": loss, "llr": res.llr, "bits": res.bits, "tb_ok": tb_ok, "iterations": res.iterations}
