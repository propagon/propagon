"""The PyTorch engine of Propagon Link (Link 3.1).

Powered by JuliaSpace LLC.

The link blocks of Propagon Link as PyTorch functions and ``torch.nn.Module`` blocks: batched
over any leading axes, on any device PyTorch supports (CUDA, Apple MPS, CPU) and
differentiable where the maths allows, so that any block can sit inside a trained model. The
functions keep the names, arguments and conventions of the NumPy blocks (bit order, LLR sign
``ln P(0)/P(1)``, grid layouts), take NumPy arrays or tensors and return tensors; in double
precision their results equal the NumPy blocks' (the tests check each one).

* mapping - :func:`modulate`, :func:`demodulate` (exact or max-log), :class:`Mapper`,
  :class:`Demapper`;
* OFDM - :func:`ofdm_modulate`, :func:`ofdm_demodulate` (NR cyclic prefixes, WOLA);
* channels - :func:`awgn`, :func:`apply_channel_freq`, :func:`apply_channel_time`,
  :func:`frequency_channel` (any Propagon channel), :class:`TDLChannel` (TR 38.901 TDL fading
  drawn on the device);
* receivers - :func:`equalize` (ZF, MMSE), :func:`detect` (ZF, MMSE, ML, K-best), pilot
  least-squares estimation with linear or LMMSE interpolation (:class:`LSEstimator`);
* coding - CRCs, scrambling, LDPC encoding, layered and flooding decoding (sum-product,
  min-sum variants with trainable factors), rate matching, the DL-SCH chain
  (:func:`sch_encode`, :func:`sch_decode`), polar encoding and SCL decoding;
* Link 3.2 codes - convolutional codes (:func:`viterbi_decode`, :func:`bcjr_decode`), turbo
  codes (:func:`turbo_decode`, :class:`TurboDecoder` with a trainable extrinsic scale), belief
  propagation for any parity-check matrix with trainable edge weights (:func:`bp_decode`,
  :class:`BPDecoder`, :func:`bp_multiloss`), polar BP (:func:`polar_bp_decode`), linear
  codes (:func:`linear_encode`, :func:`osd_decode`);
* Link 3.3 receivers - :func:`ep_detect`, :func:`mmse_pic_detect`, :func:`ml_detect` with
  priors, :func:`idd_receive` and :class:`IDDReceiver` (trainable feedback and state scales),
  :func:`interpolate` with nearest / linear / averaged / LMMSE passes, and superimposed pilots
  with a learned power map and neural receiver (:mod:`propagon.link.engine.superimposed`);
* Link 3.4 - trainable pulse-shaping filters (:mod:`~propagon.link.engine.pulse`),
  differentiable discrete channels (:mod:`~propagon.link.engine.discrete`), the fibre and
  learned digital back-propagation (:mod:`~propagon.link.engine.optical`), and trainable
  constellations with geometric and probabilistic shaping and channel-free training
  (:mod:`~propagon.link.engine.e2e`);
* :func:`run_coded` - the batched coded-link simulator (same result as NumPy's for the same
  ``rng``, or fully on the device with ``fading=``), and :class:`CodedLink`, the chain as a
  trainable module;
* :func:`numpy_block` - run any other NumPy block of Propagon Link on tensors (on the CPU,
  without gradients).

Install PyTorch with ``pip install propagon[torch]``.
"""
from ._core import DEFAULT_DTYPE, set_default_dtype, tensor, to_numpy
from .channel import (TDLChannel, apply_channel_freq, apply_channel_time, awgn, complex_normal, ebno_to_snr,
                      frequency_channel, rayleigh, snr_to_n0, time_taps)
from .crc import crc_attach, crc_check, crc_length, crc_parity, descramble, gold_sequence, scramble
from .estimation import LSEstimator, PilotPattern, interpolate, ls_estimate
from .iterative import (EPDetector, IDDReceiver, MMSEPICDetector, ep_detect, idd_receive, ldpc_siso, ml_detect,
                        mmse_pic_detect)
from . import discrete, e2e, optical, pulse, superimposed
from .bp import BPDecoder, BPResult, PolarBPDecoder, bp_decode, bp_multiloss, polar_bp_decode
from .conv import (BCJRDecoder, ConvCode, TurboCode, TurboDecoder, bcjr_decode, conv_code, conv_encode, lte_conv_code,
                   turbo_code, turbo_decode, turbo_encode, viterbi_decode)
from .linear import LinearCode, bch_code, golay_code, hamming_code, linear_code, linear_encode, ml_decode, osd_decode, rm_code
from .ldpc import (LDPCDecoder, LDPCEncoder, LDPCResult, ldpc_decode, ldpc_encode, ldpc_observable,
                   ldpc_rate_match, ldpc_rate_recover, ldpc_segmentation, syndrome)
from .mapping import Demapper, Mapper, constellation, demodulate, hard_decision, modulate, random_bits
from .mimo import Detector, Equalizer, detect, equalize, layer_demap, layer_map
from .ofdm import OFDMDemodulator, OFDMModulator, ofdm_demodulate, ofdm_modulate, resource_grid
from .polar import PolarCode, polar_code, polar_decode, polar_encode, polar_rate_match, polar_rate_recover, select_path
from .sch import SCHResult, mcs, sch_combine, sch_decode, sch_encode, sch_layout, transport_block_size
from .sim import CodedLink, run_coded


def numpy_block(fn):
    """Wrap a NumPy function of Propagon Link so that it takes and returns tensors.

    Tensor arguments are moved to the CPU as NumPy arrays and array results come back as
    tensors on the device of the first tensor argument. No gradient flows through the call.
    """
    import functools

    import numpy as np
    import torch

    @functools.wraps(fn)
    def wrapper(*args, **kw):
        dev = next((a.device for a in list(args) + list(kw.values()) if isinstance(a, torch.Tensor)), None)
        conv = lambda a: a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else a
        out = fn(*[conv(a) for a in args], **{k: conv(v) for k, v in kw.items()})

        def back(o):
            if isinstance(o, np.ndarray):
                return torch.as_tensor(o, device=dev)
            if isinstance(o, tuple) and not hasattr(o, "_fields"):
                return tuple(back(x) for x in o)
            return o
        return back(out)
    return wrapper


__all__ = [k for k in dir() if not k.startswith("_")]
