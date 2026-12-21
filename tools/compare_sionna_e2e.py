"""Link 3.4 against Sionna PHY: pulses, windows, resampling, spectra, discrete channels, the
optical fibre, constellations and demapping with custom (trained) points.

    PYTHONPATH=.:/path/to/sionna/src python tools/compare_sionna_e2e.py --out docs/link-e2e-compare.json

Every check feeds identical inputs to both libraries (Sionna LLRs are ln P1/P0, flipped here).
Sionna's code is only called, never copied.
"""
import argparse
import json
import time

import numpy as np
import torch

from propagon.link import discrete as D, optical as O, pulse as P
from propagon.link.constellations import Constellation
from propagon.link.engine import e2e as E

torch.set_default_dtype(torch.float64)
LOG = {}


def T(x):
    return torch.as_tensor(np.asarray(x))


def step_pulse():
    from sionna.phy.signal import (Downsampling, RaisedCosineFilter, RootRaisedCosineFilter, SincFilter, Upsampling,
                                   convolve, empirical_aclr, empirical_psd)
    out = {"taps": 0.0, "aclr_rel": 0.0}
    for cls, name in ((RaisedCosineFilter, "rc"), (RootRaisedCosineFilter, "rrc")):
        for beta in (0.1, 0.22, 0.25, 0.5, 1.0):
            for sps, span in ((4, 16), (8, 8), (3, 7)):
                for win in (None, "hann", "hamming", "blackman"):
                    s = cls(span, sps, beta, window=win, precision="double")
                    h = s.coefficients
                    if win:
                        h = s.window(h.to(torch.complex128)).real
                    h = h.numpy() / np.sqrt(np.sum(np.abs(h.numpy()) ** 2))
                    f = getattr(P.Filter, name)(span, sps, beta, window=win)
                    out["taps"] = max(out["taps"], float(np.abs(h - f.coefficients).max()))
                    a = float(s.aclr)
                    out["aclr_rel"] = max(out["aclr_rel"], abs(a - f.aclr()) / a)
    s = SincFilter(8, 4, precision="double").coefficients.numpy()
    out["sinc_taps"] = float(np.abs(s / np.linalg.norm(s) - P.Filter.sinc(8, 4).coefficients).max())
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, 200)) + 1j * rng.standard_normal((5, 200))
    h = rng.standard_normal(33) + 1j * rng.standard_normal(33)
    out["convolve"] = max(float(np.abs(convolve(T(x), T(h), pad, precision="double").numpy() - P.convolve(x, h, pad)).max())
                          for pad in ("full", "same", "valid"))
    u = Upsampling(4, precision="double")(T(x)).numpy()
    out["upsample"] = float(np.abs(u - P.upsample(x, 4)).max())
    out["downsample"] = float(np.abs(Downsampling(4, 3, 40, precision="double")(T(u)).numpy() - P.downsample(u, 4, 3, 40)).max())
    _, ps = empirical_psd(T(u), show=False, oversampling=4, precision="double")
    out["psd_rel"] = float(np.abs(ps.numpy() - P.empirical_psd(u, 4)[1]).max() / ps.numpy().max())
    a = float(empirical_aclr(T(u), oversampling=4, precision="double"))
    out["aclr_signal_rel"] = abs(a - P.empirical_aclr(u, 4)) / a
    # ACLR of a 0.22 RRC over span: the window trades span for leakage
    out["rrc_aclr_db"] = {str(sp): {w or "none": 10 * np.log10(P.Filter.rrc(sp, 8, 0.22, window=w).aclr())
                                    for w in (None, "hann", "blackman")} for sp in (4, 8, 16, 32)}
    print("pulse", {k: v for k, v in out.items() if k != "rrc_aclr_db"})
    LOG["pulse"] = out


def step_discrete():
    from sionna.phy.channel import BinaryErasureChannel, BinaryMemorylessChannel, BinarySymmetricChannel, BinaryZChannel
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2, (200, 1000)).astype(float)
    out = {}
    # LLR values: one LLR per (input, output) pair; compare the LLR for each received value
    for name, sio, ours, p in (("bsc", BinarySymmetricChannel, D.bsc, 0.07), ("z", BinaryZChannel, D.z_channel, 0.2)):
        ch = sio(return_llrs=True, precision="double")
        ls = -ch(T(x), p).numpy()
        lo = ours(x, p, rng, llr=True)
        vals_s, vals_o = np.unique(np.round(ls, 9)), np.unique(np.round(lo, 9))
        ys = ch.__class__(precision="double")(T(x), p).numpy()
        out[name] = {"llr_values_sionna": vals_s.tolist(), "llr_values_propagon": vals_o.tolist(),
                     "flip_rate_sionna": float(np.mean(ys != x)), "flip_rate_propagon": float(np.mean(ours(x, p, rng) != x))}
    ch = BinaryMemorylessChannel(return_llrs=True, precision="double")
    ls = -ch(T(x), (0.05, 0.2)).numpy()
    lo = D.bmc(x, 0.05, 0.2, rng, llr=True)
    out["bmc"] = {"llr_values_sionna": np.unique(np.round(ls, 9)).tolist(), "llr_values_propagon": np.unique(np.round(lo, 9)).tolist()}
    yb = BinaryErasureChannel(precision="double")(T(x), 0.3).numpy()
    out["bec"] = {"erasure_rate_sionna": float(np.mean(yb == -1)), "erasure_rate_propagon": float(np.mean(D.bec(x, 0.3, rng) == -1))}
    out["capacity"] = {"bsc_0.07": float(D.bsc_capacity(0.07)), "bec_0.3": float(D.bec_capacity(0.3)),
                       "z_0.2": float(D.z_capacity(0.2)), "z_0.2_numeric": D.bmc_capacity(0.0, 0.2)[0]}
    print("discrete", out)
    LOG["discrete"] = out


def step_optical():
    from sionna.phy.channel.optical import EDFA, SSFM
    rng = np.random.default_rng(0)
    n = 2048
    x = np.sqrt(5e-3) * (rng.standard_normal((3, n)) + 1j * rng.standard_normal((3, n)))
    x2 = np.sqrt(5e-3) * (rng.standard_normal((3, 2, n)) + 1j * rng.standard_normal((3, 2, n)))
    out = {}
    for key, kw in (("fixed_50", dict(n_ssfm=50)), ("window", dict(n_ssfm=50, half_window_length=100)),
                    ("manakov", dict(n_ssfm=20, with_manakov=True)), ("no_nonlinearity", dict(n_ssfm=5, with_nonlinearity=False)),
                    ("adaptive", dict(n_ssfm="adaptive", phase_inc=1e-2))):
        s = SSFM(alpha=0.046, beta_2=-21.67, gamma=1.27, length=80, sample_duration=1.0, precision="double", **kw)
        o = O.SSFM(alpha=0.046, beta_2=-21.67, gamma=1.27, length=80, sample_duration=1.0,
                   **{k.replace("with_", ""): v for k, v in kw.items()})
        xi = x2 if kw.get("with_manakov") else x
        ys = s(T(xi)).numpy()
        out[key] = float(np.abs(ys - o(xi)).max() / np.abs(ys).max())
    s = SSFM(alpha=0.046, length=80, n_ssfm=10, with_amplification=True, precision="double")
    o = O.SSFM(length=80, n_ssfm=10, amplification=True)
    out["raman_noise_var"] = {"sionna": float(s(torch.zeros(4000, 64, dtype=torch.complex128)).numpy().var()),
                              "propagon": float(o(np.zeros((4000, 64)), rng).var()), "theory": o.raman_noise_power}
    g = float(np.exp(0.046 * 80))
    e, eo = EDFA(g=g, f=10 ** 0.5, dt=1e-12, precision="double"), O.EDFA(g=g, f=10 ** 0.5, dt=1e-12)
    out["edfa_noise_var"] = {"sionna": float(e(torch.zeros(4000, 64, dtype=torch.complex128)).numpy().var()),
                             "propagon": float(eo(np.zeros((4000, 64)), rng).var()), "theory": eo.noise_power}
    t0 = time.time()
    xs = np.sqrt(5e-3) * (rng.standard_normal((64, 8192)) + 1j * rng.standard_normal((64, 8192)))
    s = SSFM(alpha=0.046, beta_2=-21.67, gamma=1.27, length=80, n_ssfm=200, sample_duration=1.0, precision="double")
    s(T(xs))
    ts = time.time() - t0
    t0 = time.time()
    O.SSFM(n_ssfm=200)(xs)
    tn = time.time() - t0
    from propagon.link.engine import optical as EO
    t0 = time.time()
    EO.SSFM(n_ssfm=200)(T(xs))
    te = time.time() - t0
    out["speed_s"] = {"sionna": ts, "numpy": tn, "engine": te, "what": "64 x 8192 samples, 200 steps, CPU"}
    print("optical", out)
    LOG["optical"] = out


def step_constellation():
    from sionna.phy.mapping import Constellation as SC, Demapper, Mapper
    out = {}
    for q in (2, 4, 6, 8):
        sp = SC("qam", q, precision="double").points.numpy()
        out[f"qam{q}_points"] = float(np.abs(sp - Constellation.qam(q).points).max())
    for q in (1, 2, 3):
        sp = SC("pam", q, precision="double").points.numpy()
        out[f"pam{q}_points"] = float(np.abs(sp - Constellation.pam(q).points).max())
    rng = np.random.default_rng(2)
    pts = rng.standard_normal(16) + 1j * rng.standard_normal(16)
    pts /= np.sqrt(np.mean(np.abs(pts) ** 2))
    sc = SC("custom", 4, points=T(pts), precision="double")
    c = Constellation(pts)
    b = rng.integers(0, 2, (50, 400)).astype(float)
    xs = Mapper(constellation=sc, precision="double")(T(b)).numpy()
    out["custom_map"] = float(np.abs(xs - c.map(b)).max())
    n0 = 0.2
    y = xs + np.sqrt(n0 / 2) * (rng.standard_normal(xs.shape) + 1j * rng.standard_normal(xs.shape))
    prior = rng.normal(0, 2, b.shape)
    for m, mo in (("app", "exact"), ("maxlog", "maxlog")):
        dm = Demapper(m, constellation=sc, precision="double")
        ls = -dm(T(y), n0).numpy()
        out[f"custom_demap_{mo}"] = float(np.abs(ls - c.demap(y, n0, mo)).max())
        lsp = -dm(T(y), n0, T(-prior.reshape(50, 100, 4))).numpy()
        out[f"custom_demap_prior_{mo}"] = float(np.abs(lsp - c.demap(y, n0, mo, prior=prior)).max())
        le = E.demap(torch.as_tensor(y), n0, torch.as_tensor(pts), mo).numpy()
        out[f"engine_demap_{mo}"] = float(np.abs(le - c.demap(y, n0, mo)).max())
    print("constellation", out)
    LOG["constellation"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="pulse,discrete,optical,constellation")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    import sionna
    LOG["sionna_version"] = sionna.__version__
    for s in a.steps.split(","):
        globals()["step_" + s]()
        if a.out:
            old = {}
            try:
                old = json.load(open(a.out))
            except (OSError, ValueError):
                pass
            old.update(LOG)
            json.dump(old, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
