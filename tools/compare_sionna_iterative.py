"""Compare Propagon Link 3.3 (iterative receivers, pilot interpolation) with Sionna PHY.

Run with a Python that has Sionna (PyTorch, >= 2.0) installed, from the repository root::

    PYTHONPATH=. python tools/compare_sionna_iterative.py --out docs/link-iterative-compare.json

Steps (``--steps``): ``ep`` (EP detector LLRs), ``pic`` (MMSE-PIC, 1 and 3 self-iterations,
with priors), ``ml`` (ML with priors), ``interp`` (LS + nearest / linear / time-average
interpolation on one grid, the TDL covariance matrices and LMMSE estimation error), ``idd``
(BLER of LMMSE, EP, IDD and, with ``--kbest``, K-best on the same channels and noise, 4 x 16 MU-MIMO, 16-QAM, rate 1/2) and
``speed``.  Sionna's code is only called, never copied.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from propagon.link import detect, iterative as IT, pilots as P

LOG = {}


def flip(x):
    return -np.asarray(x)


def data(rng, n=1000, R=8, U=4, scheme="16qam", n0=0.2):
    pts, lab = IT.points(scheme)
    idx = rng.integers(0, len(pts), (n, U))
    H = (rng.standard_normal((n, R, U)) + 1j * rng.standard_normal((n, R, U))) / np.sqrt(2)
    y = np.einsum("nru,nu->nr", H, pts[idx]) + np.sqrt(n0 / 2) * (rng.standard_normal((n, R)) + 1j * rng.standard_normal((n, R)))
    return y, H, lab[idx], n0


def T(x):
    return torch.tensor(np.asarray(x))


def step_ep():
    from sionna.phy.mimo import EPDetector
    rng = np.random.default_rng(1)
    out = {}
    for sch, q in (("qpsk", 2), ("16qam", 4), ("64qam", 6)):
        y, H, bits, n0 = data(rng, scheme=sch, n0={"qpsk": 0.3, "16qam": 0.1, "64qam": 0.02}[sch])
        S = T(np.broadcast_to(n0 * np.eye(y.shape[1]), (y.shape[0],) + (y.shape[1],) * 2).astype(complex))
        ep = EPDetector("bit", q, l=10, beta=0.9, precision="double")
        Ls = flip(ep(T(y), T(H), S).numpy())
        lev = np.unique(IT.points(sch)[0].real)
        Lo = IT.ep_detect(y, H, n0, sch, n_iter=10, beta=0.9, prior_var=np.var(lev, ddof=1))   # Sionna's start
        Ld = IT.ep_detect(y, H, n0, sch, n_iter=10, beta=0.9)                                    # ours
        out[sch] = {"max_abs_llr_diff": float(np.abs(Ls - Lo).max()),
                    "max_rel_llr_diff": float(np.abs(Ls - Lo).max() / np.abs(Ls).max()),
                    "ber_sionna": float(np.mean((Ls < 0) != bits)), "ber_propagon": float(np.mean((Ld < 0) != bits)),
                    "ber_propagon_sionna_start": float(np.mean((Lo < 0) != bits))}
        print("ep", sch, out[sch])
    LOG["ep"] = out


def step_pic():
    from sionna.phy.mimo import MMSEPICDetector
    rng = np.random.default_rng(2)
    out = {}
    for sch, q in (("qpsk", 2), ("16qam", 4)):
        y, H, bits, n0 = data(rng, scheme=sch)
        S = T(np.broadcast_to(n0 * np.eye(y.shape[1]), (y.shape[0],) + (y.shape[1],) * 2).astype(complex))
        pr = (1 - 2 * bits) * rng.uniform(0, 4, bits.shape)
        for it in (1, 3):
            for m in ("maxlog", "app"):
                det = MMSEPICDetector("bit", m, num_iter=it, constellation_type="qam", num_bits_per_symbol=q,
                                      precision="double")
                Ls = flip(det(T(y), T(H), S, T(-pr)).numpy())
                Lo = IT.mmse_pic_detect(y, H, n0, sch, pr, n_iter=it, method="maxlog" if m == "maxlog" else "exact")
                out[f"{sch}_iter{it}_{m}"] = float(np.abs(Ls - Lo).max())
        print("pic", sch, out)
    LOG["pic"] = {"max_abs_llr_diff": out}


def step_ml():
    from sionna.phy.mimo import MaximumLikelihoodDetector
    rng = np.random.default_rng(3)
    y, H, bits, n0 = data(rng, n=400, R=4, U=2, scheme="16qam")
    S = T(np.broadcast_to(n0 * np.eye(4), (400, 4, 4)).astype(complex))
    pr = (1 - 2 * bits) * rng.uniform(0, 3, bits.shape)
    out = {}
    for m in ("maxlog", "app"):
        det = MaximumLikelihoodDetector("bit", m, 2, constellation_type="qam", num_bits_per_symbol=4, precision="double")
        Ls = flip(det(T(y), T(H), S, T(-pr)).numpy())
        Lo = IT.ml_detect(y, H, n0, "16qam", pr, method="maxlog" if m == "maxlog" else "exact") + pr
        out[m] = float(np.abs(Ls - Lo).max())
    print("ml", out)
    LOG["ml"] = {"max_abs_llr_diff_aposteriori": out}


def step_interp():
    from sionna.phy.ofdm import LSChannelEstimator, PilotPattern as SPP, ResourceGrid, tdl_freq_cov_mat, tdl_time_cov_mat
    rng = np.random.default_rng(4)
    K, S, R = 48, 14, 2
    pp = P.PilotPattern.block(K, S, 1, 2, (2, 11), rng=0)
    mask = np.zeros((1, 1, S, K), np.int32)
    mask[0, 0][np.ix_(pp.symbols[0], pp.subcarriers[0])] = 1
    pil = np.asarray(pp.values[0]).reshape(1, 1, -1)          # symbol-major, subcarrier-minor
    spp = SPP(mask, pil.astype(np.complex128), precision="double")
    rg = ResourceGrid(num_ofdm_symbols=S, fft_size=K, subcarrier_spacing=30e3, num_tx=1, num_streams_per_tx=1,
                      pilot_pattern=spp, precision="double")
    y = rng.standard_normal((5, R, K, S)) + 1j * rng.standard_normal((5, R, K, S))
    ys = T(np.transpose(y, (0, 1, 3, 2))[:, None])           # (B, 1, R, S, K)
    no = T(np.full((5, 1, R), 0.1))
    hl, el = P.ls_estimate(y, pp, 0.1)
    out = {}
    for it, (meth, avg) in {"nn": ("nearest", False), "lin": ("linear", False), "lin_time_avg": ("linear", True)}.items():
        est = LSChannelEstimator(rg, interpolation_type=it, precision="double")
        hs, _ = est(ys, no)
        hs = hs.numpy()[:, 0, :, 0, 0]                        # (B, R, S, K)
        ho = P.interpolate(hl, pp, meth, el, time_avg=avg, edges="extrapolate")[..., 0]   # (B, S, K, R)
        ho = np.transpose(ho, (0, 3, 1, 2))
        out[it] = float(np.abs(hs - ho).max())
    Rf_s = tdl_freq_cov_mat("C", 30e3, K, 300e-9, precision="double").numpy()
    Rf_o = P.tdl_frequency_covariance("C", 300e-9, 30e3, K)
    Rt_s = tdl_time_cov_mat("A", 30 / 3.6, 3.5e9, 35.7e-6, S, precision="double").numpy()
    Rt_o = P.time_covariance(30 / 3.6 * 3.5e9 / 299792458.0, 35.7e-6, S)
    # LMMSE: NMSE on TDL-C 300 ns, 30 km/h at 3.5 GHz, same LS inputs
    from sionna.phy.ofdm import LMMSEChannelEstimator
    from propagon.link.neural import tdl_grid
    Ts = 1 / 30e3 * (1 + 144 / 2048)
    fd = 30 / 3.6 * 3.5e9 / 299792458.0
    Rf = P.tdl_frequency_covariance("C", 300e-9, 30e3, K)
    Rt = P.time_covariance(fd, Ts, S)
    nmse = {"sionna": [], "propagon": [], "propagon_linear": []}
    for snr in (0, 10, 20):
        n0 = 10 ** (-snr / 10)
        Hs = np.stack([tdl_grid("C", 300e-9, 30 / 3.6, 3.5e9, np.arange(S) * Ts, np.arange(K) * 30e3, R, rng=rng)
                       for _ in range(64)])                                    # (B, S, K, R)
        Hg = np.transpose(Hs, (0, 3, 2, 1))                                    # (B, R, K, S)
        xg = pp.pilot_grid()[0]
        y = Hg * xg + np.sqrt(n0 / 2) * (rng.standard_normal(Hg.shape) + 1j * rng.standard_normal(Hg.shape))
        hl, el = P.ls_estimate(y, pp, n0)
        ho = P.interpolate(hl, pp, "lmmse", el, freq_cov=Rf, time_cov=Rt)[..., 0]
        hlin = P.interpolate(hl, pp, "linear", el, edges="extrapolate")[..., 0]
        est = LMMSEChannelEstimator(rg, T(Rt), T(Rf), order="f-t", precision="double")
        hs, _ = est(T(np.transpose(y, (0, 1, 3, 2))[:, None]), T(np.full((64, 1, R), n0)))
        hs = np.transpose(hs.numpy()[:, 0, :, 0, 0], (0, 2, 3, 1))              # (B, S, K, R)
        e = lambda h: float(np.sum(np.abs(h - Hs) ** 2) / np.sum(np.abs(Hs) ** 2))
        nmse["sionna"].append(e(hs)), nmse["propagon"].append(e(ho)), nmse["propagon_linear"].append(e(hlin))
    out["lmmse_nmse_db"] = {k: [round(10 * np.log10(v), 3) for v in vs] for k, vs in nmse.items()}
    out["lmmse_snr_db"] = [0, 10, 20]
    out["tdl_freq_cov_C"] = float(np.abs(Rf_s - Rf_o).max())
    out["tdl_time_cov_A"] = float(np.abs(Rt_s - Rt_o).max())
    print("interp", out)
    LOG["interp"] = {"max_abs_diff": out}


def step_idd(blocks=640, ebnos=(-8, -7, -6, -5), kbest=False):
    """BLER on the same channels and noise: Sionna's blocks vs ours (4 x 16, 16-QAM, rate 1/2,
    576 symbols per stream, iid Rayleigh block fading, perfect CSI), each with the min-sum
    rule (Sionna's IDD tutorial) and the sum-product rule, 12 iterations per decoding."""
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
    from sionna.phy.mapping import Constellation, Mapper
    from sionna.phy.mimo import EPDetector, KBestDetector, LinearDetector, MMSEPICDetector
    U, R, q, n_re = 4, 16, 4, 576
    N, K = n_re * q, n_re * q // 2
    code = IT.ldpc_block(K, N, q)
    const = Constellation("qam", q, precision="double")
    enc = LDPC5GEncoder(K, N, num_bits_per_symbol=q, precision="double")
    mapper = Mapper(constellation=const, precision="double")
    lmmse = LinearDetector("lmmse", "bit", "maxlog", constellation=const, precision="double")
    epd = EPDetector("bit", q, precision="double")
    kb = KBestDetector("bit", U, 64, constellation=const, precision="double")
    pic = MMSEPICDetector("bit", "maxlog", constellation=const, precision="double")
    dec_s = LDPC5GDecoder(enc, return_infobits=False, num_iter=12, return_state=True, hard_out=False, cn_update="minsum")
    dec_f = LDPC5GDecoder(enc, return_infobits=True, num_iter=12, return_state=True, hard_out=True, cn_update="minsum")
    dec_1 = LDPC5GDecoder(enc, return_infobits=True, num_iter=12, hard_out=True, cn_update="minsum")
    # the same with the sum-product rule (Propagon's default) for a like-for-like check
    dec_sp = LDPC5GDecoder(enc, return_infobits=False, num_iter=12, return_state=True, hard_out=False, cn_update="boxplus-phi")
    dec_fp = LDPC5GDecoder(enc, return_infobits=True, num_iter=12, return_state=True, hard_out=True, cn_update="boxplus-phi")
    dec_1p = LDPC5GDecoder(enc, return_infobits=True, num_iter=12, hard_out=True, cn_update="boxplus-phi")
    res = {"ebno_db": list(ebnos), "blocks": blocks, "sionna": {}, "propagon": {}, "time_s": {"sionna": {}, "propagon": {}}}
    B = 64
    for eb in ebnos:
        n0 = 1.0 / (10 ** (eb / 10) * q * 0.5)
        errs = {}
        tt = {}
        rng = np.random.default_rng(100 + int(eb * 10))
        for rep in range(blocks // B):
            H = IT.rayleigh_mimo(B, n_re, R, U, rng)
            w = np.sqrt(n0 / 2) * (rng.standard_normal((B, n_re, R)) + 1j * rng.standard_normal((B, n_re, R)))
            # Sionna transmitter
            bs = torch.randint(0, 2, (B, U, K), dtype=torch.float64)
            xs = mapper(enc(bs)).numpy()                                         # (B, U, n_re)
            ys = np.einsum("bnru,bun->bnr", H, xs) + w
            Sm = T(np.broadcast_to(n0 * np.eye(R), (B * n_re, R, R)).astype(complex))
            yf, Hf = T(ys.reshape(-1, R)), T(H.reshape(-1, R, U))

            def cw(L):
                return T(L.reshape(B, n_re, U, q).transpose(0, 2, 1, 3).reshape(B, U, N))

            def re(L):
                return T(L.numpy().reshape(B, U, n_re, q).transpose(0, 2, 1, 3).reshape(-1, U, q))

            def err(name, bh, b):
                errs.setdefault(name, 0)
                errs[name] += int(np.any(np.asarray(bh) != np.asarray(b), axis=-1).sum())

            for name, det in (("LMMSE", lmmse), ("EP", epd)) + ((("K-best 64", kb),) if kbest else ()):
                for sfx, dec in (("min-sum", dec_1), ("sum-product", dec_1p)):
                    t0 = time.time()
                    L = det(yf, Hf, Sm).numpy()
                    bh = dec(cw(L)).numpy()
                    key = f"sionna {name} {sfx}"
                    tt[key] = tt.get(key, 0.0) + time.time() - t0
                    err(key, bh, bs.numpy())
            for nidd in (2, 3):
                for sfx, ds, df in (("min-sum", dec_s, dec_f), ("sum-product", dec_sp, dec_fp)):
                    t0 = time.time()
                    Lch = cw(lmmse(yf, Hf, Sm).numpy())
                    Ld, msg = ds(Lch)
                    Lch = cw(pic(yf, Hf, Sm, re(Ld)).numpy())
                    for _ in range(nidd - 2):
                        Ld, msg = ds(Lch, msg_v2c=msg)
                        Lch = cw(pic(yf, Hf, Sm, re(Ld)).numpy())
                    bh, _ = df(Lch, msg_v2c=msg)
                    key = f"sionna IDD {nidd} {sfx}"
                    tt[key] = tt.get(key, 0.0) + time.time() - t0
                    err(key, bh.numpy(), bs.numpy())
            # Propagon on the same channels and noise
            bo, xo = IT.transmit_blocks(code, "16qam", B, U, rng)
            yo = np.einsum("bnru,bnu->bnr", H, xo) + w
            for name, kw in (("LMMSE sum-product", dict(n_idd=1)), ("EP sum-product", dict(n_idd=1, first="ep")),
                             ("IDD 2 sum-product", dict(n_idd=2)), ("IDD 3 sum-product", dict(n_idd=3)),
                             ("LMMSE min-sum", dict(n_idd=1, algorithm="ms")), ("EP min-sum", dict(n_idd=1, first="ep", algorithm="ms")),
                             ("IDD 2 min-sum", dict(n_idd=2, algorithm="ms")), ("IDD 3 min-sum", dict(n_idd=3, algorithm="ms"))):
                t0 = time.time()
                bh, _ = IT.idd_receive(yo, H, n0, "16qam", code, **kw)
                tt.setdefault("propagon " + name, 0.0)
                tt["propagon " + name] += time.time() - t0
                err("propagon " + name, bh, bo)
            if not kbest:
                continue
            t0 = time.time()
            Lk = detect(yo.reshape(-1, R), H.reshape(-1, R, U), n0, "16qam", "kbest", k=64)
            Lcw = Lk.reshape(B, n_re, U, q).transpose(0, 2, 1, 3).reshape(B * U, N)
            _, info, _ = code.decode(Lcw, 12)
            tt.setdefault("propagon K-best 64", 0.0)
            tt["propagon K-best 64"] += time.time() - t0
            err("propagon K-best 64", (info < 0).reshape(B, U, K), bo)
        for k, v in errs.items():
            side, name = k.split(" ", 1)
            res[side].setdefault(name, []).append(v / (blocks * U))
            res["time_s"][side].setdefault(name, []).append(tt[k])
        print("idd", eb, {k: v / (blocks * U) for k, v in errs.items()})
    LOG["idd"] = res


def step_speed():
    from sionna.phy.mimo import EPDetector, MMSEPICDetector
    rng = np.random.default_rng(5)
    y, H, bits, n0 = data(rng, n=20000, R=16, U=4)
    S = T(np.broadcast_to(n0 * np.eye(16), (20000, 16, 16)).astype(complex))
    out = {}
    ep = EPDetector("bit", 4, precision="double")
    pic = MMSEPICDetector("bit", "maxlog", constellation_type="qam", num_bits_per_symbol=4, precision="double")
    pr = T(np.zeros(bits.shape))
    from propagon.link.engine import iterative as E
    for name, f in (("sionna EP", lambda: ep(T(y), T(H), S)), ("numpy EP", lambda: IT.ep_detect(y, H, n0, "16qam")),
                    ("engine EP", lambda: E.ep_detect(y, H, n0, "16qam")),
                    ("sionna MMSE-PIC", lambda: pic(T(y), T(H), S, pr)),
                    ("numpy MMSE-PIC", lambda: IT.mmse_pic_detect(y, H, n0, "16qam", np.zeros(bits.shape))),
                    ("engine MMSE-PIC", lambda: E.mmse_pic_detect(y, H, n0, "16qam", np.zeros(bits.shape)))):
        f()
        t0 = time.time()
        f()
        out[name] = time.time() - t0
    print("speed (20,000 vectors, 16 x 4, CPU)", out)
    LOG["speed"] = {"vectors": 20000, "seconds": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="ep,pic,ml,interp,idd,speed")
    ap.add_argument("--blocks", type=int, default=640)
    ap.add_argument("--kbest", action="store_true", help="add K-best (64 paths) to the IDD step (slow)")
    ap.add_argument("--ebno", default="-8,-7,-6,-5", help="Eb/N0 points of the IDD step (dB)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    import sionna
    LOG["sionna_version"] = sionna.__version__
    for s in a.steps.split(","):
        if s == "idd":
            step_idd(a.blocks, tuple(float(e) for e in a.ebno.split(",")), kbest=a.kbest)
        else:
            globals()["step_" + s]()
        if a.out:                                   # save after every step
            old = {}
            try:
                old = json.load(open(a.out))
            except (OSError, ValueError):
                pass
            old.update(LOG)
            json.dump(old, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
