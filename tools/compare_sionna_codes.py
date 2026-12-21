"""Compare the Link 3.2 codes of Propagon Link with Sionna PHY.

Convolutional (encoder, Viterbi, BCJR), turbo, linear codes with OSD, BP for any parity-check
matrix, polar BP and analytic EXIT curves.  Run in an environment with both packages:

    python -m venv --system-site-packages /tmp/sv
    git clone --depth 1 https://github.com/NVlabs/sionna /tmp/sionna
    /tmp/sv/bin/pip install --no-deps /tmp/sionna && /tmp/sv/bin/pip install scipy h5py matplotlib importlib-resources
    PYTHONPATH=. /tmp/sv/bin/python tools/compare_sionna_codes.py [all|conv|turbo|osd|bp|polar-bp|exit|speed] [--out FILE]

Only public APIs of both libraries are called; no Sionna code is copied.  Sionna's LLRs are
``ln P(1)/P(0)`` and Propagon's ``ln P(0)/P(1)``, so signs are flipped at the interface.
Both decoders always see the same noisy LLRs.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from propagon.link import bp as NB
from propagon.link import conv as NC
from propagon.link import engine as E
from propagon.link import exitchart as NX
from propagon.link import linear as NL
from propagon.link import polar as NP
from propagon.link import turbo as NT

torch.set_num_threads(4)
F64 = torch.float64


def _bpsk_llr(c, ebno_db, rate, rng):
    """Channel LLRs (ln P0/P1) of BPSK on AWGN at Eb/N0."""
    sig2 = 1.0 / (2.0 * rate * 10 ** (ebno_db / 10.0))
    y = (1.0 - 2.0 * c) + rng.normal(0.0, np.sqrt(sig2), c.shape)
    return 2.0 * y / sig2


def _bin(g, K):
    return format(int(g, 8), f"0{K}b")


def _t(x):
    return torch.tensor(np.asarray(x), dtype=F64)


def conv():
    from sionna.phy.fec.conv import BCJRDecoder, ConvEncoder, ViterbiDecoder
    rng = np.random.default_rng(0)
    rows = []
    for gen, rsc, term in ((("7", "5"), False, False), (("171", "133"), False, True),
                           (("13", "15"), True, True), (("37", "33", "25"), False, True),
                           (("247", "371"), False, True)):
        code = NC.conv_code(gen=gen, rsc=rsc)
        tt = "zero" if term else "none"
        enc = ConvEncoder(gen_poly=tuple(_bin(g, code.K) for g in gen), rsc=rsc, terminate=term, precision="double")
        k = 500
        u = rng.integers(0, 2, (200, k))
        cs = enc(_t(u)).numpy()
        co = NC.conv_encode(u, code, tt)
        row = {"code": "/".join(gen), "rsc": rsc, "terminated": term, "codeword_bits_differ": int((cs != co).sum())}
        L = _bpsk_llr(co, 2.0, code.rate, rng)
        vit = ViterbiDecoder(encoder=enc, precision="double")(_t(-L)).numpy()
        vo = NC.viterbi_decode(L, code, tt)
        row["viterbi_decisions_differ"] = int((vit != vo).sum())
        row["viterbi_ber"] = [float((vit != u).mean()), float((vo != u).mean())]
        for alg in ("map", "maxlog"):
            bs = -BCJRDecoder(encoder=enc, hard_out=False, algorithm=alg, precision="double")(_t(-L)).numpy()
            bo = NC.bcjr_decode(L, code, tt, algorithm=alg)
            row[f"bcjr_{alg}_llr_max_diff"] = float(np.abs(bs - bo).max())
            row[f"bcjr_{alg}_ber"] = [float(((bs < 0) != u).mean()), float(((bo < 0) != u).mean())]
        rows.append(row)
    return rows


def turbo():
    from sionna.phy.fec.turbo import TurboDecoder, TurboEncoder
    rng = np.random.default_rng(1)
    out = {"codewords": []}
    for K in (40, 512, 1024, 6144):
        enc = TurboEncoder(constraint_length=4, rate=1 / 3, terminate=True, precision="double")
        u = rng.integers(0, 2, (8, K))
        out["codewords"].append({"k": K, "bits_differ": int((enc(_t(u)).numpy() != NT.turbo_encode(u, NT.turbo_code(K))).sum())})
    K = 1024
    code = NT.turbo_code(K)
    enc = TurboEncoder(constraint_length=4, rate=1 / 3, terminate=True, precision="double")
    curve = []
    for ebno in (0.0, 0.25, 0.5, 0.75, 1.0):
        n_blk = 600
        u = rng.integers(0, 2, (n_blk, K))
        L = _bpsk_llr(NT.turbo_encode(u, code), ebno, code.rate, rng)
        row = {"ebno_db": ebno}
        for alg in ("map", "maxlog"):
            dec = TurboDecoder(encoder=enc, num_iter=6, algorithm=alg, hard_out=False, precision="double")
            s = -dec(_t(-L)).numpy()
            o = NT.turbo_decode(L, code, 6, algorithm=alg, hard_out=False)
            row[f"{alg}_bler"] = [float(((s < 0) != u).any(1).mean()), float(((o < 0) != u).any(1).mean())]
            row[f"{alg}_ber"] = [float(((s < 0) != u).mean()), float(((o < 0) != u).mean())]
            row[f"{alg}_decisions_differ"] = int(((s < 0) != (o < 0)).sum())
            row[f"{alg}_llr_median_abs_diff"] = float(np.median(np.abs(s - o)))
        curve.append(row)
        print(row, flush=True)
    out["k1024_rate1/3_6it"] = curve
    return out


def osd():
    from sionna.phy.fec.linear import OSDecoder
    rng = np.random.default_rng(2)
    out = []
    for code, ebnos in ((NL.bch_code(6, 3), (3.0, 4.0, 5.0)), (NL.golay_code(True), (2.0, 3.0, 4.0))):
        for order in (1, 2, 3):
            dec = OSDecoder(enc_mat=code.G.astype(np.float64), t=order, precision="double")
            for ebno in ebnos:
                u = rng.integers(0, 2, (300, code.k))
                c = NL.linear_encode(u, code)
                L = _bpsk_llr(c, ebno, code.rate, rng)
                s = dec(_t(-L)).numpy()
                o = NL.osd_decode(L, code, order, return_codeword=True)
                row = {"code": code.name, "order": order, "ebno_db": ebno,
                       "bler": [float((s != c).any(1).mean()), float((o != c).any(1).mean())],
                       "codewords_differ": int((s != o).any(1).sum())}
                if code.k <= 16:
                    row["ml_bler"] = float((NL.ml_decode(L, code, True) != c).any(1).mean())
                out.append(row)
    return out


def bp():
    from sionna.phy.fec.ldpc import LDPCBPDecoder
    rng = np.random.default_rng(3)
    old = NB.LLR_MAX
    NB.LLR_MAX = 20.0                                   # Sionna's default message clipping
    out = []
    try:
        for name, H, ebnos in (("(3,6)-regular LDPC n=1008", NL.regular_ldpc(1008, 3, 6, seed=1), (1.5, 2.0, 2.5)),
                               ("BCH (63,45)", NL.bch_code(6, 3).H, (3.0, 4.0, 5.0))):
            code = NL.linear_code(H=H)
            for ours, theirs in (("bp-phi", "boxplus-phi"), ("bp", "boxplus"), ("ms", "minsum"), ("oms", "offset-minsum")):
                dec = LDPCBPDecoder(H.astype(np.float64), cn_update=theirs, num_iter=20, hard_out=False, llr_max=20.0,
                                    precision="double")
                for ebno in ebnos:
                    u = rng.integers(0, 2, (300, code.k))
                    c = NL.linear_encode(u, code)
                    L = _bpsk_llr(c, ebno, code.rate, rng)
                    s = -dec(_t(-L)).numpy()
                    r = NB.bp_decode(L, H, 20, rule=ours, early_stop=False)
                    out.append({"code": name, "rule": ours, "ebno_db": ebno,
                                "bler": [float(((s < 0) != c).any(1).mean()), float((r.bits != c).any(1).mean())],
                                "decisions_differ": int(((s < 0) != r.bits).sum()),
                                "llr_max_diff": float(np.abs(s - r.llr).max())})
    finally:
        NB.LLR_MAX = old
    return out


def polar_bp():
    from sionna.phy.fec.polar import PolarBPDecoder
    rng = np.random.default_rng(4)
    out = []
    for K, N in ((32, 64), (64, 128), (256, 512)):
        fr = NP.polar_frozen(K, N)
        dec = PolarBPDecoder(np.flatnonzero(fr), N, num_iter=20, hard_out=False, precision="double")
        for ebno in (2.0, 3.0, 4.0):
            u = np.zeros((400, N), np.int8)
            info = rng.integers(0, 2, (400, K))
            u[:, ~fr] = info
            x = NP._transform(u)
            L = _bpsk_llr(x, ebno, K / N, rng)
            s = -dec(_t(-L)).numpy()
            o = NP.polar_bp_decode(L, fr, 20, early_stop=False, hard_out=False)
            out.append({"k": K, "n": N, "ebno_db": ebno,
                        "bler": [float(((s < 0) != info).any(1).mean()), float(((o < 0) != info).any(1).mean())],
                        "decisions_differ": int(((s < 0) != (o < 0)).sum()),
                        "llr_median_abs_diff": float(np.median(np.abs(s - o)))})
    return out


def exit_curves():
    from sionna.phy.fec.plotting import get_exit_analytic
    out = []
    for name, H in (("(3,6)-regular n=1008", NL.regular_ldpc(1008, 3, 6, seed=1)),
                    ("(4,8)-regular n=2000", NL.regular_ldpc(2000, 4, 8, seed=2))):
        for ebno in (0.8, 1.2, 2.0):
            ia, ev, ec = get_exit_analytic(H, ebno)
            ia, ev, ec = np.asarray(ia), np.asarray(ev), np.asarray(ec)
            ia2, ev2, ec2 = NX.ldpc_exit_curves(H, ebno, n_points=ia.size)
            ev2i = np.interp(ia, ia2, ev2)
            ec2i = np.interp(ia, ia2, ec2)
            out.append({"code": name, "ebno_db": ebno, "vn_max_diff": float(np.abs(ev - ev2i).max()),
                        "cn_max_diff": float(np.abs(ec - ec2i).max())})
    return out


def speed():
    from sionna.phy.fec.ldpc import LDPCBPDecoder
    from sionna.phy.fec.turbo import TurboDecoder, TurboEncoder
    rng = np.random.default_rng(5)

    def best(f, n=2):
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t)
        return min(ts)

    out = {}
    K, B = 6144, 32
    code = NT.turbo_code(K)
    u = rng.integers(0, 2, (B, K))
    L = _bpsk_llr(NT.turbo_encode(u, code), 0.5, code.rate, rng)
    dec = TurboDecoder(encoder=TurboEncoder(constraint_length=4, rate=1 / 3, terminate=True), num_iter=6)
    Ls = torch.tensor(-L, dtype=torch.float32)
    Le = torch.tensor(L, dtype=torch.float32)
    out["turbo_k6144_b32_6it_s"] = {
        "sionna": best(lambda: dec(Ls)),
        "propagon_numpy": best(lambda: NT.turbo_decode(L, code, 6)),
        "propagon_engine": best(lambda: E.turbo_decode(Le, code, 6)),
    }
    H = NL.regular_ldpc(1008, 3, 6, seed=1)
    code_l = NL.linear_code(H=H)
    c = NL.linear_encode(rng.integers(0, 2, (256, code_l.k)), code_l)
    L = _bpsk_llr(c, 2.0, code_l.rate, rng)
    dl = LDPCBPDecoder(H.astype(np.float32), num_iter=20)
    out["bp_n1008_b256_20it_s"] = {
        "sionna": best(lambda: dl(torch.tensor(-L, dtype=torch.float32))),
        "propagon_numpy": best(lambda: NB.bp_decode(L, H, 20, rule="bp-phi", early_stop=False)),
        "propagon_engine": best(lambda: E.bp_decode(torch.tensor(L, dtype=torch.float32), H, 20, rule="bp-phi",
                                                    early_stop=False)),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="all")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import sionna
    out = {"sionna_version": sionna.__version__, "torch": torch.__version__}
    steps = {"conv": conv, "turbo": turbo, "osd": osd, "bp": bp, "polar-bp": polar_bp, "exit": exit_curves,
             "speed": speed}
    for name, fn in steps.items():
        if a.what in ("all", name):
            t = time.time()
            out[name] = fn()
            print(name, json.dumps(out[name], indent=1), f"({time.time() - t:.1f} s)", flush=True)
    if a.out:
        try:
            with open(a.out) as f:
                old = json.load(f)
        except (OSError, ValueError):
            old = {}
        old.update(out)
        with open(a.out, "w") as f:
            json.dump(old, f, indent=1)


if __name__ == "__main__":
    main()
