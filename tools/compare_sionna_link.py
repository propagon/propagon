"""Compare the PyTorch engine of Propagon Link (Link 3.1) with Sionna PHY.

Run in an environment with both packages (Sionna 2.x is PyTorch based):

    python -m venv --system-site-packages /tmp/sv
    git clone --depth 1 https://github.com/NVlabs/sionna /tmp/sionna
    /tmp/sv/bin/pip install --no-deps /tmp/sionna && /tmp/sv/bin/pip install scipy h5py matplotlib importlib-resources
    PYTHONPATH=. /tmp/sv/bin/python tools/compare_sionna_link.py [all|mapping|ldpc-encode|ldpc-bler|speed] [--out FILE]

Only public APIs of both libraries are called; no Sionna code is copied. Sionna's LLRs are
``ln P(1)/P(0)`` and Propagon's ``ln P(0)/P(1)``, so signs are flipped at the interface.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import propagon.link as L
from propagon.link import engine as E
from propagon.link import ldpc as NL

torch.set_num_threads(4)


def mapping():
    from sionna.phy.mapping import Constellation, Demapper, Mapper
    rng = np.random.default_rng(0)
    out = {}
    for q, name in ((2, "qpsk"), (4, "16qam"), (6, "64qam"), (8, "256qam"), (10, "1024qam")):
        b = rng.integers(0, 2, (4, 120 * q)).astype(np.float32)
        con = Constellation("qam", q, precision="double")
        xs = Mapper(constellation=con, precision="double")(torch.tensor(b, dtype=torch.float64)).numpy()
        xp = E.modulate(b, name).numpy()
        y = xp + 0.2 * (rng.standard_normal(xp.shape) + 1j * rng.standard_normal(xp.shape))
        row = {"symbols_max_diff": float(np.abs(xs - xp).max())}
        for meth, ours in (("app", "exact"), ("maxlog", "maxlog")):
            ls = Demapper(meth, constellation=con, precision="double")(torch.tensor(y), torch.tensor(0.08, dtype=torch.float64)).numpy()
            lp = E.demodulate(y, name, 0.08, ours).numpy()
            row[f"llr_{meth}_max_rel_diff"] = float(np.abs(-ls - lp).max() / np.abs(lp).max())
        out[name] = row
    return out


def _codes():
    # (k, n, Qm): information bits per code block and rate-matched length (single code block)
    return [(100, 300, 2), (500, 1000, 4), (1000, 1500, 2), (3840, 7680, 6), (8448, 12672, 4), (2000, 10000, 2)]


def _ours_encode(c, k, n, qm, bg):
    seg = NL.ldpc_segmentation(k, bg)
    Z, K, nf = seg["Z"], seg["K"], seg["n_filler"]
    cf = np.concatenate([c, np.zeros((c.shape[0], nf), np.int8)], axis=1)
    d = E.ldpc_encode(cf, bg, Z)
    return E.ldpc_rate_match(d, n, 0, qm, bg, Z, nf).numpy(), seg


def ldpc_encode():
    from sionna.phy.fec.ldpc import LDPC5GEncoder
    rng = np.random.default_rng(1)
    out = []
    for k, n, qm in _codes():
        enc = LDPC5GEncoder(k, n, num_bits_per_symbol=qm)
        bg = 1 if enc._bg == "bg1" else 2
        c = rng.integers(0, 2, (16, k)).astype(np.int8)
        cs = enc(torch.tensor(c, dtype=torch.float32)).numpy().astype(np.int8)
        cp, seg = _ours_encode(c, k, n, qm, bg)
        out.append({"k": k, "n": n, "qm": qm, "bg": bg, "Z_sionna": int(enc._z), "Z_propagon": seg["Z"],
                    "bit_exact": bool(np.array_equal(cs, cp)), "differing_bits": int((cs != cp).sum())})
    return out


def ldpc_bler(n_blocks=2000):
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
    rng = np.random.default_rng(2)
    out = []
    for k, n, snrs in ((500, 1000, (1.0, 1.5, 2.0, 2.5)), (1000, 1500, (2.0, 2.5, 3.0, 3.5)),
                       (3840, 7680, (0.75, 1.0, 1.25, 1.5))):
        enc = LDPC5GEncoder(k, n)
        bg = 1 if enc._bg == "bg1" else 2
        dec_s = LDPC5GDecoder(enc, num_iter=20, hard_out=True, return_infobits=True)
        seg = NL.ldpc_segmentation(k, bg)
        row = {"k": k, "n": n, "bg": bg, "ebno_db": list(snrs), "sionna_flooding": [], "propagon_flooding": [],
               "propagon_layered": []}
        c = rng.integers(0, 2, (n_blocks, k)).astype(np.int8)
        x, _ = _ours_encode(c, k, n, 1, bg)
        for eb in snrs:
            esn0 = eb + 10 * np.log10(k / n)                   # BPSK: Es/N0 = Eb/N0 + 10 log10(R)
            sigma2 = 10 ** (-esn0 / 10) / 2                     # real noise variance (BPSK on the real axis)
            y = (1 - 2.0 * x) + np.sqrt(sigma2) * rng.standard_normal(x.shape)
            llr = 2 * y / sigma2                                # ln P(0)/P(1)
            us = dec_s(torch.tensor(-llr, dtype=torch.float32)).numpy().astype(np.int8)
            row["sionna_flooding"].append(float(np.mean(np.any(us != c, axis=1))))
            for sch in ("flooding", "layered"):
                soft = E.ldpc_rate_recover(torch.tensor(llr, dtype=torch.float32), 0, 1, bg, seg["Z"], seg["n_filler"])
                r = E.ldpc_decode(soft, bg, seg["Z"], seg["n_filler"], max_iter=20, schedule=sch, early_stop=True)
                row[f"propagon_{sch}"].append(float(np.mean(np.any(r.bits.numpy()[:, :k] != c, axis=1))))
        out.append(row)
    return out


def speed(batches=(16, 64, 256), reps=2):
    """Decoding time of k = 8448, n = 12672 (20 iterations, no early stop) against the batch size."""
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
    rng = np.random.default_rng(3)
    k, n = 8448, 12672
    enc = LDPC5GEncoder(k, n)
    bg = 1 if enc._bg == "bg1" else 2
    seg = NL.ldpc_segmentation(k, bg)
    dec_s = LDPC5GDecoder(enc, num_iter=20, hard_out=True)
    res = {"k": k, "n": n, "iterations": 20, "device": "cpu (4 threads, float32)", "batches": list(batches),
           "sionna_decode_s": [], "propagon_flooding_decode_s": [], "propagon_layered_decode_s": [],
           "propagon_numpy_layered_decode_s": [], "sionna_encode_s": [], "propagon_encode_s": []}

    def best(f):
        f()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            f()
            ts.append(time.perf_counter() - t)
        return min(ts)

    for nb in batches:
        c = rng.integers(0, 2, (nb, k)).astype(np.int8)
        x, _ = _ours_encode(c, k, n, 1, bg)
        llr = torch.tensor((1 - 2.0 * x) * 2.5 + rng.standard_normal(x.shape) * 2.0, dtype=torch.float32)
        res["sionna_decode_s"].append(best(lambda: dec_s(-llr)))
        soft = E.ldpc_rate_recover(llr, 0, 1, bg, seg["Z"], seg["n_filler"])
        for sch in ("flooding", "layered"):
            res[f"propagon_{sch}_decode_s"].append(best(lambda: E.ldpc_decode(
                soft, bg, seg["Z"], seg["n_filler"], 20, early_stop=False, schedule=sch)))
        res["propagon_numpy_layered_decode_s"].append(best(lambda: L.ldpc_decode(
            soft.double().numpy(), bg, seg["Z"], seg["n_filler"], 20, early_stop=False)))
        ct = torch.tensor(c, dtype=torch.float32)
        res["sionna_encode_s"].append(best(lambda: enc(ct)))
        res["propagon_encode_s"].append(best(lambda: _ours_encode(c, k, n, 1, bg)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="all")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import sionna
    out = {"sionna_version": sionna.__version__, "torch": torch.__version__}
    steps = {"mapping": mapping, "ldpc-encode": ldpc_encode, "ldpc-bler": ldpc_bler, "speed": speed}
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
