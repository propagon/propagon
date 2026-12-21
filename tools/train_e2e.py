"""Link 3.4 results with the PyTorch engine: learned constellations (geometric and probabilistic
shaping, training without a channel model) and learned digital back-propagation on a fibre link.

    python tools/train_e2e.py --out docs/link-e2e.json        # about ten minutes on four CPU threads

Writes the learned points and probabilities, BMD rates (exact, by quadrature) against QAM and the
AWGN capacity, training histories, and the effective SNR of each fibre receiver over launch power.
"""
import argparse
import json
import time

import numpy as np
import torch

from propagon.link import optical as O, pulse as P
from propagon.link.constellations import Constellation, awgn_bmd_rate, awgn_information
from propagon.link.engine import e2e as E, optical as EO


def pts(c):
    p = c.points if isinstance(c, Constellation) else c.points.detach().numpy()
    return [[round(float(v.real), 5), round(float(v.imag), 5)] for v in p]


def geometric(out):
    res = []
    for q, ref, snrs in ((3, Constellation.psk(3), (4.0, 8.0, 12.0)), (4, Constellation.qam(4), (6.0, 10.0, 14.0)),
                         (6, Constellation.qam(6), (12.0, 16.0))):
        for snr in snrs:
            t0 = time.time()
            c = E.Constellation(ref, center=True)
            hist = E.train_geometric(c, snr, steps=800, lr=1e-2, n=128, log_every=40)
            nc = c.numpy()
            res.append({"q": q, "snr_db": snr, "points": pts(c), "init": pts(ref), "history": hist,
                        "bmd": awgn_bmd_rate(nc, snr), "bmd_ref": awgn_bmd_rate(ref, snr),
                        "mi": awgn_information(nc, snr), "mi_ref": awgn_information(ref, snr),
                        "capacity": float(np.log2(1 + 10 ** (snr / 10))), "seconds": time.time() - t0,
                        "ref": "8-PSK" if q == 3 else f"{1 << q}-QAM"})
            print("geometric", q, snr, round(res[-1]["bmd_ref"], 4), "->", round(res[-1]["bmd"], 4))
    # from a random start: what the optimiser finds on its own
    torch.manual_seed(1)
    c = E.Constellation(4, center=True)
    hist = E.train_geometric(c, 10.0, steps=3000, lr=2e-2, n=128, log_every=100)
    res.append({"q": 4, "snr_db": 10.0, "points": pts(c), "init": None, "history": hist, "random_start": True,
                "bmd": awgn_bmd_rate(c.numpy(), 10.0), "bmd_ref": awgn_bmd_rate(Constellation.qam(4), 10.0),
                "mi": awgn_information(c.numpy(), 10.0), "mi_ref": awgn_information(Constellation.qam(4), 10.0),
                "capacity": float(np.log2(11)), "ref": "16-QAM"})
    print("geometric random", res[-1]["bmd_ref"], "->", res[-1]["bmd"])
    out["geometric"] = res


def probabilistic(out):
    res = []
    for snr in (6.0, 9.0, 12.0, 15.0, 18.0):
        t0 = time.time()
        c = E.Constellation("64qam", probabilistic=True)
        hist = E.train_probabilistic(c, snr, steps=500, log_every=25)
        pr = c.probs.detach().numpy()
        nc = c.numpy()
        res.append({"snr_db": snr, "probs": [round(float(v), 5) for v in pr], "points": pts(c), "history": hist,
                    "entropy": float(-(pr * np.log2(pr)).sum()), "bmd": awgn_bmd_rate(nc, snr, probs=pr),
                    "bmd_uniform": awgn_bmd_rate(Constellation.qam(6), snr), "mi": awgn_information(nc, snr, probs=pr),
                    "capacity": float(np.log2(1 + 10 ** (snr / 10))), "seconds": time.time() - t0})
        print("probabilistic", snr, round(res[-1]["bmd_uniform"], 4), "->", round(res[-1]["bmd"], 4), "cap", round(res[-1]["capacity"], 4))
    out["probabilistic"] = res


def rl(out):
    torch.manual_seed(2)
    snr = 10.0
    n0 = 10 ** (-snr / 10)
    ch = lambda x, g: x + np.sqrt(n0) * torch.randn(x.shape, dtype=x.dtype, generator=g)
    c = E.Constellation(4, center=True)
    d = E.NeuralDemapper(4, hidden=64)
    t0 = time.time()
    h_rl = E.train_rl(c, d, ch, n0, steps=3000, log_every=100)
    r_rl = awgn_bmd_rate(c.numpy(), snr)
    torch.manual_seed(2)
    c2 = E.Constellation(4, center=True)
    d2 = E.NeuralDemapper(4, hidden=64)
    h_gd = E.train_geometric(c2, snr, steps=3000, lr=5e-3, demapper=d2, n=64, log_every=100)
    out["rl"] = {"snr_db": snr, "points_rl": pts(c), "points_gradient": pts(c2), "history_rl": h_rl, "history_gradient": h_gd,
                 "bmd_rl_exact_demapper": r_rl, "bmd_gradient_exact_demapper": awgn_bmd_rate(c2.numpy(), snr),
                 "bmd_qam": awgn_bmd_rate(Constellation.qam(4), snr), "seconds": time.time() - t0}
    print("rl", r_rl, out["rl"]["bmd_gradient_exact_demapper"])


def fibre(out):
    rng = np.random.default_rng(1)
    Rs, sps = 32e9, 2
    dt = 1 / (Rs * sps)
    dtn = dt / 1e-12
    rrc = P.Filter.rrc(32, sps, 0.1)
    c = Constellation.qam(4)
    nsym, spans, L = 1024, 10, 80.0
    fib = O.SSFM(alpha=0.046, beta_2=-21.67, gamma=1.27, length=L, n_ssfm=40, sample_duration=dtn)
    amp = O.EDFA(g=np.exp(0.046 * L), f=10 ** 0.5, dt=dt)

    def tx(B, pdbm):
        s = c.points[rng.integers(0, 16, (B, nsym))]
        x = rrc(P.upsample(s, sps), "same")
        return s, x / np.sqrt(np.mean(np.abs(x) ** 2)) * np.sqrt(1e-3 * 10 ** (pdbm / 10))

    def snr(y, s, pdbm):
        z = rrc(y, "same", conjugate=True)[..., ::sps] / np.sqrt(1e-3 * 10 ** (pdbm / 10))
        a = np.sum(np.conj(s) * z) / np.sum(np.abs(s) ** 2)
        e = z / a - s
        return float(10 * np.log10(np.mean(np.abs(s) ** 2) / np.mean(np.abs(e) ** 2)))

    rows = {"cd": [], "dbp1": [], "dbp2": [], "ldbp1": [], "ldbp2": [], "dbp40": []}
    powers = [-2.0, 0.0, 2.0, 4.0, 6.0, 8.0]
    t0 = time.time()
    for pdbm in powers:
        s, x = tx(8, pdbm)
        y = O.link(x, [fib], [amp], spans, rng)
        rows["cd"].append(snr(O.cd_compensate(y, -21.67, L * spans, dtn), s, pdbm))
        for k in (1, 2):
            rows[f"dbp{k}"].append(snr(O.dbp(y, fib, spans, steps_per_span=k), s, pdbm))
        rows["dbp40"].append(snr(O.dbp(y, fib, spans, steps_per_span=40), s, pdbm))
        for k in (1, 2):
            net = EO.LearnedDBP(-21.67, 1.27, 0.046, L, spans, steps=k, sample_duration=dtn)
            opt = torch.optim.Adam(net.parameters(), lr=3e-3)
            for it in range(200):
                st, xt = tx(4, pdbm)
                yt = O.link(xt, [fib], [amp], spans, rng)
                loss = ((net(torch.as_tensor(yt)) - torch.as_tensor(xt)).abs() ** 2).mean() / (1e-3 * 10 ** (pdbm / 10))
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                rows[f"ldbp{k}"].append(snr(net(torch.as_tensor(y)).numpy(), s, pdbm))
        print("fibre", pdbm, {k: round(v[-1], 2) for k, v in rows.items()}, round(time.time() - t0))
    out["fibre"] = {"launch_dbm": powers, "snr_db": rows, "seconds": time.time() - t0,
                    "setup": "10 x 80 km SSMF (0.2 dB/km, 17 ps/(nm km), gamma 1.27 /(W km)), EDFA NF 5 dB, "
                             "32 GBd 16-QAM, RRC 0.1, 2 samples per symbol, single channel"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="geometric,probabilistic,rl,fibre")
    ap.add_argument("--out", default="docs/link-e2e.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    out = {}
    try:
        out = json.load(open(a.out))
    except (OSError, ValueError):
        pass
    for s in a.steps.split(","):
        globals()[s](out)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
