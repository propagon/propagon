"""Train superimposed pilots with a learned power map and a neural receiver, and compare them
with classical receivers (Link 3.3).

    PYTHONPATH=. python tools/train_superimposed.py --steps 3000 --out docs/link-superimposed.json
    PYTHONPATH=. python tools/train_superimposed.py --load weights.pt --out docs/link-superimposed.json

Setup: 6 PRB at 30 kHz (72 subcarriers x 14 symbols), QPSK, 2 receive antennas, TR 38.901
TDL-C 300 ns at 4 GHz, speeds drawn from 0 to 150 km/h in training.  The evaluation compares,
on the same channels and noise, at 30 and 120 km/h:

* neural receiver with the learned superimposed pilots (every resource element carries data);
* the classical superimposed-pilot receiver (:func:`propagon.link.pilots.superimposed_receive`,
  3 rounds) with the same pilots and power map averaged to one value;
* two pilot symbols (2 and 11, all subcarriers) with LMMSE interpolation and MRC, and the same
  with perfect channel knowledge.

The figure of merit is the achievable rate per resource element, ``q * R_BMD * (data share)``,
because pilot symbols take resource elements from the data while superimposed pilots take
energy; the uncoded bit error rate is reported too.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from propagon.link import iterative as IT, pilots as P
from propagon.link.modulation import modulate
from propagon.link.engine.superimposed import SuperimposedSystem, train_superimposed


def bmd_np(bits, llr):
    llr = np.clip(llr, -50, 50)
    bce = np.logaddexp(0, -llr) * (1 - bits) + np.logaddexp(0, llr) * bits
    return float(1 - bce.mean() / np.log(2))


def evaluate(system, speeds=(30.0, 120.0), snrs=(0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20), batch=64, reps=4, seed=7):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    K, S, q = system.n_sc, system.n_sym, system.q
    xp = system.pilots.pilots.numpy().astype(complex)
    alpha = system.pilots.alpha.detach().numpy().astype(float)
    a_mean = float(alpha.mean())
    Ts = 1 / 30e3 * (1 + 144 / 2048)
    Rf = P.tdl_frequency_covariance("C", 300e-9, 30e3, K)
    pts = IT.points("qpsk")[0]
    pp = P.PilotPattern(K, S, [np.arange(K)], [np.array([2, 11])], [xp[:, [2, 11]].T])
    dm = pp.data_mask()
    out = {}
    for v in speeds:
        system.set_speed(v)
        Rt = P.time_covariance(v / 3.6 * system.fc / 299792458.0, Ts, S)
        rows = {k: {"rate": [], "ber": []} for k in ("neural SIP", "classical SIP", "pilot symbols LMMSE",
                                                     "pilot symbols perfect CSI")}
        for snr in snrs:
            acc = {k: [[], []] for k in rows}
            for _ in range(reps):
                n0v = 10 ** (-snr / 10)
                with torch.no_grad():
                    eb = torch.full((batch,), snr - 10 * np.log10(q), dtype=torch.float32)   # Es/N0 = snr
                    bits, y, n0, H = system.sample(batch, eb, gen)
                    llr = system.llr(y, n0).numpy()
                b = bits.numpy()
                acc["neural SIP"][0].append(q * bmd_np(b, llr))
                acc["neural SIP"][1].append(np.mean((llr < 0) != b))
                yn = y.numpy().astype(complex)
                # the classical receiver: same pilots, flat power at the learned map's mean, same
                # channel and noise
                Hn = H.numpy().astype(complex)
                xd = modulate(b.reshape(-1), "qpsk").reshape(batch, K, S)
                w = yn - Hn * system.pilots(torch.as_tensor(xd, dtype=torch.complex64)).detach().numpy()[:, None]
                ys = Hn * P.superimpose(xd, xp, a_mean)[:, None] + w
                ls, _ = P.superimposed_receive(ys, xp, a_mean, n0v, "qpsk", Rf, Rt, n_iter=3)
                acc["classical SIP"][0].append(q * bmd_np(b, ls))
                acc["classical SIP"][1].append(np.mean((ls < 0) != b))
                x = xd.copy()
                x[:, ~dm] = xp[~dm]
                yp = Hn * x[:, None] + w
                hl, el = P.ls_estimate(yp, pp, n0v)
                for name, Hh in (("pilot symbols LMMSE",
                                  np.transpose(P.interpolate(hl, pp, "lmmse", el, freq_cov=Rf, time_cov=Rt)[..., 0], (0, 3, 2, 1))),
                                 ("pilot symbols perfect CSI", Hn)):
                    hn = np.sum(np.abs(Hh) ** 2, 1)
                    z = np.sum(np.conj(Hh) * yp, 1) / hn
                    lp = IT.logits_to_llr(-np.abs(z[..., None] - pts) ** 2 / (n0v / hn)[..., None], "qpsk", "exact")
                    acc[name][0].append(q * bmd_np(b[:, dm], lp[:, dm]) * dm.mean())
                    acc[name][1].append(np.mean(((lp < 0) != b)[:, dm]))
            for k in rows:
                rows[k]["rate"].append(round(float(np.mean(acc[k][0])), 4))
                rows[k]["ber"].append(float(np.mean(acc[k][1])))
            print(v, snr, {k: (rows[k]["rate"][-1], rows[k]["ber"][-1]) for k in rows}, flush=True)
        out[f"{int(v)} km/h"] = rows
    return {"snr_db": list(snrs), "speeds": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--load", default=None)
    ap.add_argument("--save", default=None)
    ap.add_argument("--history", default=None, help="JSON training history to include (with --load)")
    ap.add_argument("--out", default="docs/link-superimposed.json")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    s = SuperimposedSystem()
    hist, secs = [], None
    if a.load:
        s.load_state_dict(torch.load(a.load))
        if a.history:
            hist = json.load(open(a.history))
    else:
        t0 = time.time()
        hist = train_superimposed(s, steps=a.steps, batch=a.batch, speeds_kmh=(0, 150), log_every=50,
                                  callback=lambda k, r: print(k, round(r, 4), flush=True))
        secs = time.time() - t0
        if a.save:
            torch.save(s.state_dict(), a.save)
    res = evaluate(s)
    alpha = s.pilots.alpha.detach().numpy()
    res.update({"setup": "6 PRB x 14 symbols, 30 kHz, QPSK, 2 rx, TDL-C 300 ns at 4 GHz; trained at 0-150 km/h, "
                         "Eb/N0 0-12 dB",
                "history": hist, "train_seconds": secs, "steps": a.steps if not a.load else None,
                "alpha_mean": float(alpha.mean()), "alpha_min": float(alpha.min()), "alpha_max": float(alpha.max()),
                "alpha_map": np.round(alpha, 4).tolist(),
                "parameters": int(sum(p.numel() for p in s.receiver.parameters()))})
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
