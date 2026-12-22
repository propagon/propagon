"""Train the bundled CSI compression and prediction models (propagon/data/csi_models.json).

    python tools/train_csi.py --workers 4

Data: :func:`propagon.ai.csi_dataset` with the TR 38.843 Table 6.2.1-1 assumptions
(UMa, 2 GHz, 32 ports, 4 UE antennas, 10 MHz, 4-PRB subbands). Compression: 56,000
UEs to train, 2,000 others to test (~3 min to generate on 4 cores). Prediction: 200
UEs at each of 10, 30 and 60 km/h with CSI every 5 ms, 4 observed snapshots, one
predicted 5 ms ahead. Training on the CPU takes about 10 minutes. The results and the
company comparison are stored in the file's ``info``.
"""
import argparse
import json
import os
import time
import warnings
from multiprocessing import get_context

import numpy as np

warnings.simplefilter("ignore")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _comp(seed):
    from propagon import ai
    from propagon.ai import csi as C
    return C.layer1(ai.csi_dataset(1000, seed=seed)).astype(np.complex64)


def _pred(args):
    seed, speed, n = args
    from propagon import ai
    from propagon.ai import csi as C
    P, F = C.prediction_windows(ai.csi_dataset(n, purpose="prediction", speed_kmh=speed, seed=seed))
    return P.astype(np.complex64), F.astype(np.complex64)


def main():
    from propagon.ai import csi as C
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", default=str(C.DATA / "csi_models.json"))
    a = ap.parse_args()
    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as pool:
        W = np.concatenate(pool.map(_comp, range(100, 158))).astype(complex)
        speeds = (10.0, 30.0, 60.0)
        pr = pool.map(_pred, [(1000 + 10 * i + k, sp, 50) for k, sp in enumerate(speeds) for i in range(4)])   # speed-major
        pt = pool.map(_pred, [(5000 + k, sp, 100) for k, sp in enumerate(speeds)])
    print(f"data {time.time() - t0:.0f} s", flush=True)
    w_tr, w_te = W[:56000], W[56000:]
    comps, info = {}, dict(source="tools/train_csi.py", dataset="csi_dataset TR 38.843 Table 6.2.1-1, UMa 2 GHz")
    # (range, beams L, delay bases M, latents): fewer bases pay off at small payloads.
    # Basis bits (with their order) 22, 37 and 44; + 2 bits per latent: 80, 129, 234.
    for k, L, M, nz in (("X", 2, 3, 29), ("Y", 4, 5, 46), ("Z", 4, 7, 95)):
        t = time.time()
        m = C.train_compressor(w_tr, n_latent=nz, bits=2, L=L, M=M, epochs=a.epochs, w_val=w_te[:1000], log=print)
        m.info.update(range=k, train_seconds=round(time.time() - t))
        comps[k] = m
        print(k, m.payload, "bits", flush=True)
    P = np.concatenate([p for p, _ in pr]).astype(complex)
    F = np.concatenate([f for _, f in pr]).astype(complex)
    n_per = len(pr) // len(speeds)
    wien = {sp: C.fit_wiener(np.concatenate([p for p, _ in pr[k * n_per:(k + 1) * n_per]]).astype(complex),
                             np.concatenate([f for _, f in pr[k * n_per:(k + 1) * n_per]]).astype(complex))
            for k, sp in enumerate(speeds)}
    t = time.time()
    pred = C.train_predictor(P, F, epochs=8, log=print)
    pred.info.update(train_seconds=round(time.time() - t), speeds_kmh=list(speeds), period_ms=5, n_obs=4,
                     wiener={str(sp): [[float(z.real), float(z.imag)] for z in c] for sp, c in wien.items()})
    ev_c = C.evaluate_compression(w_te, comps)
    ev_p = {sp: C.evaluate_prediction(p.astype(complex), f.astype(complex), pred, wien[sp])
            for sp, (p, f) in zip(speeds, pt)}
    info.update(compression=ev_c, prediction={str(k): v for k, v in ev_p.items()},
                comparison=C.compare_38843(ev_c, ev_p))
    out = dict(kind="propagon.csi_models", info=info, compressors={k: m.to_dict() for k, m in comps.items()},
               predictor=pred.to_dict())
    with open(a.out, "w") as fh:
        json.dump(out, fh)
    print(json.dumps(info["comparison"], indent=1, default=float)[:4000])
    print(f"saved {a.out} after {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
