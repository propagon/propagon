"""Train the neural receivers that ship with Propagon Link (propagon/link/data/neural_rx_*.json).

Each receiver detects one layer on two receive antennas for one modulation (two stages, LMMSE
channel estimates among the inputs, 32 feature maps).  Training slots:
6 PRBs at 30 kHz, 4 GHz, TDL-B and TDL-C (TR 38.901 7.7.2) with RMS delay spreads 30-300 ns
(log-uniform), speeds 0-500 km/h, SNR uniform over a range that covers the modulation's
operating points, DM-RS type A at symbol 2 with no or one additional position.  After
training the receiver is scored against perfect-CSI, LMMSE and LS receivers on TDL-A, a model
it never saw (``info["validation"]``), and the training history is kept (``info["history"]``).

Run (four cores, about 35 minutes per receiver):
    OPENBLAS_NUM_THREADS=1 python tools/train_neural_receiver.py --scheme 16qam
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # the training threads share the cores
os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import propagon.link as L
from propagon.link import neural as N

SNR = {"qpsk": (-4.0, 16.0), "16qam": (-2.0, 22.0), "64qam": (2.0, 28.0)}
CHECK_SNR = {"qpsk": (0, 8), "16qam": (5, 15), "64qam": (10, 20)}


def validate(rx, n=32):
    rows = []
    for add in (0, 1):
        pd = L.SharedChannel(dmrs=L.DMRSConfig(additional_position=add))
        for v in (30, 120, 500):
            for snr in CHECK_SNR[rx.scheme]:
                r = N.evaluate_receivers(rx, pdsch=pd, n=n, model="A", delay_spread=100e-9, speed=v / 3.6,
                                         snr_db=snr, rng=[add, v, snr])
                rows.append({"dmrs_additional": add, "speed_kmh": v, "snr_db": snr,
                             **{k: round(x["bmd_rate"], 4) for k, x in r.items()}})
                print(f"  TDL-A, DM-RS +{add}, {v:3d} km/h, {snr:2d} dB: " +
                      "  ".join(f"{k} {x['bmd_rate']:.3f}" for k, x in r.items()), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scheme", default="16qam", help="qpsk, 16qam, 64qam or all")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--stages", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "propagon", "link", "data"))
    a = ap.parse_args()
    schemes = N.PRETRAINED if a.scheme == "all" else (a.scheme,)
    for scheme in schemes:
        rx = N.NeuralReceiver(n_rx=2, scheme=scheme, channels=a.channels, stages=a.stages, rng=a.seed)
        print(f"{rx}: training {a.steps} steps of {a.batch} slots", flush=True)
        hist = []

        def cb(step, r, hist=hist):
            hist.append([step, round(r["loss"], 5)])
            print(f"  step {step:5d}  loss {r['loss']:.4f}  BMD rate {r['bmd_rate']:.4f}  {r['seconds']:.0f} s",
                  flush=True)
        t0 = time.time()
        N.train_receiver(rx, steps=a.steps, batch=a.batch, lr=a.lr, snr_db=SNR[scheme], workers=a.workers,
                         rng=a.seed, callback=cb, log_every=max(10, a.steps // 100))
        rx.info["history"] = {"step": [h[0] for h in hist], "loss": [h[1] for h in hist],
                              "bmd_rate": [round(1 - h[1] / math.log(2), 5) for h in hist]}
        print(f"trained in {time.time() - t0:.0f} s; validation on TDL-A 100 ns:", flush=True)
        rx.info["validation"] = validate(rx)
        rx.info["tool"] = "tools/train_neural_receiver.py"
        path = os.path.join(a.out, f"neural_rx_{scheme}.json")
        rx.save(path, precision="float16")
        print(f"wrote {os.path.normpath(path)} ({os.path.getsize(path) / 1e3:.0f} kB)", flush=True)
        with open(path) as fh:
            json.load(fh)                       # the file reads back


if __name__ == "__main__":
    main()
