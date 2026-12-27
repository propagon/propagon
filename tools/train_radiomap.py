"""Train the bundled neural radio map (propagon/data/neural_radiomap.json).

    python tools/train_radiomap.py --maps 1280 --epochs 60 --workers 4

Step 1 ray-traces ``--maps`` generated cities (about 1.2 s per map per worker,
so ~25 min for 1,280 maps on 4 cores; cached in --cache). Step 2 trains the
network with PyTorch on the CPU (about 20 s per pass over 1,240 maps) and
keeps the last 40 maps for validation. Step 3 evaluates on 10 unseen cities.
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np

from propagon.ai import radiomap as R


def main():
    warnings.simplefilter("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="radiomap_training.npz")
    ap.add_argument("--out", default=str(R.DATA / "neural_radiomap.json"))
    a = ap.parse_args()

    t0 = time.time()
    if Path(a.cache).exists():
        d = np.load(a.cache)
        F, E = d["F"], d["E"]
    else:
        F, E, T = R.radio_map_training_data(a.maps, seed=0, workers=a.workers)
        np.savez_compressed(a.cache, F=F, E=E, T=T)
    print(f"{len(F)} maps ready after {time.time() - t0:.0f} s")
    n_val = min(40, len(F) // 10)
    tr, va = slice(0, len(F) - n_val), slice(len(F) - n_val, None)
    t1 = time.time()
    net, hist = R.train_network(F[tr], E[tr], net=R.build_network(channels=a.channels), epochs=a.epochs,
                                val=(F[va], E[va]), log=print)
    model = R.NeuralRadioMap(net, info=dict(n_maps=len(F) - n_val, epochs=a.epochs, channels=a.channels,
                                            size_m=256, cell_m=4, fc_ghz=3.5, rx_height_m=1.5,
                                            tracer="RayTracer(max_depth=2, diffraction=True)",
                                            train_seconds=round(time.time() - t1)))
    r = R.evaluate(model, n_maps=10)
    model.info["evaluation"] = {k: round(v, 3) for k, v in r.items()}
    model.save(a.out)
    print("saved", a.out, model.info["evaluation"])


if __name__ == "__main__":              # the traces run in new processes, which read this file again
    main()
