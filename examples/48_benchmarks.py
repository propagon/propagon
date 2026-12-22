"""Benchmarks for AI channel models: frozen data, one score, leaderboards.

Beam prediction in space: a phone measures 8 of the 32 beams of a base station and has to name
the best of all 32. The script loads the frozen data (downloaded once, about 1 MB), scores two
reference methods, then a method of its own, and ranks it on the leaderboard.

The same steps from the shell: ``propagon benchmark list``, ``propagon benchmark run beam-spatial knn``
and ``propagon benchmark leaderboard beam-spatial``.
"""
import numpy as np

from propagon import benchmarks as bench

# 1. The tasks ---------------------------------------------------------------
for t in bench.tasks():
    print(f"{t.name:16s} {t.primary:14s} {'higher' if t.higher else 'lower ':6s} {t.title}")

# 2. The data of one task ----------------------------------------------------
# inputs are what a method may use, targets what it must predict
train = bench.load("beam-spatial", "train")
test = bench.load("beam-spatial", "test")
print(test.summary())

# 3. Reference methods -------------------------------------------------------
for method in ("strongest-measured", "knn"):
    r = bench.score("beam-spatial", bench.run_baseline("beam-spatial", method, "test"))
    print(f"{method:20s} best beam found {r['top1']:.1f} % "
          f"[{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}], RSRP lost {r['rsrp_loss_db']:.2f} dB")

# 4. Your own method ---------------------------------------------------------
# linear regression from the 8 measured beams to all 32
x = train.inputs["rsrp_b"]
A = np.c_[np.ones(len(x)), x]
w = np.linalg.lstsq(A, train.targets["rsrp"], rcond=None)[0]


def predict(split):
    q = bench.load("beam-spatial", split).inputs["rsrp_b"]
    return {"scores": np.c_[np.ones(len(q)), q] @ w}


print({k: round(v, 2) for k, v in bench.score("beam-spatial", predict("test")).items() if isinstance(v, float)})

# 5. Enter the leaderboard ---------------------------------------------------
# an entry holds the scores on both test sets and the checksum of the predictions
mine = bench.entry("beam-spatial", "my-regression", {"test": predict("test"), "shift": predict("shift")},
                   title="My linear regression", by="Me", training_data="the benchmark's train split")
print(bench.format_table("beam-spatial", "test", extra=[mine]))
print(bench.format_table("beam-spatial", "shift", extra=[mine]))

# 6. A codec with a counted payload ------------------------------------------
# for CSI compression the decoder sees nothing but the bits: here one bit per real and
# imaginary part of a port, so most of the 256-bit budget goes to 4 of the 14 subbands
csi = bench.load("csi-compression", "test").subset(slice(0, 200))


class SignCodec:
    def __init__(self, budget):
        self.n = budget // 64                                     # subbands that fit

    def encode(self, w):
        k = np.linspace(0, 13, self.n).round().astype(int)
        z = w[:, k].reshape(len(w), -1)
        return np.concatenate([z.real > 0, z.imag > 0], 1).astype(int)

    def decode(self, bits):
        b = 2.0 * bits - 1
        n = b.shape[1] // 2
        z = (b[:, :n] + 1j * b[:, n:]).reshape(len(b), self.n, 32)
        return z[:, np.round(np.linspace(0, self.n - 1, 14)).astype(int)]


r = bench.score("csi-compression", bench.evaluate_codec(SignCodec, csi), csi)
print({k: round(v, 3) for k, v in r.items() if isinstance(v, float)})
