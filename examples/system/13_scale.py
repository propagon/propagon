"""Propagon System 2.2 (System 3.0, module 2): scale.

1. The batched MIESM abstraction against the scalar one (same numbers, and
   how much faster), and full-buffer rates of a million users.
2. A campaign of TR 38.864 network runs (System 2.1) on 1, 2 and 4 local
   processes: identical results whatever the number of workers, speed-up,
   and resuming from the result cache.
3. The same campaign as a SLURM job array: the script it writes, two array
   tasks run here through the command line, and the results collected.

    python examples/system/13_scale.py            # ~6 minutes on 4 cores
    python examples/system/13_scale.py --quick    # ~1 minute
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np                                             # noqa: E402

from propagon.system.abstraction import MIESMAbstraction      # noqa: E402
from propagon.system.scale import BatchedAbstraction, Campaign, snapshot_throughput   # noqa: E402

# Settings: --quick runs a shorter version
quick = "--quick" in sys.argv
out = Path(__file__).resolve().parents[2] / "docs" / "system-scale.json"


def digest(r):
    """A fingerprint of one network run: its PRB activity and throughput."""
    a = r["activity"]
    h = hashlib.sha256(np.asarray(a["dl_prb"]).tobytes() + np.asarray(a["ul_prb"]).tobytes())
    h.update(np.float64(r.get("upt_mean", 0.0)).tobytes())
    return h.hexdigest()[:16]


def abstraction_check():
    ab = MIESMAbstraction()
    B = BatchedAbstraction(ab)
    rng = np.random.default_rng(1)
    n = 2000 if quick else 20000
    S = 10 ** (rng.normal(10, 8, (n, 24)) / 10)
    q = rng.choice([2, 4, 6, 8], n)
    t = time.time()
    e1 = np.array([ab.effective_sinr(S[i], q[i]) for i in range(n)])
    t_s = time.time() - t
    t = time.time()
    e2 = B.effective_sinr(S, q)
    t_b = time.time() - t
    m = rng.integers(0, 28, n)
    prb = rng.integers(1, 100, n)
    tb = np.array([ab.tbs(m[i], prb[i]) for i in range(n)])
    nre = np.array([ab.n_re(p) for p in prb])
    t = time.time()
    b1 = np.array([float(ab.bler(e1[i], m[i], tb[i], nre[i])) for i in range(n)])
    t_s2 = time.time() - t
    t = time.time()
    b2 = B.bler(e1, m, tb, nre)
    t_b2 = time.time() - t
    k = 500 if quick else 2000
    t = time.time()
    sel = [ab.select_mcs(S[i], 24) for i in range(k)]
    t_s3 = time.time() - t
    t = time.time()
    m2, _, _ = B.select_mcs(S[:k], 24)
    t_b3 = time.time() - t
    res = dict(n=n, eff_max_rel_err=float(np.max(np.abs(e1 / e2 - 1))), bler_max_abs_err=float(np.max(np.abs(b1 - b2))),
               mcs_agree=float(np.mean(np.array([s[0] for s in sel]) == m2)),
               eff_speedup=round(t_s / t_b, 1), bler_speedup=round(t_s2 / t_b2, 1), mcs_speedup=round(t_s3 / t_b3, 1))
    U = 100_000 if quick else 1_000_000
    g = rng.normal(8, 9, U)
    t = time.time()
    th = snapshot_throughput(np.broadcast_to(10 ** (g[:, None] / 10), (U, 24)), n_prb=24, slot_s=0.5e-3)
    res.update(snapshot_users=U, snapshot_s=round(time.time() - t, 2),
               snapshot_median_mbps=round(float(np.median(th["rate_bps"]) / 1e6), 2))
    print("abstraction", res)
    return res


def campaign_check():
    slots = 200 if quick else 400
    grid = dict(txru=[64, 32], load=["low", "light"])
    fixed = dict(n_slots=slots, per_cell=10)
    rows, ref = [], None
    for w in ([1, 4] if quick else [1, 2, 4]):
        c = Campaign("propagon.system.energy:nes_run", grid, replicas=2, root_seed=7, fixed=fixed)
        r = c.run("process" if w > 1 else "serial", workers=w)
        d = [digest(x) for x in r]
        ref = ref or d
        rows.append(dict(workers=w, jobs=len(c), wall_s=round(c.wall, 1), identical=d == ref,
                         job_s=round(float(np.mean([s for s in c.seconds if s])), 1)))
        print("campaign", rows[-1])
    for r in rows:
        r["speedup"] = round(rows[0]["wall_s"] / r["wall_s"], 2)
    # resume: half the jobs cached, run the rest
    tmp = Path(tempfile.mkdtemp(prefix="propagon-campaign-"))
    c = Campaign("propagon.system.energy:nes_run", grid, replicas=2, root_seed=7, fixed=fixed, cache=str(tmp / "results"))
    half = Campaign("propagon.system.energy:nes_run", dict(txru=[64], load=["low", "light"]), replicas=2, root_seed=7,
                    fixed=fixed, cache=str(tmp / "results"))
    half.run("process", workers=4)
    t = time.time()
    r = c.run("process", workers=4)
    resume = dict(cached=len(half), ran=len(c) - len(half), wall_s=round(time.time() - t, 1),
                  identical=[digest(x) for x in r] == ref)
    print("resume", resume)
    # SLURM job array: write the script, run two array tasks through the command line, collect
    sl = Campaign("propagon.system.energy:nes_run", grid, replicas=2, root_seed=7, fixed=fixed)
    script = sl.write_slurm(str(tmp / "slurm"), partition="compute", cpus=1, max_parallel=50)
    for i in (0, 5):
        subprocess.run([sys.executable, "-m", "propagon.system.run_job", "run", str(tmp / "slurm" / "campaign.json"), str(i)],
                       check=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
    got = sl.collect(missing="none")
    slurm = dict(script=script.read_text(), tasks_run=[0, 5], collected=[i for i, x in enumerate(got) if x is not None],
                 identical=all(digest(got[i]) == ref[i] for i in (0, 5)))
    print("slurm", {k: v for k, v in slurm.items() if k != "script"})
    shutil.rmtree(tmp, ignore_errors=True)
    return dict(slots=slots, grid=grid, replicas=2, root_seed=7, scaling=rows, resume=resume, slurm=slurm)


def main():
    t0 = time.time()
    res = dict(cores=os.cpu_count(), quick=quick, abstraction=abstraction_check(), campaign=campaign_check())
    res["seconds"] = round(time.time() - t0, 1)
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out} ({res['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
