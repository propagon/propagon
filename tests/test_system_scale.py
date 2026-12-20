"""System 2.2: batched abstraction and campaigns."""
import json
import subprocess
import sys

import numpy as np
import pytest

from propagon.system.abstraction import MIESMAbstraction
from propagon.system.scale import BatchedAbstraction, Campaign, job_seed, snapshot_throughput

FN = "propagon.system.scale:drop_geometry"


def test_batched_matches_scalar():
    ab = MIESMAbstraction()
    B = BatchedAbstraction(ab)
    rng = np.random.default_rng(3)
    S = 10 ** (rng.normal(8, 9, (300, 16)) / 10)
    q = rng.choice([2, 4, 6, 8], 300)
    e1 = np.array([ab.effective_sinr(S[i], q[i]) for i in range(300)])
    assert np.allclose(B.effective_sinr(S, q), e1, rtol=1e-12)
    m = rng.integers(0, 28, 300)
    prb = rng.integers(1, 60, 300)
    tb = np.array([ab.tbs(m[i], prb[i]) for i in range(300)])
    nre = np.array([ab.n_re(p) for p in prb])
    b1 = np.array([float(ab.bler(e1[i], m[i], tb[i], nre[i])) for i in range(300)])
    assert np.allclose(B.bler(e1, m, tb, nre), b1, atol=1e-12)
    sel = [ab.select_mcs(S[i], 16) for i in range(100)]
    mm, tt, ee = B.select_mcs(S[:100], 16)
    assert list(mm) == [s[0] for s in sel] and list(tt) == [s[1] for s in sel]
    assert np.allclose(ee, [s[2] for s in sel])


def test_ragged_mask():
    B = BatchedAbstraction()
    S = np.array([[10.0, 100.0, 1e9], [5.0, 5.0, 5.0]])
    M = np.array([[1, 1, 0], [1, 1, 1]])
    e = B.effective_sinr(S, 4, mask=M)
    assert e[0] == pytest.approx(MIESMAbstraction().effective_sinr(S[0, :2], 4))
    assert e[1] == pytest.approx(5.0, rel=1e-6)


def test_snapshot_throughput_monotone():
    g = np.linspace(-5, 30, 50)
    th = snapshot_throughput(np.broadcast_to(10 ** (g[:, None] / 10), (50, 10)), n_prb=10, chunk=7)
    assert np.all(np.diff(th["mcs"]) >= 0) and th["bler"].max() <= 0.1 + 1e-9   # MCS at 10 % BLER at most
    assert th["rate_bps"][-1] > 10 * th["rate_bps"][0]


def test_job_seed_is_order_free():
    a = job_seed(1, dict(x=1, y="a"), 0)
    assert a == job_seed(1, dict(y="a", x=1), 0)
    assert a != job_seed(1, dict(x=1, y="a"), 1) and a != job_seed(2, dict(x=1, y="a"), 0)
    c1 = Campaign(FN, dict(per_cell=[2, 3]), replicas=2)
    c2 = Campaign(FN, [dict(per_cell=3), dict(per_cell=2)], replicas=2)
    assert {(j.params["per_cell"], j.replica): j.seed for j in c1.jobs} == \
           {(j.params["per_cell"], j.replica): j.seed for j in c2.jobs}


def test_campaign_workers_and_resume(tmp_path):
    c = Campaign(FN, dict(per_cell=[2, 3]), replicas=2, root_seed=5, cache=str(tmp_path))
    r1 = c.run("serial")
    r2 = Campaign(FN, dict(per_cell=[2, 3]), replicas=2, root_seed=5).run("process", workers=2)
    assert r1 == r2
    assert len(c.done()) == 4
    r3 = c.run("serial")
    assert r3 == r1 and all(s is None for s in c.seconds)          # all from the cache


def test_slurm_files_and_cli(tmp_path):
    c = Campaign(FN, dict(per_cell=[2]), replicas=3, root_seed=2)
    p = c.write_slurm(str(tmp_path), partition="debug", max_parallel=2)
    txt = p.read_text()
    assert "#SBATCH --array=0-2%2" in txt and "--partition=debug" in txt and "$SLURM_ARRAY_TASK_ID" in txt
    man = json.loads((tmp_path / "campaign.json").read_text())
    assert man["fn"] == FN and man["cache"].endswith("results")
    subprocess.run([sys.executable, "-m", "propagon.system.run_job", "run", str(tmp_path / "campaign.json"), "1"], check=True)
    got = c.collect(missing="none")
    assert got[0] is None and got[2] is None and got[1] is not None
    assert got[1] == Campaign(FN, dict(per_cell=[2]), replicas=3, root_seed=2).run()[1]
    with pytest.raises(FileNotFoundError):
        c.collect()
