"""Benchmarks: frozen files, scoring, entries. Runs offline on the first samples of every test file
(tests/data/benchmarks, cut by hand from edition v1)."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from propagon import benchmarks as bench
from propagon.benchmarks import core, reference
from propagon.config import main

MINI = Path(__file__).parent / "data" / "benchmarks"
NAMES = [t.name for t in bench.tasks()]
PUBLISHED = core.index()


@pytest.fixture(autouse=True)
def mini(tmp_path, monkeypatch):
    """The small files stand in for train, val, test and shift."""
    files = {}
    for n in NAMES:
        for sp in core.SPLITS:
            f = tmp_path / f"{n}_{sp}.npz"
            shutil.copy(MINI / f"{n}.npz", f)
            files[f.name] = dict(bytes=f.stat().st_size, sha256=core._sha(f), n=0)
    monkeypatch.setenv(core.ENV_DIR, str(tmp_path))
    monkeypatch.setattr(core, "index", lambda: dict(PUBLISHED, files=files))
    return tmp_path


def perfect(name):
    s = bench.load(name, "test")
    if name == "csi-compression":
        return s, {**{f"w_{b}": s.inputs["w"] for b in bench.PAYLOADS},
                   **{f"payload_{b}": np.full(len(s), b) for b in bench.PAYLOADS}}
    t = {k: np.nan_to_num(v) for k, v in s.targets.items()}
    if name.startswith("beam"):
        t = {"scores": t["rsrp"]}
    if name == "materials":
        t = {"eps": t["eps"], "gain_new": t["gain_new"]}
    return s, t


def test_index_lists_every_file():
    assert set(PUBLISHED["files"]) == {f"{n}_{sp}.npz" for n in NAMES for sp in core.SPLITS}
    assert all(len(f["sha256"]) == 64 and f["n"] > 0 for f in PUBLISHED["files"].values())
    assert sum(f["bytes"] for f in PUBLISHED["files"].values()) < 100e6


@pytest.mark.parametrize("name", NAMES)
def test_perfect_predictions_get_the_best_score(name):
    s, p = perfect(name)
    r = bench.score(name, p, s, n_boot=20)
    t = bench.task(name)
    if name == "csi-prediction":
        assert r["nmse_db"] < -100
        p = {"h": s.targets["h"] * 1.1}                       # 10 % too large: NMSE is exactly -20 dB
        assert bench.score(name, p, s, 0)["nmse_db"] == pytest.approx(-20, abs=1e-3)
    else:
        assert r[t.primary] == pytest.approx({"sgcs": 1.0, "top1": 100.0}.get(t.primary, 0.0), abs=1e-3)
        assert r["ci95"][0] <= r[t.primary] + 1e-3 and r["ci95"][1] >= r[t.primary] - 1e-3


@pytest.mark.parametrize("name", NAMES)
def test_wrong_predictions_are_refused(name):
    s, p = perfect(name)
    k = next(iter(bench.task(name).predict))
    with pytest.raises(ValueError, match="missing"):
        bench.score(name, {a: b for a, b in p.items() if a != k}, s, 0)
    with pytest.raises(ValueError, match="shape"):
        bench.score(name, {**p, k: p[k][:-1]}, s, 0)
    with pytest.raises(ValueError, match="unknown"):
        bench.score(name, {**p, "more": p[k]}, s, 0)
    bad = np.array(p[k])
    bad.flat[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        bench.score(name, {**p, k: bad}, s, 0)


def test_metrics_by_hand():
    s = bench.load("positioning", "test")
    p = s.targets["position"] + np.array([3.0, 4.0])
    r = bench.score("positioning", {"position": p}, s, 0)
    assert r["error_90_m"] == pytest.approx(5, abs=1e-4) and r["error_50_m"] == pytest.approx(5, abs=1e-4)
    s = bench.load("measured-rss", "test")
    y = s.targets["rss_dbm"]
    r = bench.score("measured-rss", {"rss_dbm": y + 2.0, "std_db": np.full(len(y), 2.0)}, s, 0)
    assert r["rmse_db"] == pytest.approx(2, abs=1e-3) and r["coverage_90"] == 100
    assert r["crps_db"] == pytest.approx(2 * 0.602441, abs=1e-3)          # Gaussian CRPS at one sigma
    s = bench.load("beam-spatial", "test")
    r = bench.score("beam-spatial", {"scores": -s.targets["rsrp"]}, s, 0)
    spread = s.targets["rsrp"].max(1) - s.targets["rsrp"].min(1)
    assert r["top1"] == 0 and r["rsrp_loss_db"] == pytest.approx(spread.mean(), rel=1e-4)


def test_payload_budget_is_enforced_and_counted_from_the_bits():
    s, p = perfect("csi-compression")
    with pytest.raises(ValueError, match="budget"):
        bench.score("csi-compression", {**p, "payload_64": np.full(len(s), 65)}, s, 0)
    q = bench.evaluate_codec(lambda b: reference.KLTCodec(s.inputs["w"], b), s)
    assert [int(q[f"payload_{b}"].max()) <= b for b in bench.PAYLOADS] == [True] * 3
    r = bench.score("csi-compression", q, s, 0)
    assert 0.1 < r["sgcs_64"] <= r["sgcs_128"] + 0.02 and r["sgcs_256"] <= 1
    # a phase per subband changes nothing: only the direction counts
    ph = np.exp(1j * np.random.default_rng(0).uniform(0, 6, (len(s), 14, 1)))
    z = {**p, **{f"w_{b}": s.inputs["w"] * ph for b in bench.PAYLOADS}}
    assert bench.score("csi-compression", z, s, 0)["sgcs"] == pytest.approx(1, abs=1e-5)


def test_network_codec_sends_no_more_bits_than_counted():
    from propagon.ai import csi_models
    w = bench.load("csi-compression", "test").inputs["w"]
    for k, m in csi_models().items():
        if k not in ("X", "Y", "Z"):
            continue
        c = reference.NetworkCodec(m)
        bits = c.encode(w)
        assert len(bits) == len(w) and bits.shape[1] <= m.payload
        a, b = c.decode(bits), m(w)                               # equal up to a phase per subband
        same = np.abs((a.conj() * b).sum(-1)) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
        assert same.min() > 1 - 1e-6


FAST = [(n, m) for n in NAMES for m in bench.baselines(n)
        if (n, m) not in {("radio-map", "network-real"), ("materials", "ray-tracer-fit"),
                          ("measured-rss", "live-twin"), ("csi-compression", "network")}]


@pytest.mark.parametrize("name,method", FAST)
def test_reference_methods_give_valid_predictions(name, method):
    s = bench.load(name, "test")
    p = bench.run_baseline(name, method, s)
    assert np.isfinite(bench.score(name, p, s, 0)[bench.task(name).primary])
    # a sample is predicted from its own inputs, whatever else is in the batch
    half = max(1, len(s) // 2)
    q = bench.run_baseline(name, method, s.subset(slice(0, half)))
    for k in p:
        np.testing.assert_allclose(q[k], p[k][:half], rtol=1e-3, atol=1e-3, err_msg=k)


def test_labels_do_not_reach_the_methods():
    # wiping the labels of the scored split must not change a prediction
    for name, method in (("beam-spatial", "knn"), ("positioning", "time-of-arrival"), ("csi-prediction", "ar-beam"),
                         ("radio-map", "map-regression"), ("measured-rss", "twin")):
        s = bench.load(name, "test")
        a = bench.run_baseline(name, method, s)
        for v in s.targets.values():
            v[...] = 0
        b = bench.run_baseline(name, method, s)
        for k in a:
            assert np.array_equal(a[k], b[k]), (name, method, k)


def test_calibration_recovers_the_walls():
    s = bench.load("materials", "test").subset(slice(0, 1))
    r = bench.score("materials", bench.run_baseline("materials", "ray-tracer-fit", s), s, 0)
    r0 = bench.score("materials", bench.run_baseline("materials", "all-concrete", s), s, 0)
    assert r["eps_error_pct"] < r0["eps_error_pct"]


def test_checksum(mini):
    f = mini / "beam-spatial_test.npz"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(OSError, match="checksum"):
        bench.load("beam-spatial", "test")


def test_entry_verify_and_leaderboard(mini):
    p = {sp: bench.run_baseline("beam-spatial", "knn", sp) for sp in ("test", "shift")}
    f = {sp: bench.save_predictions(mini / f"p_{sp}", v) for sp, v in p.items()}
    e = bench.entry("beam-spatial", "mine", p, by="me", date="2026-12-22")
    assert e == bench.entry("beam-spatial", "mine", f, by="me", date="2026-12-22")     # arrays and files agree
    e = json.loads(json.dumps(e))
    assert bench.verify(e, f) == []
    e["results"]["test"]["top1"] += 1
    assert any("top1" in b for b in bench.verify(e, f))
    p["test"]["scores"] = p["test"]["scores"][:, ::-1]
    assert any("checksum" in b for b in bench.verify(e, p))
    e["results"]["test"]["top1"] = 1000.0
    rows = bench.leaderboard("beam-spatial", extra=[e])
    assert rows[0]["method"] == "mine" and [r["rank"] for r in rows] == list(range(1, len(rows) + 1))


@pytest.mark.parametrize("name", NAMES)
def test_published_leaderboard(name):
    t = bench.task(name)
    for sp in ("test", "shift"):
        rows = bench.leaderboard(name, sp)
        assert {r["method"] for r in rows} >= set(bench.baselines(name))
        v = [r["value"] for r in rows]
        assert v == sorted(v, reverse=t.higher)
        assert t.title in bench.format_table(name, sp)


def test_command_line(mini, capsys):
    out = str(mini / "p.npz")
    assert main(["benchmark", "list"]) == 0
    assert main(["benchmark", "run", "beam-spatial", "strongest-measured", "--out", out]) == 0
    assert main(["benchmark", "score", "beam-spatial", out]) == 0
    e = str(mini / "e.json")
    assert main(["benchmark", "entry", "beam-spatial", "x", "--test", out, "--shift", out, "--out", e]) == 0
    assert main(["benchmark", "verify", e, "--test", out, "--shift", out]) == 0
    assert main(["benchmark", "leaderboard", "beam-spatial"]) == 0
    assert "Beam prediction in space" in capsys.readouterr().out
    assert main(["benchmark", "score", "nothing", out]) == 2
