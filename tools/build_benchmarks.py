"""Build the frozen datasets of propagon.benchmarks (edition v2).

    python tools/build_benchmarks.py OUT_DIR PART [--workers 4] [--atlas DIR] [--powder DIR]

PART is csi-compression, csi-prediction, beam-spatial, beam-temporal, positioning, radio-map,
materials, measured-rss or index. Every part writes OUT_DIR/<task>_<split>.npz; ``index`` writes
propagon/benchmarks/data/index_v2.json with the size and SHA-256 of every file.

A published edition never changes: a different recipe is a new edition. Edition v2 has new beam-spatial and
beam-temporal files (corrected transmit beams) and keeps the v1 files of the other tasks. The files are what
counts, not this script, because generated floats can differ between NumPy builds.

Splits: train, val, test (same distribution as train, other deployments) and shift (a different
distribution, to measure how a method generalises). Arrays are named in_* (what a method may
use) and out_* (what it must predict).
"""
import argparse
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np                                                             # noqa: E402

warnings.simplefilter("ignore")
NEW = ("beam-spatial", "beam-temporal")          # the tasks that changed in edition v2
SPLITS = ("train", "val", "test", "shift")


def pack_c(a):
    """Complex array as float16 with a trailing (real, imag) axis."""
    return np.stack([a.real, a.imag], -1).astype(np.float16)


def centi(a):
    """dB values as int16 hundredths; -32768 marks 'no value'."""
    a = np.asarray(a, float)
    return np.where(np.isfinite(a), np.clip(np.round(np.nan_to_num(a) * 100), -32767, 32767), -32768).astype(np.int16)


def write(out, task, split, arrays, meta):
    from propagon import __version__
    meta = dict(task=task, split=split, edition="v2" if task in NEW else "v1", propagon=__version__, **meta)
    f = Path(out) / f"{task}_{split}.npz"
    np.savez_compressed(f, meta=np.array(json.dumps(meta)), **arrays)
    print(f.name, f"{f.stat().st_size / 1e6:.2f} MB", {k: v.shape for k, v in arrays.items()}, flush=True)


def pool_map(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    from multiprocessing import get_context
    with get_context("spawn").Pool(workers) as p:
        return p.map(fn, jobs, chunksize=1)


def chunked(fn, plan, workers):
    """``plan``: {split: (n, seed0, kwargs)}. Each chunk of samples is its own simulated deployment
    (its own seed), so no large-scale parameter field is shared between splits."""
    size = 125
    jobs = [(s, min(size, n - a), seed + a // size, kw) for s, (n, seed, kw) in plan.items() for a in range(0, n, size)]
    res = pool_map(fn, jobs, workers)
    return {s: {k: np.concatenate([r[k] for j, r in zip(jobs, res) if j[0] == s]) for k in res[0]} for s in plan}


# --------------------------------------------------------------------------- CSI
def _csi_comp(job):
    from propagon import ai
    _, n, seed, kw = job
    d = ai.csi_dataset(n, "compression", rank=1, seed=seed, **kw)
    return dict(in_w=pack_c(d["W"][:, 0, :, 0]), in_snr_db=d["snr_db"][:, 0], in_los=d["los"], in_indoor=d["indoor"])


def csi_compression(a):
    umi = dict(scenario="UMi", h_bs=10.0)
    r = chunked(_csi_comp, dict(train=(6000, 1000, {}), val=(500, 2000, {}), test=(1000, 3000, {}),
                                shift=(1000, 4000, umi)), a.workers)
    for s, d in r.items():
        write(a.out, "csi-compression", s, d, dict(
            scenario="UMi, 10 m" if s == "shift" else "UMa, 25 m", fc=2e9, ports=32, subbands=14,
            reference="3GPP TR 38.843 V19.0.0 Table 6.2.1-1"))


OBS = 10          # observed snapshots
PRED = 4          # predicted snapshots, 5 ms apart


def _csi_pred(job):
    from propagon import ai
    _, n, seed, kw = job
    d = ai.csi_dataset(n, "prediction", ports=16, ue_antennas=2, n_snapshots=OBS + PRED, rank=1, seed=seed, **kw)
    H = d["H"][:, :, [6, 20, 34, 48]].astype(np.complex128)                 # (U, T, 4 PRB, 2 rx, 16 ports)
    H /= np.sqrt(np.mean(np.abs(H[:, :OBS]) ** 2, axis=(1, 2, 3, 4), keepdims=True))
    rng = np.random.default_rng(seed + 50_000)
    noise = (rng.standard_normal(H[:, :OBS].shape) + 1j * rng.standard_normal(H[:, :OBS].shape)) * np.sqrt(0.5e-2)
    return dict(in_h=pack_c(H[:, :OBS] + noise), out_h=pack_c(H[:, OBS:]),
                in_speed_kmh=d["speed_kmh"].astype(np.float32), in_los=d["los"])


def csi_prediction(a):
    r = chunked(_csi_pred, dict(train=(1500, 11000, dict(speed_kmh=30.0)), val=(250, 12000, dict(speed_kmh=30.0)),
                                test=(500, 13000, dict(speed_kmh=30.0)), shift=(500, 14000, dict(speed_kmh=60.0))),
                a.workers)
    for s, d in r.items():
        write(a.out, "csi-prediction", s, d, dict(
            scenario="UMa", fc=2e9, period_s=5e-3, speed_kmh=60 if s == "shift" else 30, prbs=[6, 20, 34, 48],
            observation="channel plus noise at -20 dB", reference="3GPP TR 38.843 V19.0.0 Table 6.2.1-1"))


# ------------------------------------------------------------------------- beams
def _beam(job):
    from propagon import ai
    split, n, seed, kw = job
    d = ai.beam_dataset(n, seed=seed, **kw)
    r = d["rsrp_dbm"].max(-1)                                               # best UE beam, (U, T, 32)
    sb = np.asarray(d.meta["config"]["set_b"])
    if kw["mode"] == "spatial":
        return dict(in_rsrp_b=centi(r[:, 0][:, sb]), out_rsrp=centi(r[:, 0]))
    return dict(in_rsrp_b=centi(r[:, :5][:, :, sb]), out_rsrp=centi(r[:, 5:]))


def beam_spatial(a):
    k = dict(mode="spatial")
    r = chunked(_beam, dict(train=(10000, 21000, k), val=(1000, 22000, k), test=(2000, 23000, k),
                            shift=(2000, 24000, dict(k, scenario="UMi", h_bs=10.0))), a.workers)
    for s, d in r.items():
        write(a.out, "beam-spatial", s, d, dict(
            scenario="UMi, 10 m" if s == "shift" else "UMa, 25 m", fc=30e9, set_b=[0, 2, 4, 6, 16, 18, 20, 22],
            beams="zenith * 8 + azimuth", reference="3GPP TR 38.843 V19.0.0 Table 6.3.1-1"))


def beam_temporal(a):
    k = dict(mode="temporal", n_snapshots=9, period=0.08)
    r = chunked(_beam, dict(train=(4000, 31000, k), val=(500, 32000, k), test=(1000, 33000, k),
                            shift=(1000, 34000, dict(k, speed_kmh=90.0))), a.workers)
    for s, d in r.items():
        write(a.out, "beam-temporal", s, d, dict(
            scenario="UMa, 25 m", fc=30e9, period_s=0.08, speed_kmh=90 if s == "shift" else 30,
            set_b=[0, 2, 4, 6, 16, 18, 20, 22], beams="zenith * 8 + azimuth",
            reference="3GPP TR 38.843 V19.0.0 Table 6.3.1-1"))


# ------------------------------------------------------------------- positioning
TAPS = 96


def _pos(job):
    from propagon import ai
    n, seed, kw = job
    d = ai.positioning_dataset(n, seed=seed, n_taps=TAPS, **kw)
    c = d.meta["config"]
    h = d["cir"][:, :, 0].astype(np.complex128)
    n_sc = c["bandwidth"] / c["scs"]
    p_re = c["tx_power_dbm"] - 10 * np.log10(n_sc)
    n_re = -174 + 10 * np.log10(c["scs"]) + c["ue_noise_figure_db"]
    s2 = 10 ** ((n_re - p_re) / 10)
    rng = np.random.default_rng(seed + 50_000)
    h = h + (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)) * np.sqrt(s2 / 2)
    return dict(in_cir=pack_c(h / np.sqrt(s2)), out_position=d["position"][:, :2].astype(np.float32),
                aux_los=d["los"], trp=np.asarray(c["trp"]))


def positioning(a):
    # one hall (one seed) for train, val and test, as a site survey would give; another hall for shift
    r, sh = pool_map(_pos, [(3000, 41000, {}), (600, 44000, dict(clutter=(0.4, 2.0, 2.0)))], min(a.workers, 2))
    cut = dict(train=slice(0, 2200), val=slice(2200, 2400), test=slice(2400, 3000), shift=slice(None))
    for s, sl in cut.items():
        src = sh if s == "shift" else r
        write(a.out, "positioning", s, {k: v[sl] for k, v in src.items() if k != "trp"}, dict(
            scenario="InF-DH, 120 x 60 m", trp=src["trp"].tolist(), fc=3.5e9, tap_ns=10.0,
            unit="noise standard deviation",
            clutter=[0.4, 2.0, 2.0] if s == "shift" else [0.6, 6.0, 2.0],
            reference="3GPP TR 38.843 V19.0.0 Table 6.4.1-1"))


# --------------------------------------------------------------------- radio map
def _city(job):
    import subprocess
    from propagon import atlas
    from propagon.ai.radiomap import EXCESS_CAP_DB, _heights, fspl_db
    name, entry, base, folder = job
    f = Path(folder) / f"{name}.pgs"
    if not (f.exists() and f.stat().st_size == entry["bytes"]):
        subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", str(f), f"{base}/{entry['file']}"], check=True)
    if hashlib.sha256(f.read_bytes()).hexdigest() != entry["sha256"]:
        raise OSError(f"{name}: checksum does not match")
    s = atlas.load(f, verify=False)
    grid, bs = s.device_set("grid"), s.device_set("bs")
    n = 81
    assert tuple(grid.grid["shape"]) == (n, n), (name, grid.grid["shape"])
    idx = np.asarray(grid.grid["index"])
    x, y = np.asarray(grid.grid["x"], float), np.asarray(grid.grid["y"], float)
    X, Y = np.meshgrid(x, y)
    xy = np.c_[X.ravel(), Y.ravel()]
    sc = s.scene()
    top, ins = _heights(sc, xy)
    ground = np.full(n * n, np.nan)
    ground[idx] = grid.positions[:, 2] - 1.5
    if sc.terrain is not None:
        ground = np.where(np.isnan(ground), sc.terrain.height(xy[:, 0], xy[:, 1]), ground)
    ground = np.nan_to_num(ground, nan=float(np.nanmedian(ground)))
    rows = []
    for t in range(len(bs)):
        p = s.paths("bs", "grid", 3.5e9, t)
        g = p.gain_db()
        d = np.linalg.norm(grid.positions - bs.positions[t], axis=1)
        ex = np.where(np.isfinite(g), np.clip(-g - fspl_db(d, 3.5e9), -10, EXCESS_CAP_DB - 0.01), EXCESS_CAP_DB)
        los = np.zeros(n * n, bool)
        los[idx] = sc.is_los(np.broadcast_to(bs.positions[t], (len(idx), 3)), grid.positions)
        e = np.full(n * n, np.nan)
        e[idx] = ex
        rows.append(dict(in_height=centi(np.where(ins, np.maximum(top - ground, 0), 0)).reshape(n, n),
                         in_ground=centi(ground).reshape(n, n), in_los=los.reshape(n, n),
                         in_tx=bs.positions[t].astype(np.float32), in_city=np.array(name),
                         out_excess_db=centi(e).reshape(n, n)))
    s.close()
    f.unlink()
    print(name, flush=True)
    return rows


def radio_map(a):
    lib = json.loads((Path(__file__).parents[1] / "propagon/atlas/data/library_atlas-1.json").read_text())
    sc = lib["scenarios"]
    shift = sorted(n for n, e in sc.items() if e["continent"] in ("Africa", "Oceania"))
    rest = np.array(sorted(set(sc) - set(shift)))
    rest = rest[np.random.default_rng(2026).permutation(len(rest))]
    cities = dict(test=sorted(rest[:16]), val=sorted(rest[16:24]), train=sorted(rest[24:]), shift=shift)
    Path(a.atlas).mkdir(parents=True, exist_ok=True)
    names = [n for s in SPLITS for n in cities[s]]
    res = dict(zip(names, pool_map(_city, [(n, sc[n], lib["base_url"], a.atlas) for n in names], a.workers)))
    for s in SPLITS:
        rows = [r for n in cities[s] for r in res[n]]
        write(a.out, "radio-map", s, {k: np.stack([r[k] for r in rows]) for k in rows[0]}, dict(
            library="atlas-1", doi=lib["doi"], license=lib["license"], attribution=lib["attribution"],
            fc=3.5e9, h_rx=1.5,
            cell=5.0, x0=-200.0, cap_db=80.0, cities=[str(c) for c in cities[s]]))


# --------------------------------------------------------------------- materials
N_OBS, N_NEW, N_BLD = 60, 200, 16


def _mat(job):
    from propagon.ai.radiomap import _inside2d, fspl_db
    from propagon.benchmarks import material_scene
    from propagon.raytrace import RayTracer
    seed, fc = job
    rng = np.random.default_rng(seed)
    from propagon.ai.radiomap import random_city
    city = random_city(120.0, seed=seed, density=(0.25, 0.4), width=(12.0, 35.0))
    b = city.buildings[:N_BLD]
    fp = np.zeros((N_BLD, 4, 2))
    h = np.zeros(N_BLD)
    m = np.full(N_BLD, -1)
    for i, q in enumerate(b):
        fp[i], h[i] = q.footprint, q.height
    m[:len(b)] = rng.permutation(np.arange(len(b)) % 3)
    eps = np.exp(rng.uniform(np.log(2.0), np.log(12.0), 3))
    sig = np.exp(rng.uniform(np.log(0.005), np.log(0.3), 3))
    sc = material_scene(fp, h, m, eps, sig)
    pts = np.zeros((0, 2))
    while len(pts) < N_OBS + N_NEW + 1:
        c = rng.uniform(-58, 58, (600, 2))
        pts = np.r_[pts, c[_inside2d(sc, c) < 0]]
    tx = np.r_[pts[0], 8.0]
    k = rng.permutation(len(pts) - 1)[:N_OBS + N_NEW] + 1
    rx = np.c_[pts[k], np.full(len(k), 1.5)]
    g = RayTracer(sc, max_depth=2, diffraction=True).trace(tx, rx, fc).gain_db()
    d = np.linalg.norm(rx - tx, axis=1)
    g = np.where(np.isfinite(g) & (-g - fspl_db(d, fc) < 60), g, np.nan)
    obs = g[:N_OBS] + rng.normal(0, 1.0, N_OBS)
    return dict(in_footprint=fp.astype(np.float32), in_height=h.astype(np.float32), in_material=m.astype(np.int8),
                in_tx=tx.astype(np.float32), in_rx_obs=rx[:N_OBS].astype(np.float32), in_gain_obs=centi(obs),
                in_rx_new=rx[N_OBS:].astype(np.float32), in_fc=np.float64(fc), out_gain_new=centi(g[N_OBS:]),
                out_eps=eps.astype(np.float32), aux_sigma=sig.astype(np.float32))


def materials(a):
    for s, (n, seed, fc) in dict(train=(300, 51000, 3.5e9), val=(20, 52000, 3.5e9), test=(60, 53000, 3.5e9),
                                 shift=(60, 54000, 28e9)).items():
        r = pool_map(_mat, [(seed + i, fc) for i in range(n)], a.workers)
        write(a.out, "materials", s, {k: np.stack([q[k] for q in r]) for k in r[0]}, dict(
            tracer="RayTracer(max_depth=2, diffraction=True)", noise_db=1.0, classes=3,
            eps_range=[2.0, 12.0], sigma_range=[0.005, 0.3]))


# ------------------------------------------------------------------ measurements
def measured_rss(a):
    from propagon.system import twin
    root = twin.fetch_powder(a.powder)
    S = root / "separated_data"
    T = S / "train_test_splits"
    data = twin.load_powder(S / "all_data" / "single_tx.json")
    noise = twin.powder_noise_floors(S / "all_data" / "no_tx.json")

    def keys(f):
        return set(json.loads((T / f).read_text()))
    tr, te = keys("grid_split/grid_train.json"), keys("grid_split/grid_test.json")
    nov = keys("seasonal_split/november.json") - tr - te
    k2tx = dict(zip(data.key.tolist(), data.tx))
    lo = np.min([k2tx[k] for k in sorted(tr | te | nov)], 0)
    tile = {k: tuple(((k2tx[k] - lo) // 150).astype(int)) for k in tr}      # validation: whole 150 m tiles
    tiles = sorted(set(tile.values()))
    rng = np.random.default_rng(7)
    vt = {tiles[i] for i in rng.permutation(len(tiles))[:max(1, len(tiles) // 8)]}
    val = {k for k in tr if tile[k] in vt}
    sp = dict(train=data.subset(sorted(tr - val)), val=data.subset(sorted(val)), test=data.subset(sorted(te)),
              shift=data.subset(sorted(nov)))
    known = sorted(set(sp["train"].site.tolist()))
    allxy = np.concatenate([np.r_[d.tx, d.rx] for d in sp.values()])
    a0, a1 = allxy.min(0) - 150, allxy.max(0) + 150
    surf = twin.SurfaceModel.from_geotiff(root / "corrected_dsm.tif", west=a0[0], south=a0[1], east=a1[0], north=a1[1],
                                          step=16)
    org = np.array([surf.x[0], surf.y[0]])
    for s, d in sp.items():
        # floor of receivers without a transmitter-off recording: the weakest 1 % of the training links
        t = sp["train"]
        fl = {n: noise.get(n, float(np.percentile(t.rss[t.site == n], 1))) for n in known}
        ok = np.isin(d.site, known)
        flo = np.array([fl[n] for n in d.site[ok]])
        arr = dict(in_tx=(d.tx[d.sample[ok]] - org).astype(np.float32), in_rx=(d.rx[ok] - org).astype(np.float32),
                   in_site=np.array([known.index(n) for n in d.site[ok]], np.int16),
                   in_month=d.month[d.sample[ok]].astype(np.int8), in_sample=d.sample[ok].astype(np.int32),
                   in_floor_dbm=flo.astype(np.float32), out_rss_dbm=centi(d.rss[ok]))
        if s == "train":
            arr |= dict(map_z=np.round(surf.z, 1).astype(np.float32),
                        map_ground=np.round(surf.ground, 1).astype(np.float32),
                        map_x=(surf.x - org[0]).astype(np.float32), map_y=(surf.y - org[1]).astype(np.float32))
        write(a.out, "measured-rss", s, arr, dict(
            fc=462.7e6, sites=known, margin_db=3.0, dropped_unknown_receivers=int((~ok).sum()), license="CC BY 4.0",
            source="POWDER outdoor RSS dataset, Mitchell, Baset, Kasera, Bhaskara, University of Utah, "
                   "doi:10.5281/zenodo.10962857; surface model: State of Utah LiDAR"))


def index(a):
    files = {}
    for f in sorted(Path(a.out).glob("*.npz")):
        with np.load(f) as z:
            first = next(k for k in z.files if k.startswith("in_"))
            files[f.name] = dict(edition="v2" if f.name.rsplit("_", 1)[0] in NEW else "v1", bytes=f.stat().st_size,
                                 sha256=hashlib.sha256(f.read_bytes()).hexdigest(), n=len(z[first]))
    doc = dict(edition="v2", base_url="https://propagon.github.io/data/benchmarks", files=files)
    p = Path(__file__).parents[1] / "propagon/benchmarks/data/index_v2.json"
    p.write_text(json.dumps(doc, indent=1) + "\n")
    print(p, len(files), f"{sum(f['bytes'] for f in files.values()) / 1e6:.1f} MB")


if __name__ == "__main__":
    parts = {f.__name__.replace("_", "-"): f for f in (csi_compression, csi_prediction, beam_spatial, beam_temporal,
                                                       positioning, radio_map, materials, measured_rss, index)}
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("part", choices=parts)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--atlas", default="/tmp/atlas")
    ap.add_argument("--powder", default=str(Path.home() / ".cache/propagon/powder"))
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    sys.exit(parts[args.part](args))
