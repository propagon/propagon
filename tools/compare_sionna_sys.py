"""Propagon System 3.1 against NVIDIA Sionna SYS: error rates, link adaptation, ray-traced inputs, speed.

The tools need different Python environments, so the script has three steps:

    python tools/compare_sionna_sys.py export  OUT     # Propagon env: scene, trajectories, SINR traces
    SIONNA_PY tools/compare_sionna_sys.py sionna OUT   # env with `pip install sionna` (PHY + SYS + RT)
    python tools/compare_sionna_sys.py compare OUT     # Propagon env: same tasks, JSON

Four checks (``docs/system-sionna-sys.json``):

1. **Error-rate curves.** For every MCS of the NR PDSCH table 1 and a 10-PRB
   allocation (1,320 data REs), the SINR at which the transport block error
   rate is 10 %: Sionna's ``PHYAbstraction`` (BLER tables from its own LDPC
   simulations), Propagon System's default ``MIESMAbstraction`` (finite
   blocklength bound minus a 1 dB implementation loss) and the calibrated
   link-to-system model of Propagon Link (``propagon.link.system_abstraction``,
   from Propagon's own LDPC simulations).
2. **Ray-traced input.** The 8 by 8 city grid of ``tools/compare_sionna_rt.py``
   (welded PLY + Mitsuba XML), one base station at a street crossing and
   users along streets (the set-up of Sionna's "SYS meets RT" tutorial, on a
   Propagon scene): path gain at 40 points along each of four streets from
   Sionna RT and Propagon (line of sight and reflections up to two bounces,
   20 cm ITU concrete slabs, isotropic antennas).
3. **Link adaptation on the same SINR.** Propagon re-traces three users
   driving at 30 km/h near the base station (``rt_trajectory``, with
   diffraction, 2,000 slots of 0.5 ms, re-traced every 10 ms) and computes each user's
   per-sample SINR with eigen-beamforming over a 4-antenna base station; both
   tools then run their own outer-loop link adaptation and PHY abstraction on
   these identical SINR traces (Sionna: ``OuterLoopLinkAdaptation`` with the
   previous slot's effective SINR, ``PHYAbstraction``; Propagon: the CSI of
   the previous slot plus the outer-loop offset, MIESM). Compared: spectral
   efficiency and first-transmission BLER per user.
4. **Speed.** One slot of scheduling, link adaptation and PHY abstraction for
   4 x 285 users: Sionna's ``PFSchedulerSUMIMO`` + ``OuterLoopLinkAdaptation``
   + ``PHYAbstraction`` on random channel gains, and Propagon's
   ``BatchedSimulation`` (which also builds the fading channels, computes the
   MMSE-IRC SINR with the other cells' precoders and runs HARQ), both on the
   CPU of the same machine. Not the same work: reported as context only.

Sionna is studied from its source and run here; no code is copied.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FC = 3.5e9
N_PRB_CURVE = 10
N_RE_PRB = 132                    # 11 x 12 data REs per PRB (12 symbols minus one DM-RS symbol)
BS = [0.0, 0.0, 25.0]             # street crossing at the centre of the grid
# street centre lines of the 8 x 8 grid (60 m blocks, 20 m streets) are at 0, +-80, +-160, +-240 m
TRACKS = [([0.0, -290.0, 1.5], [0.0, 290.0, 1.5]),         # the base station's own streets (line of sight)
          ([-290.0, 0.0, 1.5], [290.0, 0.0, 1.5]),
          ([-80.0, -290.0, 1.5], [-80.0, 290.0, 1.5]),       # parallel streets (reflections only)
          ([-290.0, 80.0, 1.5], [290.0, 80.0, 1.5])]
P_BS = 10.0                       # dBm: SINRs in the range of the MCS table
N_SLOTS = 2000                    # 1 s at 30 kHz subcarrier spacing
# link-adaptation users: start points and velocities (m/s); 30 km/h along the streets
LA_START = [[0.0, 200.0, 1.5], [-80.0, -20.0, 1.5], [60.0, 80.0, 1.5]]
LA_VEL = [[0.0, 8.33, 0.0], [0.0, 8.33, 0.0], [8.33, 0.0, 0.0]]


def _rt_module():
    sys.path.insert(0, HERE)
    import compare_sionna_rt as cr
    return cr


# --------------------------------------------------------------------------- #
# export (Propagon)
# --------------------------------------------------------------------------- #

def _street_tracks(sc):
    return [(np.array(a), np.array(b)) for a, b in TRACKS]


def _tracer(sc):
    import propagon as pg
    return pg.RayTracer(sc, max_depth=2, diffraction=False, ground=False, wall_model="slab")


def export(out):
    from propagon.antenna import AntennaArray
    from propagon.coverage import Site
    from propagon.system import Network
    from propagon.system.rtnet import rt_trajectory
    cr = _rt_module()
    os.makedirs(os.path.join(out, "meshes"), exist_ok=True)
    sc = cr._scene("grid8")
    tris = sc.triangles()[0]
    cr._write_ply(os.path.join(out, "meshes", "buildings.ply"), tris)
    with open(os.path.join(out, "scene.xml"), "w") as f:
        f.write('<scene version="2.1.0">\n'
                '  <bsdf type="itu-radio-material" id="concrete">\n'
                '    <string name="type" value="concrete"/>\n'
                '    <float name="thickness" value="0.2"/>\n'
                '  </bsdf>\n'
                '  <shape type="ply" id="mesh-buildings">\n'
                '    <string name="filename" value="meshes/buildings.ply"/>\n'
                '    <boolean name="face_normals" value="true"/>\n'
                '    <ref id="concrete" name="bsdf"/>\n'
                '  </shape>\n'
                '</scene>\n')
    tracks = _street_tracks(sc)
    # 40 points per track for the path-gain check
    s = np.linspace(0, 1, 40)
    pts = np.concatenate([a[None] + s[:, None] * (b - a)[None] for a, b in tracks])
    keep = sc.inside(pts) < 0
    # SINR traces from Propagon's re-traced tracks (one 4-antenna BS, 2-antenna users)
    net = Network.from_sites([Site(BS, P_BS, AntennaArray(4, 1, "V", "omni"), 0.0, 0.0, "bs")], fc=FC,
                             bandwidth=20e6)
    import propagon as pg
    rt = pg.RayTracer(sc, max_depth=2, diffraction=True, ground=False, wall_model="slab")
    t = time.perf_counter()
    tr = rt_trajectory(net, np.array(LA_START), velocity=np.array(LA_VEL), n_slots=N_SLOTS, tracer=rt,
                       retrace_every=20, ue_antenna=AntennaArray(1, 2, "V", "omni"))
    t_traj = time.perf_counter() - t
    H = tr.H[:, :, 0]                                                    # (T, U, S, Nr, Nt)
    s_ = np.linalg.svd(H, compute_uv=False)[..., 0] ** 2                  # eigen-beamforming gain
    p_prb = 10 ** (P_BS / 10) / tr.n_prb                                  # mW per PRB
    from propagon.system.budget import thermal_noise_dbm
    n_prb_mw = 10 ** (thermal_noise_dbm(12 * tr.scs, 7.0) / 10)
    sinr = p_prb * s_ / n_prb_mw                                          # (T, U, S)
    np.savez(os.path.join(out, "task.npz"), bs=np.array(BS), pts=pts, keep=keep, fc=FC, sinr=sinr,
             n_prb=tr.n_prb, spr=tr.samples_per_rbg, scs=tr.scs, positions=tr.positions, t_traj=t_traj)
    print(f"exported: {len(tris)} triangles, {int(keep.sum())} track points, SINR traces {sinr.shape}, "
          f"per-user median {np.round(np.median(10 * np.log10(np.maximum(sinr, 1e-30)), axis=(0, 2)), 1)} dB, median {np.median(10 * np.log10(np.maximum(sinr, 1e-30))):.1f} dB, no path {np.mean(sinr <= 0):.3f}, trajectory {t_traj:.1f} s")


# --------------------------------------------------------------------------- #
# sionna (Sionna env)
# --------------------------------------------------------------------------- #

def sionna(out):
    import mitsuba as mi
    import sionna
    import sionna.rt as srt
    import torch
    from sionna.sys import OuterLoopLinkAdaptation, PFSchedulerSUMIMO, PHYAbstraction

    task = np.load(os.path.join(out, "task.npz"))
    res = dict(version=sionna.__version__, torch=torch.__version__)
    phy = PHYAbstraction()
    # 1. TBLER curves: SINR at 10 % for every MCS of PDSCH table 1, 10 PRBs
    n_re = N_PRB_CURVE * N_RE_PRB
    snr_db = np.arange(-12.0, 35.0, 0.02)
    thr = []
    for m in range(29):
        mcs = torch.full((len(snr_db),), m, dtype=torch.int32)
        sinr_eff = torch.tensor(10 ** (snr_db / 10), dtype=torch.float32)
        out_ = phy(mcs, sinr_eff=sinr_eff, num_allocated_re=torch.full((len(snr_db),), n_re, dtype=torch.int32),
                   mcs_table_index=1, mcs_category=1, check_mcs_index_validity=False)
        tbler = out_[3].numpy()
        ok = np.flatnonzero(np.isfinite(tbler) & (tbler <= 0.1))
        thr.append(float(snr_db[ok[0]]) if ok.size else float("nan"))
    res["thr_db"] = thr
    # 2. path gain along the tracks
    scene = srt.load_scene(os.path.join(out, "scene.xml"))
    scene.frequency = float(task["fc"])
    arr = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.tx_array, scene.rx_array = arr, arr
    scene.add(srt.Transmitter("tx", position=mi.Point3f(*[float(x) for x in task["bs"]])))
    pts = task["pts"][task["keep"]]
    for i, p in enumerate(pts):
        scene.add(srt.Receiver(f"rx{i}", position=mi.Point3f(*[float(x) for x in p])))
    paths = srt.PathSolver()(scene, max_depth=2, los=True, specular_reflection=True, diffuse_reflection=False,
                             refraction=False, diffraction=False, synthetic_array=True, samples_per_src=10**6,
                             max_num_paths_per_src=10**7)
    a, _ = paths.cir(normalize_delays=False, out_type="numpy")
    a = np.asarray(a)[:, 0, 0, 0, :, 0]
    res["gain_db"] = (10 * np.log10(np.maximum((np.abs(a) ** 2).sum(-1), 1e-30))).tolist()
    # 3. link adaptation on the given SINR traces
    sinr = task["sinr"]                                                   # (T, U, S)
    T, U, S = sinr.shape
    n_prb = int(task["n_prb"])
    # per-RE grid: 11 symbols x (n_prb * 12) subcarriers; each sample covers n_prb*12/S subcarriers
    reps = n_prb * 12 // S
    torch.manual_seed(1)
    olla = OuterLoopLinkAdaptation(phy, num_ut=U, bler_target=0.1)
    harq = torch.full((U,), -1, dtype=torch.int32)
    eff = torch.zeros(U)
    n_re_u = torch.full((U,), n_prb * N_RE_PRB, dtype=torch.int32)
    mcs_l, bits_l, ack_l, eff_l = [], [], [], []
    t = time.perf_counter()
    for n in range(T):
        mcs = olla(n_re_u, harq, eff, mcs_table_index=1, mcs_category=1)
        g = np.repeat(sinr[n], reps, axis=1)                              # (U, S*reps)
        if g.shape[1] < n_prb * 12:
            g = np.concatenate([g, np.repeat(g[:, -1:], n_prb * 12 - g.shape[1], 1)], 1)
        grid = np.broadcast_to(g.T[None, :, :, None], (11, n_prb * 12, U, 1)).astype(np.float32)
        bits, harq, eff, tbler, bler = phy(mcs, sinr=torch.tensor(grid), mcs_table_index=1, mcs_category=1)
        mcs_l.append(mcs.numpy().copy())
        bits_l.append(bits.numpy().copy())
        ack_l.append(harq.numpy().copy())
        eff_l.append(10 * np.log10(np.maximum(eff.numpy(), 1e-30)))
    res["la_time_s"] = time.perf_counter() - t
    res["la"] = dict(mcs=np.array(mcs_l).tolist(), bits=np.array(bits_l).tolist(), ack=np.array(ack_l).tolist(),
                     eff_db=np.array(eff_l).tolist())
    # 4. speed: one slot of PF scheduling + OLLA + PHY abstraction for 4 x 285 users
    B, Uu, n_sc, n_sym = 4, 15, 624, 12                                 # 15 users in each of 4 x 19 cells
    sched = PFSchedulerSUMIMO(Uu, n_sc, n_sym, batch_size=[B * 19], num_streams_per_ut=1)
    ol = OuterLoopLinkAdaptation(phy, num_ut=Uu, bler_target=0.1, batch_size=[B * 19])
    gen = torch.Generator().manual_seed(0)
    times = []
    harq_s = torch.full((B * 19, Uu), -1, dtype=torch.int32)
    eff_s = torch.zeros(B * 19, Uu)
    bits_s = torch.zeros(B * 19, Uu)
    for it in range(12):
        rate = torch.rand((B * 19, n_sym, n_sc, Uu), generator=gen) * 6
        t = time.perf_counter()
        is_s = sched(bits_s, rate)                                         # (batch, sym, sc, ut, streams)
        n_re = is_s.sum(dim=(-4, -3, -1)).to(torch.int32)
        mcs = ol(n_re, harq_s, eff_s, mcs_table_index=1, mcs_category=1)
        sinr_g = (is_s.float() * 10.0)
        bits_s, harq_s, eff_s, _, _ = phy(mcs, sinr=sinr_g, mcs_table_index=1, mcs_category=1)
        times.append(time.perf_counter() - t)
    res["speed"] = dict(users=B * 19 * Uu, slot_ms=1e3 * float(np.median(times[2:])), cpu=platform.processor() or "cpu",
                        threads=torch.get_num_threads(), note="19 cells x 4 drops as the batch; 15 users per cell")
    with open(os.path.join(out, "sionna_sys.json"), "w") as f:
        json.dump(res, f)
    print("sionna done", {k: v for k, v in res.items() if k in ("version", "la_time_s", "speed")})


# --------------------------------------------------------------------------- #
# compare (Propagon)
# --------------------------------------------------------------------------- #

def _propagon_la(sinr, n_prb, spr, seed=1):
    """Propagon's link adaptation on fixed SINR traces (T, U, S): MCS from the
    previous slot's SINR plus the outer-loop offset, MIESM BLER, one random
    draw per transmission."""
    from propagon.system.abstraction import MIESMAbstraction
    from propagon.system.batched import _Abstraction, _Ops
    o = _Ops("numpy")
    ab = _Abstraction(MIESMAbstraction(), n_prb, 0.1, o)
    T, U, S = sinr.shape
    rng = np.random.default_rng(seed)
    off = np.zeros(U)
    up, dn = 0.5 * 0.1 / 0.9, 0.5
    mask = np.ones((U, S), bool)
    nprb = np.full(U, n_prb)
    mcs_l, bits_l, ack_l = [], [], []
    for n in range(T):
        csi = sinr[max(n - 1, 0)]
        mcs, tbs = ab.select(csi, mask, nprb, off)
        eff = np.zeros(U)
        for q in ab.qms:
            eff = np.where(ab.qm[mcs] == q, ab.eff_db(sinr[n], mask, q), eff)
        p = ab.bler(eff, mcs, nprb)
        ack = rng.random(U) >= p
        off = np.clip(np.where(ack | (mcs > 0), off + np.where(ack, up, -dn), off), -20, 10)
        mcs_l.append(mcs)
        bits_l.append(np.where(ack, tbs, 0.0))
        ack_l.append(ack.astype(int))
    return np.array(mcs_l), np.array(bits_l), np.array(ack_l)


def compare(out):
    from propagon.link import system_abstraction
    from propagon.system import Network
    from propagon.system import __version__ as sys_version
    from propagon.system.abstraction import MIESMAbstraction
    task = np.load(os.path.join(out, "task.npz"))
    sn = json.load(open(os.path.join(out, "sionna_sys.json")))
    res = dict(system_version=sys_version, sionna_version=sn["version"], torch=sn.get("torch"),
               machine=dict(cpu=platform.processor() or platform.machine(), cores=os.cpu_count()))
    # 1. curves
    miesm = MIESMAbstraction().thresholds_db(N_PRB_CURVE, 0.1)[:29]
    link = system_abstraction(table=1).thresholds_db(N_PRB_CURVE, 0.1)[:29]
    sio = np.array(sn["thr_db"])
    ok = np.isfinite(sio)
    res["curves"] = dict(n_prb=N_PRB_CURVE, n_re=N_PRB_CURVE * N_RE_PRB, mcs=list(range(29)),
                         sionna_db=[round(float(x), 2) if np.isfinite(x) else None for x in sio],
                         miesm_db=np.round(miesm, 2).tolist(), link_db=np.round(link, 2).tolist(),
                         miesm_minus_sionna=dict(median=float(np.median(miesm[ok] - sio[ok])),
                                                 max_abs=float(np.max(np.abs(miesm[ok] - sio[ok])))),
                         link_minus_sionna=dict(median=float(np.median(link[ok] - sio[ok])),
                                                max_abs=float(np.max(np.abs(link[ok] - sio[ok])))))
    # 2. path gain along the tracks
    cr = _rt_module()
    sc = cr._scene("grid8")
    rt = _tracer(sc)
    pts = task["pts"][task["keep"]]
    p = rt.trace(task["bs"], pts, FC)
    g_p = 10 * np.log10(np.maximum(p.path_gain().sum(1), 1e-30))
    g_s = np.array(sn["gain_db"])
    both = (g_p > -250) & (g_s > -250)
    d = g_p[both] - g_s[both]
    res["rt"] = dict(points=int(len(pts)), with_paths_both=int(both.sum()), median_db=float(np.median(d)),
                     p95_abs_db=float(np.percentile(np.abs(d), 95)), max_abs_db=float(np.max(np.abs(d))),
                     propagon_only=int(np.sum((g_p > -250) & ~(g_s > -250))),
                     sionna_only=int(np.sum(~(g_p > -250) & (g_s > -250))),
                     gain_propagon_db=np.round(g_p, 2).tolist(), gain_sionna_db=np.round(g_s, 2).tolist())
    # 3. link adaptation on the same SINR traces
    sinr = task["sinr"]
    T, U, S = sinr.shape
    n_prb, spr = int(task["n_prb"]), int(task["spr"])
    mcs_p, bits_p, ack_p = _propagon_la(sinr, n_prb, spr)
    la = sn["la"]
    bits_s = np.array(la["bits"], float)
    mcs_s = np.array(la["mcs"])
    ack_s = np.array(la["ack"])
    bw_hz = n_prb * 12 * float(task["scs"])
    slot = 1e-3 / (float(task["scs"]) / 15e3)
    per = []
    for u in range(U):
        se_p = bits_p[50:, u].mean() / slot / bw_hz
        se_s = bits_s[50:, u].mean() / slot / bw_hz
        per.append(dict(user=u + 1, sinr_db_median=float(np.median(10 * np.log10(sinr[:, u]))),
                        se_propagon=round(float(se_p), 3), se_sionna=round(float(se_s), 3),
                        bler_propagon=round(float(1 - ack_p[50:, u].mean()), 3),
                        bler_sionna=round(float(1 - (ack_s[50:, u] == 1).mean()), 3),
                        mcs_propagon=round(float(mcs_p[50:, u].mean()), 2),
                        mcs_sionna=round(float(mcs_s[50:, u].mean()), 2)))
    res["la"] = dict(slots=T, warmup=50, n_prb=n_prb, users=per,
                     sinr_db=np.round(10 * np.log10(sinr.mean(-1)), 2).T.tolist(),
                     mcs_propagon=mcs_p.T.tolist(), mcs_sionna=mcs_s.T.tolist(),
                     note="each tool's own outer loop and abstraction on identical per-sample SINR traces")
    # 4. speed: Propagon's batched loop on 4 drops of the 19-site UMa preset, 5 users per cell
    from propagon.system import link_budget
    from propagon.system.batched import BatchedSimulation
    net = Network.preset("38.901-UMa")
    lbs = [link_budget(net, net.drop_ues(per_cell=5, seed=s), seed=s) for s in range(4)]
    speed = {}
    for be, prec in (("numpy", "double"), ("torch", "single")):
        r = BatchedSimulation(lbs, n_slots=40, backend=be, precision=prec).run()
        speed[f"{be}-{prec}"] = dict(slot_ms=round(r.timing["slot_ms"], 2), users=int(r.delivered_bits.size),
                                     user_slots_per_s=round(r.timing["user_slots_per_s"]))
    res["speed"] = dict(propagon=speed, sionna=sn["speed"],
                        note="Propagon's slot includes channel synthesis, MMSE-IRC SINR and HARQ; Sionna's is "
                             "scheduling + link adaptation + PHY abstraction on given gains. CPU only, no GPU here.")
    path = os.path.join(HERE, "..", "docs", "system-sionna-sys.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("curves", "rt")}, default=str)[:1500])
    print(json.dumps(res["la"]["users"], indent=1))
    print(json.dumps(res["speed"], indent=1))


if __name__ == "__main__":
    step, out = sys.argv[1], sys.argv[2]
    dict(export=export, sionna=sionna, compare=compare)[step](out)
