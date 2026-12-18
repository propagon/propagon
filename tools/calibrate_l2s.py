"""Calibrate and check Propagon Link's link-to-system model (Link 2.0 module 5).

Steps (each adds its part to the JSON file, ``propagon/link/data/link_l2s.json``):

* ``awgn``: fit the decoder loss ``delta_db`` and slope factor ``kappa`` of every (modulation,
  code rate) to the simulated AWGN curves of ``data/link_awgn.json`` (binomial maximum
  likelihood on every simulated point).
* ``fading-sim`` and ``fading``: decode transport blocks of every entry on frequency-selective
  fading drops (TR 38.901 TDL-A/B/C/D, 30 to 1000 ns delay spread, one or two receive antennas
  with maximum-ratio combining, static over the slot, perfect channel knowledge), each at an
  SNR that puts its MIESM effective SINR within 1.5 dB of the entry's AWGN threshold
  (``fading-sim``, cached in ``--cache``); then fit beta of MIESM and EESM per entry and per
  modulation (code-block outcomes, maximum likelihood) and record how well each mapping
  predicts the outcomes (``fading``).
* ``chase``: the loss of chase combining in the soft buffer (adding the max-log LLRs of two
  receptions of the same symbol) against combining the symbols (maximum ratio), per modulation
  on a grid of the two SINRs, by Gauss-Hermite quadrature: the SINR a single reception needs
  for the same mutual information as the sum of the two LLRs.
* ``sizes``: simulate AWGN curves of a subset of entries on other allocations (2 to 273 PRBs)
  and compare the SNR at 10 % BLER with the model's.
* ``harq``: simulate a first transmission (1 or 3 dB below the threshold, so it fails) and a
  retransmission at another SNR (chase combining with rv 0 again, or incremental redundancy
  with rv 2) on AWGN, and compare the SNR the retransmission needs for 10 % with the model's;
  ``harq-equal``: both transmissions at the same SNR, the SNR where 10 % of the blocks fail
  both; ``harq-fading``: both transmissions on independent fading drops at the same mean SNR,
  the model's predicted number of blocks that fail both against the simulated one (and the
  common SINR shift that would make them equal); ``rescore``: the model's side of the AWGN
  checks again (after a change of the model).

    python tools/calibrate_l2s.py awgn propagon/link/data/link_l2s.json
    python tools/calibrate_l2s.py fading-sim propagon/link/data/link_l2s.json --workers 4
    python tools/calibrate_l2s.py fading propagon/link/data/link_l2s.json --workers 4
    python tools/calibrate_l2s.py chase propagon/link/data/link_l2s.json
    python tools/calibrate_l2s.py sizes propagon/link/data/link_l2s.json --workers 4
    python tools/calibrate_l2s.py harq propagon/link/data/link_l2s.json --workers 4
    python tools/calibrate_l2s.py harq-equal propagon/link/data/link_l2s.json --workers 4
    python tools/calibrate_l2s.py harq-fading propagon/link/data/link_l2s.json --workers 4
    python tools/calibrate_l2s.py rescore propagon/link/data/link_l2s.json

The receiver is the one of the AWGN curves: max-log demapper, belief propagation, 20 iterations.
"""
import argparse
import json
import math
import os
import sys
import time
from fractions import Fraction
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from propagon.link import abstraction as L
from propagon.link import adaptation as A

N_RE = L.REFERENCE_N_RE


def load(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save(path, data):
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
        f.write("\n")


def rate_of(e):
    return Fraction(e["rate1024"]).limit_denominator(4096) / 1024


# --------------------------------------------------------------------------------------------
# AWGN fit
# --------------------------------------------------------------------------------------------
def awgn_terms(qm, R, tbs, snr_db, n_re=N_RE, layers=1, rv=0):
    """Per code-block group: (rows, n received positions, effective SINR at each SNR) with
    MIESM, beta 1, as the model evaluates a uniform SINR."""
    geo = L._geometry(int(tbs), R, n_re * qm * layers, qm, layers, rv, None)
    m = L.L2SModel.__new__(L.L2SModel)
    m.esm = "miesm"
    out = []
    for grp in geo.groups:
        out.append((grp.rows.size, float(grp.weights.sum()), m._uniform_esm(np.asarray(snr_db, float), grp, qm,
                                                                          1.0, qm)))
    return geo.layout, out


def tb_prob(layout, terms, qm, delta, kappa):
    """TB error probability (..., S) for arrays of delta / kappa broadcast against the SNRs."""
    log_ok = 0.0
    for rows, n, s in terms:
        x = s - delta
        I = A.bicm_mi(x, qm)
        V = np.maximum(L._var(x, qm), 1e-30)
        p = L._qfunc((n * I - layout.Kp + 0.5 * math.log2(n)) / (kappa * np.sqrt(n * V)))
        log_ok = log_ok + rows * np.log1p(-np.minimum(p, 1 - 1e-15))
    return -np.expm1(log_ok)


def loglik(p, err, blk):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.sum(err * np.log(p) + (blk - err) * np.log1p(-p), axis=-1)


def fit_awgn(e):
    qm, R = int(e["qm"]), rate_of(e)
    s = np.asarray(e["snr_db"], float)
    blk = np.asarray(e["blocks"], float)
    err = np.round(np.asarray(e["bler"], float) * blk)
    lay, terms = awgn_terms(qm, R, e["tbs"], s)
    best = None
    d_grid = np.arange(-2.0, 6.0001, 0.02)
    k_grid = np.exp(np.linspace(math.log(0.25), math.log(4.0), 70))
    for _ in range(3):
        D = d_grid[:, None, None]
        K = k_grid[None, :, None]
        ll = loglik(tb_prob(lay, terms, qm, D, K), err, blk)
        i, j = np.unravel_index(np.argmax(ll), ll.shape)
        best = (float(d_grid[i]), float(k_grid[j]), float(ll[i, j]))
        dd = d_grid[1] - d_grid[0] if d_grid.size > 1 else 0.01
        d_grid = best[0] + np.linspace(-2 * dd, 2 * dd, 41)
        kr = k_grid[1] / k_grid[0] if k_grid.size > 1 else 1.01
        k_grid = best[1] * np.exp(np.linspace(-2 * math.log(kr), 2 * math.log(kr), 41))
    d, k, ll = best
    # quality: the model's SNR at 10 % against the simulated crossing, and the saturated likelihood
    fine = np.arange(s[0] - 1, s[-1] + 1, 0.002)
    lay2, t2 = awgn_terms(qm, R, e["tbs"], fine)
    pm = tb_prob(lay2, t2, qm, d, k)
    thr_model = A.crossing(fine, pm, 0.1)
    p_sat = np.where(blk > 0, err / np.maximum(blk, 1), 0.5)
    ll_sat = float(loglik(p_sat, err, blk))
    pts = tb_prob(lay, terms, qm, d, k)
    return {"qm": qm, "rate1024": e["rate1024"], "tbs": e["tbs"], "C": lay.C, "bg": lay.bg, "Kp": lay.Kp,
            "Z": lay.Z, "repetition": bool(any(g.repeated for g in L._geometry(int(e["tbs"]), R, N_RE * qm, qm, 1,
                                                                               0, None).groups)),
            "delta_db": round(d, 4), "kappa": round(k, 4), "threshold_sim_db": round(e["threshold_db"], 3),
            "threshold_model_db": round(float(thr_model), 3), "loglik": round(ll, 2),
            "loglik_saturated": round(ll_sat, 2),
            "max_abs_err": round(float(np.max(np.abs(pts - err / blk))), 4)}


def cmd_awgn(a):
    data = load(a.out)
    ref = A.awgn_reference()
    t0 = time.time()
    rows = []
    for e in ref["entries"]:
        f = fit_awgn(e)
        rows.append(f)
        print(f"{f['qm']:2d} {f['rate1024']:7.1f} C={f['C']} bg{f['bg']} Kp={f['Kp']:5d} rep={int(f['repetition'])} "
              f"delta={f['delta_db']:6.3f} kappa={f['kappa']:5.3f} thr {f['threshold_sim_db']:7.3f} "
              f"model {f['threshold_model_db']:7.3f}  LL {f['loglik']:8.2f} (sat {f['loglik_saturated']:8.2f})",
              flush=True)
    data["description"] = ("Propagon Link link-to-system model (Link 2.0 module 5): decoder loss and slope of the "
                           "normal approximation per (modulation, code rate), ESM beta from fading drops, checks "
                           "against the decoder. Made by tools/calibrate_l2s.py.")
    data["receiver"] = ref["receiver"]
    data["reference_resource"] = ref["reference_resource"]
    data["awgn"] = rows
    save(a.out, data)
    print(f"{len(rows)} entries, {time.time() - t0:.1f} s")


# --------------------------------------------------------------------------------------------
# fading drops
# --------------------------------------------------------------------------------------------
N_SC = 624                     # 52 PRBs
SCS = 30e3
MODELS = ("A", "B", "C", "D")
SPREADS = (30e-9, 100e-9, 300e-9, 1000e-9)
RX = (1, 2)


def selected(only):
    ref = A.awgn_reference()["entries"]
    if not only:
        return ref
    want = {(int(x.split(":")[0]), float(x.split(":")[1])) for x in only.split(",")}
    return [e for e in ref if (e["qm"], e["rate1024"]) in want]


def drop_gains(rng):
    """Post-MRC SNR gain of each of the 624 subcarriers of one static TDL drop."""
    from propagon.cdl import tdl
    m = MODELS[rng.integers(len(MODELS))]
    ds = SPREADS[rng.integers(len(SPREADS))]
    nrx = RX[rng.integers(len(RX))]
    tau, pw, kk = tdl(m, delay_spread=ds).taps()
    pw = pw / pw.sum()
    f = (np.arange(N_SC) - N_SC // 2) * SCS
    ph = np.exp(-2j * np.pi * f[:, None] * tau[None])
    g = np.zeros(N_SC)
    for _ in range(nrx):
        z = (rng.standard_normal(tau.size) + 1j * rng.standard_normal(tau.size)) / math.sqrt(2)
        spec = np.isinf(kk)
        k = np.where(spec, 0.0, kk)
        a = np.sqrt(pw) * (np.sqrt(k / (k + 1)) * np.exp(2j * np.pi * rng.random(tau.size)) + np.sqrt(1 / (k + 1)) * z)
        a = np.where(spec, np.sqrt(pw) * np.exp(2j * np.pi * rng.random(tau.size)), a)
        g += np.abs(ph @ a) ** 2
    return g, f"TDL-{m} {round(ds * 1e9)} ns {nrx} rx"


def snr_for(g, qm, target_db):
    """SNR (dB) at which the MIESM (beta 1) of SNR * g reaches ``target_db``."""
    gd = 10 * np.log10(np.maximum(g, 1e-30))
    lo, hi = target_db - 15.0, target_db + 45.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        e = float(A.bicm_mi_inverse(np.mean(A.bicm_mi(mid + gd, qm)), qm))
        lo, hi = (mid, hi) if e < target_db else (lo, mid)
    return 0.5 * (lo + hi)


def fading_job(job):
    """Decode ``n`` transport blocks of one entry, each on its own drop."""
    from propagon.link.modulation import demodulate, modulate, random_bits
    from propagon.link.sch import sch_decode, sch_encode
    idx, e, n, seed = job
    t0 = time.time()
    qm, R, tbs = int(e["qm"]), rate_of(e), int(e["tbs"])
    G = N_RE * qm
    sch = A.SCHEME[qm]
    rng = np.random.default_rng([seed, idx])
    thr = float(e["threshold_db"])
    out = {"gains": [], "snr_db": [], "target_db": [], "label": [], "tb_ok": [], "cb_ok": []}
    batch = 24
    for b0 in range(0, n, batch):
        m = min(batch, n - b0)
        gs, snrs = [], []
        for _ in range(m):
            g, lab = drop_gains(rng)
            t = thr + rng.uniform(-1.5, 1.5)
            s = snr_for(g, qm, t)
            gs.append(g)
            snrs.append(s)
            out["label"].append(lab)
            out["target_db"].append(t)
        bits = np.stack([random_bits(tbs, rng) for _ in range(m)])
        x = modulate(sch_encode(bits, R, G, qm).reshape(-1), sch).reshape(m, -1)
        gam = np.stack([10 ** (s / 10) * np.tile(g, N_RE // N_SC) for g, s in zip(gs, snrs)])   # (m, 5616)
        z = (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / math.sqrt(2)
        y = x + z / np.sqrt(gam)
        llr = demodulate(y.reshape(-1), sch, (1 / gam).reshape(-1), method="maxlog").reshape(m, -1)
        res = sch_decode(llr, tbs, R, qm, 1, max_iter=20, algorithm="bp")
        ok = np.all(res.bits == bits, axis=1) & res.tb_ok
        out["gains"] += [g.astype(np.float32) for g in gs]
        out["snr_db"] += snrs
        out["tb_ok"] += ok.tolist()
        out["cb_ok"] += res.cb_ok.tolist()
    out["seconds"] = time.time() - t0
    print(f"{qm:2d} {e['rate1024']:7.1f}  {n} drops  BLER {1 - np.mean(out['tb_ok']):.3f}  {out['seconds']:.0f} s",
          flush=True)
    return idx, out


def cmd_fading_sim(a):
    ents = selected(a.only)
    jobs = [(i, e, a.drops, 11) for i, e in enumerate(A.awgn_reference()["entries"]) if e in ents]
    os.makedirs(a.cache, exist_ok=True)
    jobs = [j for j in jobs if not os.path.exists(os.path.join(a.cache, f"drops_{j[0]:02d}.npz"))]
    print(len(jobs), "entries to simulate", flush=True)
    with Pool(a.workers) as p:
        for i, out in p.imap_unordered(fading_job, jobs):
            np.savez_compressed(os.path.join(a.cache, f"drops_{i:02d}.npz"), gains=np.stack(out["gains"]),
                                snr_db=np.array(out["snr_db"]), target_db=np.array(out["target_db"]),
                                label=np.array(out["label"]), tb_ok=np.array(out["tb_ok"]),
                                cb_ok=np.array(out["cb_ok"]), seconds=out["seconds"])


# --------------------------------------------------------------------------------------------
# beta fits and accuracy on the fading drops
# --------------------------------------------------------------------------------------------
GH_T, GH_W = np.polynomial.hermite.hermgauss(9)
GH_W = GH_W / math.sqrt(math.pi)


class Drops:
    """The drops of one entry with the maps from subcarrier SNRs to the units each code block's
    effective SINR averages over: symbols (weighted by how often each subcarrier occurs in the
    block) or, with repetition, circular-buffer positions (copies combined; QPSK only)."""

    def __init__(self, e, path):
        d = np.load(path)
        self.e = e
        self.qm, self.R, self.tbs = int(e["qm"]), rate_of(e), int(e["tbs"])
        self.thr = float(e["threshold_db"])
        self.g = d["gains"].astype(float)
        self.snr = d["snr_db"].astype(float)
        self.label = d["label"]
        self.tb_ok = d["tb_ok"].astype(bool)
        geo = L._geometry(self.tbs, self.R, N_RE * self.qm, self.qm, 1, 0, None)
        self.lay = lay = geo.layout
        self.C = lay.C
        self.cb_err = (~d["cb_ok"].astype(bool)).astype(float) if self.C > 1 else (~self.tb_ok)[:, None].astype(float)
        if any(g.repeated for g in geo.groups):
            if self.qm != 2 or self.C != 1:
                raise ValueError("repetition handled for single-block QPSK only")
            grp = geo.groups[0]
            sc = (grp.sym0[0] + grp.sym) % N_SC
            uniq, inv = np.unique(grp.pos, return_inverse=True)
            self.A = np.zeros((uniq.size, N_SC))
            np.add.at(self.A, (inv, sc), 1.0)
            self.W = np.ones((1, uniq.size))
            self.n = np.array([float(uniq.size)])
        else:
            self.A = None
            self.W = np.zeros((self.C, N_SC))
            for grp in geo.groups:
                per = grp.E // self.qm
                for r, s0 in zip(grp.rows, grp.sym0):
                    self.W[r] = np.bincount((s0 + np.arange(per)) % N_SC, minlength=N_SC)
            self.n = np.array([float(E) for E in lay.E])
        self.W = self.W / self.W.sum(axis=1, keepdims=True)
        lin = 10 ** (self.snr / 10)[:, None] * self.g
        self.U = lin if self.A is None else lin @ self.A.T                    # (drops, units)
        self.Wtb = np.full(N_SC, 1.0 / N_SC)
        self.Utb = lin
        self.delta, self.kappa = L.L2SModel(data=MODEL_DATA, beta=1.0).decoder_params(self.qm, self.R)

    def esm(self, method, beta, U=None, W=None):
        U = self.U if U is None else U
        W = self.W if W is None else W
        u = np.maximum(U, 1e-30)
        if method == "miesm":
            lb = 10 * math.log10(beta)
            mi = A.bicm_mi(10 * np.log10(u) - lb, self.qm) @ W.T
            return A.bicm_mi_inverse(mi, self.qm) + lb
        if method == "eesm":
            x = -u / beta
            mx = x.max(axis=1, keepdims=True)
            return 10 * np.log10(np.maximum(-beta * (np.log(np.exp(x - mx) @ W.T) + mx), 1e-30))
        if method == "capacity":
            return 10 * np.log10(np.maximum(2 ** (np.log2(1 + u) @ W.T) - 1, 1e-30))
        return 10 * np.log10(u @ W.T)

    def p_cb(self, s):
        x = s - self.delta
        I = A.bicm_mi(x, self.qm)
        V = np.maximum(L._var(x, self.qm), 1e-30)
        n = self.n
        return L._qfunc((n * I - self.lay.Kp + 0.5 * np.log2(n)) / (self.kappa * np.sqrt(n * V)))

    def ll_cb(self, method, beta):
        p = np.clip(self.p_cb(self.esm(method, beta)), 1e-12, 1 - 1e-12)
        return float(np.sum(self.cb_err * np.log(p) + (1 - self.cb_err) * np.log1p(-p)))

    def p_tb(self, s):
        return -np.expm1(np.sum(np.log1p(-np.minimum(self.p_cb(s), 1 - 1e-15)), axis=-1))

    def ll_tb(self, s, bias=0.0, sigma=0.0):
        if sigma > 0:
            p = sum(w * self.p_tb(s + bias + math.sqrt(2) * sigma * t) for t, w in zip(GH_T, GH_W))
        else:
            p = self.p_tb(s + bias)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        e = ~self.tb_ok
        return float(np.sum(np.where(e, np.log(p), np.log1p(-p))))


BETA_GRID = {"miesm": np.exp(np.linspace(math.log(0.3), math.log(6.0), 61)),
             "eesm": np.exp(np.linspace(math.log(0.3), math.log(3000.0), 121))}


def grid_max(values, method):
    """Maximum of a log-likelihood sampled on the beta grid, refined by a parabola in log beta."""
    grid = np.log(BETA_GRID[method])
    v = np.asarray(values, float)
    i = int(np.argmax(v))
    edge = i in (0, v.size - 1)
    if edge:
        return float(math.exp(grid[i])), float(v[i]), True
    y0, y1, y2 = v[i - 1], v[i], v[i + 1]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    h = grid[1] - grid[0]
    return float(math.exp(grid[i] + off * h)), float(y1 - 0.25 * (y0 - y2) * off), False


SHIFTS = np.arange(-4.0, 4.0001, 0.02)


def accuracy(dr, method, beta):
    """Bias and spread (dB) of the mapping, from the transport block outcomes: the shift b and
    the Gaussian dB error sigma that best explain them (maximum likelihood on a grid)."""
    s = dr.esm(method, beta)
    pt = np.stack([dr.p_tb(s + d) for d in SHIFTS])                          # (shifts, drops)
    err = ~dr.tb_ok

    def ll(b, sig):
        x = b + math.sqrt(2) * sig * GH_T if sig > 0 else np.array([b])
        w = GH_W if sig > 0 else np.array([1.0])
        j = np.clip((x - SHIFTS[0]) / 0.02, 0, SHIFTS.size - 1.0001)
        j0 = j.astype(int)
        f = (j - j0)[:, None]
        p = np.sum(w[:, None] * ((1 - f) * pt[j0] + f * pt[j0 + 1]), axis=0)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return float(np.sum(np.where(err, np.log(p), np.log1p(-p))))

    best = max((ll(b, sig), float(b), float(sig)) for sig in np.arange(0.0, 1.51, 0.05)
               for b in np.arange(-1.5, 1.501, 0.05))
    b1, s1 = best[1], best[2]
    best = max([best] + [(ll(b, sig), float(b), float(sig)) for sig in np.clip(s1 + np.arange(-0.05, 0.051, 0.01), 0, None)
                         for b in b1 + np.arange(-0.05, 0.051, 0.01)])
    b0 = max((ll(b, 0.0), float(b)) for b in np.arange(-1.5, 1.501, 0.01))[1]
    # reliability: TB-level effective SINR (all REs) minus the AWGN threshold, 0.25 dB bins
    x = dr.esm(method, beta, dr.Utb, dr.Wtb[None])[:, 0] - dr.thr
    edges = np.arange(-1.5, 1.5001, 0.25)
    k = np.digitize(x, edges) - 1
    p0 = dr.p_tb(s)
    bins = []
    for j in range(edges.size - 1):
        sel = k == j
        if sel.any():
            bins.append([round(float(edges[j] + 0.125), 3), int(sel.sum()), int(np.sum(err[sel])),
                         round(float(p0[sel].mean()), 4)])
    return {"loglik_tb": round(ll(0.0, 0.0), 2), "bias_db": round(b0, 3), "sigma_db": round(best[2], 3),
            "bias_with_sigma_db": round(best[1], 3), "bins": bins}


MODEL_DATA = None
JOBS_LOG = None


def curvature(values, method):
    """Negative second derivative of the log-likelihood in log beta at its maximum (the
    information about log beta), from a parabola through the five grid points around it."""
    v = np.asarray(values, float)
    i = int(np.clip(np.argmax(v), 2, v.size - 3))
    x = np.log(BETA_GRID[method][i - 2:i + 3])
    a2 = np.polyfit(x - x.mean(), v[i - 2:i + 3], 2)[0]
    return float(max(-2 * a2, 1e-6))


def smooth_betas(rows, method):
    """Per modulation, a line through log(beta) against the code rate, each entry weighted by
    its information about log(beta) (entries whose outcomes hardly depend on beta count
    little): ``{qm: (a, b)}`` with beta(R) = exp(a + b R)."""
    out = {}
    for q in sorted({r["qm"] for r in rows}):
        sub = [r for r in rows if r["qm"] == q]
        x = np.array([r["rate1024"] / 1024 for r in sub])
        y = np.log([r["beta_raw"][method] for r in sub])
        w = np.array([r["information"][method] for r in sub])
        if len(sub) == 1 or np.ptp(x) < 1e-9:
            out[q] = (float(np.average(y, weights=w)), 0.0)
            continue
        X = np.stack([np.ones_like(x), x], axis=1)
        a, b = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
        out[q] = (float(a), float(b))
    return out


def cmd_fading(a):
    global MODEL_DATA
    data = load(a.out)
    MODEL_DATA = data
    ents = A.awgn_reference()["entries"]
    keep = selected(a.only)
    found = [(i, e) for i, e in enumerate(ents) if e in keep and os.path.exists(os.path.join(a.cache, f"drops_{i:02d}.npz"))]
    print(len(found), "entries with drops", flush=True)
    cpath = os.path.join(a.cache, "curves.json")
    cache = load(cpath)
    rows = []
    for i, e in found:
        key = f"{e['qm']}:{e['rate1024']}"
        if key not in cache:
            t0 = time.time()
            dr = Drops(e, os.path.join(a.cache, f"drops_{i:02d}.npz"))
            cache[key] = {m: [dr.ll_cb(m, x) for x in BETA_GRID[m]] for m in ("miesm", "eesm")}
            cache[key].update({m: dr.ll_cb(m, 1.0) for m in ("capacity", "linear")})
            cache[key]["miesm_beta1"] = dr.ll_cb("miesm", 1.0)
            cache[key]["meta"] = {"C": dr.C, "drops": int(dr.g.shape[0]), "tb_errors": int(np.sum(~dr.tb_ok))}
            save(cpath, cache)
            print(f"{e['qm']:2d} {e['rate1024']:7.1f} curves {time.time() - t0:.1f} s", flush=True)
        c = cache[key]
        row = {"qm": e["qm"], "rate1024": e["rate1024"], **c["meta"], "beta_raw": {}, "information": {},
               "loglik_cb": {}, "edge": {}}
        for m in ("miesm", "eesm"):
            b, v, edge = grid_max(c[m], m)
            row["beta_raw"][m] = round(b, 4)
            row["information"][m] = round(curvature(c[m], m), 3)
            row["loglik_cb"][m + "_raw"] = round(v, 2)
            row["edge"][m] = edge
        for m in ("miesm_beta1", "capacity", "linear"):
            row["loglik_cb"][m] = round(c[m], 2)
        rows.append(row)
    fits = {m: smooth_betas(rows, m) for m in ("miesm", "eesm")}
    per_qm = {}
    for q in sorted({r["qm"] for r in rows}):
        per_qm[str(q)] = {}
        for m in ("miesm", "eesm"):
            tot = np.sum([cache[f"{r['qm']}:{r['rate1024']}"][m] for r in rows if r["qm"] == q], axis=0)
            per_qm[str(q)][m] = round(grid_max(tot, m)[0], 4)
        print("Qm", q, "per Qm", per_qm[str(q)], " line in log beta:",
              {m: tuple(round(x, 3) for x in fits[m][q]) for m in fits}, flush=True)
    for (i, e), row in zip(found, rows):
        dr = Drops(e, os.path.join(a.cache, f"drops_{i:02d}.npz"))
        r = e["rate1024"] / 1024
        row["beta"] = {m: round(math.exp(fits[m][dr.qm][0] + fits[m][dr.qm][1] * r), 4) for m in fits}
        for m in ("miesm", "eesm"):
            row["loglik_cb"][m] = round(dr.ll_cb(m, row["beta"][m]), 2)
        acc = {"miesm": accuracy(dr, "miesm", row["beta"]["miesm"]),
               "miesm_qm": accuracy(dr, "miesm", per_qm[str(dr.qm)]["miesm"]),
               "miesm_beta1": accuracy(dr, "miesm", 1.0),
               "eesm": accuracy(dr, "eesm", row["beta"]["eesm"]),
               "eesm_qm": accuracy(dr, "eesm", per_qm[str(dr.qm)]["eesm"]),
               "capacity": accuracy(dr, "capacity", 1.0),
               "linear": accuracy(dr, "linear", 1.0)}
        for k in ("miesm_qm", "miesm_beta1", "eesm_qm"):         # reliability bins of the main four only
            acc[k].pop("bins")
        row["accuracy"] = acc
        print(f"{dr.qm:2d} {e['rate1024']:7.1f} beta {row['beta']['miesm']:.3f}/{row['beta']['eesm']:.2f} " + "  ".join(
            f"{k} {v['bias_db']:+.2f}/{v['sigma_db']:.2f}" for k, v in acc.items()), flush=True)
    data["fading"] = {
        "settings": {"channels": [f"TDL-{m}" for m in MODELS], "delay_spreads_ns": [round(x * 1e9) for x in SPREADS],
                     "rx_antennas": list(RX), "combining": "maximum ratio, perfect channel knowledge",
                     "subcarrier_spacing_khz": SCS / 1e3, "n_prb": 52, "static_over_slot": True,
                     "target": "MIESM (beta 1) effective SINR uniform within 1.5 dB of the AWGN threshold",
                     "drops_per_entry": int(np.median([r["drops"] for r in rows])) if rows else 0,
                     "beta": "per modulation, log(beta) linear in the code rate, weighted by each entry's "
                             "information about beta (beta_raw: the entry's own maximum-likelihood value)"},
        "beta_lines": {m: {str(q): [round(v[0], 5), round(v[1], 5)] for q, v in f.items()} for m, f in fits.items()},
        "entries": rows, "per_qm": per_qm}
    save(a.out, data)


# --------------------------------------------------------------------------------------------
# other allocation sizes
# --------------------------------------------------------------------------------------------
SIZE_ENTRIES = [(2, 30.0), (2, 120.0), (2, 308.0), (2, 602.0), (4, 378.0), (4, 553.0), (6, 466.0), (6, 666.0),
                (6, 873.0), (8, 711.0), (8, 885.0), (10, 853.0)]
SIZES = (2, 6, 24, 106, 273)


def rate_from(r1024):
    return Fraction(r1024).limit_denominator(4096) / 1024


def size_job(job):
    i, qm, r1024, n_prb = job
    t0 = time.time()
    R = rate_from(r1024)
    ref = A.reference_resource(n_prb)
    model = L.L2SModel(data=MODEL_DATA, beta=1.0)
    m0 = model.threshold(qm, R, n_re=ref.n_re)
    n_tb, errs = (480, 120) if n_prb <= 24 else (300, 80) if n_prb <= 106 else (160, 50)
    grid = np.round(m0 / 0.05) * 0.05 + 0.15 * (np.arange(7) - 3)
    thr, f = float("nan"), None
    for att in range(4):
        f = A.awgn_bler(qm, R, grid, ref, n_tb=n_tb, target_errors=errs, rng=[23, i, att])
        thr = A.crossing(f["snr_db"], f["bler"], 0.1)
        if np.isfinite(thr):
            break
        grid = grid + (0.6 if f["bler"][-1] > 0.1 else -0.6)
    ent = next(e for e in A.awgn_reference()["entries"] if e["qm"] == qm and e["rate1024"] == r1024)
    out = {"qm": qm, "rate1024": r1024, "n_prb": n_prb, "n_re": ref.n_re, "tbs": f["tbs"], "C": f["C"],
           "threshold_sim_db": round(float(thr), 3), "threshold_model_db": round(float(m0), 3),
           "threshold_52prb_db": round(float(ent["threshold_db"]), 3), "snr_db": [round(x, 3) for x in f["snr_db"]],
           "bler": f["bler"], "blocks": f["blocks"], "seconds": round(time.time() - t0, 1)}
    print(f"{qm:2d} {r1024:7.1f} {n_prb:3d} PRB TBS {f['tbs']:6d} C={f['C']:2d}  sim {thr:7.3f}  model {m0:7.3f}  "
          f"52-PRB curve {ent['threshold_db']:7.3f}  {out['seconds']:.0f} s", flush=True)
    return out


def cmd_sizes(a):
    global MODEL_DATA
    data = load(a.out)
    MODEL_DATA = data
    jobs = [(i, q, r, n) for i, (q, r) in enumerate(SIZE_ENTRIES) for n in SIZES]
    jobs.sort(key=lambda j: -j[3] * j[1])                         # longest first
    with Pool(a.workers) as p:
        res = p.map(size_job, jobs, chunksize=1)
    res.sort(key=lambda r: (r["qm"], r["rate1024"], r["n_prb"]))
    err = np.array([r["threshold_model_db"] - r["threshold_sim_db"] for r in res])
    naive = np.array([r["threshold_52prb_db"] - r["threshold_sim_db"] for r in res])
    data["sizes"] = {"entries": res, "model_error_db": {"mean": round(float(np.mean(err)), 3),
                                                         "rms": round(float(np.sqrt(np.mean(err ** 2))), 3),
                                                         "max_abs": round(float(np.max(np.abs(err))), 3)},
                     "reference_curve_error_db": {"mean": round(float(np.mean(naive)), 3),
                                                  "rms": round(float(np.sqrt(np.mean(naive ** 2))), 3),
                                                  "max_abs": round(float(np.max(np.abs(naive))), 3)}}
    save(a.out, data)
    print("model", data["sizes"]["model_error_db"], "52-PRB curve", data["sizes"]["reference_curve_error_db"])


# --------------------------------------------------------------------------------------------
# chase combining in the soft buffer
# --------------------------------------------------------------------------------------------
CHASE_START_DB = {4: -12.0, 6: -6.0, 8: 0.0, 10: 6.0}     # first grid point; 41 points 1 dB apart


def _maxlog_llr(lv, lab, g, t):
    """Max-log LLRs ``(points, nodes, bits)`` of one axis at SNR ``g`` (linear, Es = 1) for the
    received values ``x + sqrt(2) sigma t``."""
    y = lv[:, None] + t[None, :] / math.sqrt(g)
    d = (y[..., None] - lv[None, None, :]) ** 2
    out = np.empty(y.shape + (lab.shape[1],))
    for j in range(lab.shape[1]):
        out[..., j] = g * (np.min(np.where(lab[None, None, :, j] == 1, d, np.inf), axis=-1)
                           - np.min(np.where(lab[None, None, :, j] == 0, d, np.inf), axis=-1))
    return out


def chase_loss(qm, grid_db, order=64):
    """Loss (dB) of adding the max-log LLRs of two receptions of the same symbols at SINRs
    ``grid_db[i]`` and ``grid_db[j]`` against maximum-ratio combining: the SINR of the sum
    minus the SINR at which one reception gives the same mutual information (1 - E log2(1 +
    exp(-L)) per bit, the decoder's own LLRs), on the grid."""
    lv, lab = A._axis(int(qm))
    t, w = np.polynomial.hermite.hermgauss(order)
    w = w / math.sqrt(math.pi)
    sgn = 1.0 - 2.0 * lab.astype(float)
    norm = lv.size * lab.shape[1]

    def mi1(g):
        f = np.logaddexp(0, -sgn[:, None, :] * _maxlog_llr(lv, lab, g, t)) / math.log(2)
        return 1 - float(np.einsum("lkm,k->", f, w)) / norm

    fine = np.arange(grid_db[0] - 20, grid_db[-1] + 25.001, 0.02)
    curve = np.maximum.accumulate(np.array([mi1(10 ** (x / 10)) for x in fine]))
    g = 10 ** (np.asarray(grid_db) / 10)
    Ls = [_maxlog_llr(lv, lab, x, t) for x in g]
    w2 = w[:, None] * w[None, :]
    n = g.size
    loss = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            S = Ls[i][:, :, None, :] + Ls[j][:, None, :, :]
            f = np.logaddexp(0, -sgn[:, None, None, :] * S) / math.log(2)
            mi = 1 - float(np.einsum("lkqm,kq->", f, w2)) / norm
            mrc = 10 * math.log10(g[i] + g[j])
            if mi >= curve[-1] - 1e-9 or 1 - mi < 2e-4:
                v = 0.0
            else:
                eq = float(np.interp(mi, curve, fine))
                v = min(max(mrc - eq, 0.0), mrc - max(grid_db[i], grid_db[j]))
            loss[i, j] = loss[j, i] = v
    return loss


def cmd_chase(a):
    data = load(a.out)
    out = {"description": "Loss (dB) of chase combining in the soft buffer (max-log LLRs of two receptions "
                          "of the same symbols added) against maximum-ratio combining of the symbols, on a "
                          "grid of the two SINRs; QPSK and pi/2-BPSK lose nothing.",
           "grid_db": {}, "loss_db": {}}
    for qm, x0 in CHASE_START_DB.items():
        t0 = time.time()
        grid = x0 + np.arange(41.0)
        loss = chase_loss(qm, grid)
        out["grid_db"][str(qm)] = [x0, 1.0, int(grid.size)]
        out["loss_db"][str(qm)] = [[round(float(v), 3) for v in row] for row in loss]
        k = np.argmax(loss)
        print(f"Qm {qm:2d}: largest loss {loss.max():.2f} dB at {grid[k // grid.size]:.0f} / "
              f"{grid[k % grid.size]:.0f} dB; equal SINRs: "
              + ", ".join(f"{grid[i]:.0f} dB {loss[i, i]:.2f}" for i in range(0, grid.size, 8))
              + f"  ({time.time() - t0:.0f} s)", flush=True)
    data["chase"] = out
    save(a.out, data)


# --------------------------------------------------------------------------------------------
# HARQ on AWGN
# --------------------------------------------------------------------------------------------
HARQ_ENTRIES = [(2, 308.0), (2, 602.0), (4, 553.0), (6, 666.0), (6, 873.0), (8, 797.0), (10, 853.0)]


def fine_grid(coarse, bler, step=0.2):
    """Points ``step`` apart across the coarse interval where ``bler`` first falls to 10 % or
    below (the whole interval, as the curves are too steep to interpolate on a 1 dB grid)."""
    bler = np.asarray(bler, float)
    i = np.flatnonzero((bler[:-1] > 0.1) & (bler[1:] <= 0.1))
    if i.size:
        a = coarse[i[0]]
    elif bler[0] <= 0.1:
        a = coarse[0] - 1.0
    else:
        a = coarse[-1]
    return np.round(a + step * np.arange(round(1.0 / step) + 1), 3)


def harq_job(job):
    """One HARQ check: the first transmission at the AWGN threshold + ``first_db`` (so it
    nearly always fails), the second (chase: rv 0 again; ir: rv 2) on a range of SNRs, and the
    SNR where the block error rate after combining crosses 10 %.  A coarse pass (1 dB steps,
    the first 60 blocks) finds the crossing, a fine pass (0.25 dB, all blocks) measures it;
    each batch of blocks has its own random numbers, the same in both passes."""
    from propagon.link.modulation import demodulate, modulate, random_bits
    from propagon.link.sch import sch_decode, sch_encode
    i, qm, r1024, mode, first_db, n_tb = job
    t0 = time.time()
    R = rate_from(r1024)
    model = L.L2SModel(data=MODEL_DATA, beta=1.0)
    ent = next(e for e in A.awgn_reference()["entries"] if e["qm"] == qm and e["rate1024"] == r1024)
    tbs, G = int(ent["tbs"]), N_RE * qm
    s1 = float(ent["threshold_db"]) + first_db
    rv2 = 0 if mode == "chase" else 2
    b1 = model.transmit(np.full(N_RE, s1), qm, R)

    def combined(s2):
        return model.transmit(np.full(N_RE, s2), qm, previous=b1, rv=rv2).bler

    lo, hi = s1 - 25, s1 + 10
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if combined(mid) > 0.1 else (lo, mid)
    m2 = 0.5 * (lo + hi)
    sch = A.SCHEME[qm]
    batch = 20

    def run(grid, n_blocks):
        f1, f2, f12 = 0, np.zeros(grid.size, int), np.zeros(grid.size, int)
        for b0 in range(0, n_blocks, batch):
            rng = np.random.default_rng([31, i, b0])
            m = min(batch, n_blocks - b0)
            bits = np.stack([random_bits(tbs, rng) for _ in range(m)])
            x1 = modulate(sch_encode(bits, R, G, qm, rv=0).reshape(-1), sch).reshape(m, -1)
            x2 = modulate(sch_encode(bits, R, G, qm, rv=rv2).reshape(-1), sch).reshape(m, -1)
            n0 = 10 ** (-s1 / 10)
            z = (rng.standard_normal(x1.shape) + 1j * rng.standard_normal(x1.shape)) / math.sqrt(2)
            r1 = sch_decode(demodulate((x1 + math.sqrt(n0) * z).reshape(-1), sch, n0, method="maxlog").reshape(m, -1),
                            tbs, R, qm, 1, rv=0, max_iter=20, algorithm="bp")
            ok1 = r1.tb_ok & np.all(r1.bits == bits, axis=1)
            f1 += int(np.sum(~ok1))
            z2 = (rng.standard_normal(x2.shape) + 1j * rng.standard_normal(x2.shape)) / math.sqrt(2)
            for j, s2 in enumerate(grid):
                n2 = 10 ** (-s2 / 10)
                y2 = x2 + math.sqrt(n2) * z2
                r2 = sch_decode(demodulate(y2.reshape(-1), sch, n2, method="maxlog").reshape(m, -1), tbs, R, qm, 1,
                                rv=rv2, buffer=r1.buffer, max_iter=20, algorithm="bp")
                ok2 = r2.tb_ok & np.all(r2.bits == bits, axis=1)
                f2[j] += int(np.sum(~ok2))
                f12[j] += int(np.sum(~ok2 & ~ok1))
        return f1, f2, f12

    coarse = np.round(m2) + np.arange(-6.0, 10.01, 1.0)
    _, c2, _ = run(coarse, min(60, n_tb))
    c = A.crossing(coarse, c2 / min(60, n_tb), 0.1)
    if not np.isfinite(c):
        c = coarse[0] if c2[0] / min(60, n_tb) <= 0.1 else coarse[-1]
    grid = np.round(c / 0.05) * 0.05 + 0.25 * (np.arange(7) - 3)
    f1, f2, f12 = run(grid, n_tb)
    p2 = f2 / n_tb
    thr_sim = A.crossing(grid, p2, 0.1)
    out = {"qm": qm, "rate1024": r1024, "mode": mode, "first_offset_db": first_db, "first_snr_db": round(s1, 3),
           "tb": n_tb, "bler_first_sim": round(f1 / n_tb, 4), "bler_first_model": round(b1.bler, 4),
           "coarse_snr2_db": [round(float(v), 3) for v in coarse],
           "coarse_bler_sim": (c2 / min(60, n_tb)).round(4).tolist(),
           "snr2_db": [round(float(v), 3) for v in grid], "bler_combined_sim": p2.round(4).tolist(),
           "bler_both_sim": (f12 / n_tb).round(4).tolist(),
           "bler_combined_model": [round(combined(v), 4) for v in grid],
           "threshold2_sim_db": round(float(thr_sim), 3), "threshold2_model_db": round(float(m2), 3),
           "seconds": round(time.time() - t0, 1)}
    print(f"{qm:2d} {r1024:7.1f} {mode:5s} first {first_db:+.0f} dB (BLER sim {out['bler_first_sim']:.2f} model "
          f"{out['bler_first_model']:.2f})  2nd tx at 10 %: sim {thr_sim:7.3f} model {m2:7.3f}  {out['seconds']:.0f} s",
          flush=True)
    if JOBS_LOG:
        with open(JOBS_LOG, "a") as fh:
            fh.write(json.dumps(out) + "\n")
    return out


def harq_equal_job(job):
    """Two transmissions at the same SNR (chase: rv 0 twice; ir: rv 0 then 2): the SNR where
    the block error rate after both crosses 10 %, coarse (1 dB, 60 blocks) then fine (0.2 dB
    across the coarse interval that brackets it, all blocks)."""
    from propagon.link.modulation import demodulate, modulate, random_bits
    from propagon.link.sch import sch_decode, sch_encode
    i, qm, r1024, mode, n_tb = job
    t0 = time.time()
    R = rate_from(r1024)
    model = L.L2SModel(data=MODEL_DATA, beta=1.0)
    ent = next(e for e in A.awgn_reference()["entries"] if e["qm"] == qm and e["rate1024"] == r1024)
    tbs, G = int(ent["tbs"]), N_RE * qm
    rv2 = 0 if mode == "chase" else 2

    def model_bler(s):
        b1 = model.transmit(np.full(N_RE, s), qm, R)
        return b1.bler, model.transmit(np.full(N_RE, s), qm, previous=b1, rv=rv2).bler

    lo, hi = float(ent["threshold_db"]) - 15, float(ent["threshold_db"]) + 2
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if model_bler(mid)[1] > 0.1 else (lo, mid)
    m2 = 0.5 * (lo + hi)
    sch = A.SCHEME[qm]
    batch = 20

    def run(grid, n_blocks):
        f1, f2, f12 = (np.zeros(grid.size, int) for _ in range(3))
        for b0 in range(0, n_blocks, batch):
            rng = np.random.default_rng([37, i, b0])
            m = min(batch, n_blocks - b0)
            bits = np.stack([random_bits(tbs, rng) for _ in range(m)])
            x1 = modulate(sch_encode(bits, R, G, qm, rv=0).reshape(-1), sch).reshape(m, -1)
            x2 = modulate(sch_encode(bits, R, G, qm, rv=rv2).reshape(-1), sch).reshape(m, -1)
            z1 = (rng.standard_normal(x1.shape) + 1j * rng.standard_normal(x1.shape)) / math.sqrt(2)
            z2 = (rng.standard_normal(x2.shape) + 1j * rng.standard_normal(x2.shape)) / math.sqrt(2)
            for j, s in enumerate(grid):
                n0 = 10 ** (-s / 10)
                r1 = sch_decode(demodulate((x1 + math.sqrt(n0) * z1).reshape(-1), sch, n0, method="maxlog")
                                .reshape(m, -1), tbs, R, qm, 1, rv=0, max_iter=20, algorithm="bp")
                ok1 = r1.tb_ok & np.all(r1.bits == bits, axis=1)
                r2 = sch_decode(demodulate((x2 + math.sqrt(n0) * z2).reshape(-1), sch, n0, method="maxlog")
                                .reshape(m, -1), tbs, R, qm, 1, rv=rv2, buffer=r1.buffer, max_iter=20, algorithm="bp")
                ok2 = r2.tb_ok & np.all(r2.bits == bits, axis=1)
                f1[j] += int(np.sum(~ok1))
                f2[j] += int(np.sum(~ok2))
                f12[j] += int(np.sum(~ok1 & ~ok2))
        return f1, f2, f12

    nc = min(60, n_tb)
    coarse = np.round(m2) + np.arange(-6.0, 6.01, 1.0)
    _, _, c12 = run(coarse, nc)
    grid = fine_grid(coarse, c12 / nc)
    f1, f2, f12 = run(grid, n_tb)
    thr_sim = A.crossing(grid, f12 / n_tb, 0.1)
    mb = [model_bler(v) for v in grid]
    out = {"qm": qm, "rate1024": r1024, "mode": mode, "tb": n_tb, "coarse_snr_db": [round(float(v), 3) for v in coarse],
           "coarse_bler_sim": (c12 / nc).round(4).tolist(), "snr_db": [round(float(v), 3) for v in grid],
           "bler_first_sim": (f1 / n_tb).round(4).tolist(), "bler_combined_sim": (f2 / n_tb).round(4).tolist(),
           "bler_both_sim": (f12 / n_tb).round(4).tolist(),
           "bler_first_model": [round(a, 4) for a, _ in mb], "bler_combined_model": [round(b, 4) for _, b in mb],
           "threshold_sim_db": round(float(thr_sim), 3), "threshold_model_db": round(float(m2), 3),
           "threshold_first_db": round(float(ent["threshold_db"]), 3), "seconds": round(time.time() - t0, 1)}
    print(f"{qm:2d} {r1024:7.1f} {mode:5s} equal SNR: 10 % after two transmissions at sim {thr_sim:7.3f} "
          f"model {m2:7.3f} (one transmission {ent['threshold_db']:.2f})  {out['seconds']:.0f} s", flush=True)
    if JOBS_LOG:
        with open(JOBS_LOG, "a") as fh:
            fh.write(json.dumps(out) + "\n")
    return out


FADING_SHIFTS = np.arange(-1.0, 1.0001, 0.25)


def harq_fading_job(job):
    """HARQ on frequency-selective fading: each transport block's first transmission (rv 0)
    and retransmission (chase: rv 0, ir: rv 2) on two independent drops of :func:`drop_gains`
    at the same mean SNR, chosen so that the first transmission's MIESM lies within 1.5 dB of
    the AWGN SNR where two transmissions fail 10 % of the time (so the first nearly always
    fails and the combination sometimes does).  Records the outcomes, the model's probability
    that both fail with the calibrated beta, and the same with every SINR shifted by
    ``FADING_SHIFTS`` (dB)."""
    from propagon.link.modulation import demodulate, modulate, random_bits
    from propagon.link.sch import sch_decode, sch_encode
    i, qm, r1024, mode, n_tb = job
    t0 = time.time()
    R = rate_from(r1024)
    model = L.L2SModel(data=MODEL_DATA)
    ent = next(e for e in A.awgn_reference()["entries"] if e["qm"] == qm and e["rate1024"] == r1024)
    tbs, G = int(ent["tbs"]), N_RE * qm
    rv2 = 0 if mode == "chase" else 2

    def both_awgn(s):
        b1 = model.transmit(np.full(N_RE, s), qm, R)
        return model.transmit(np.full(N_RE, s), qm, previous=b1, rv=rv2).bler

    lo, hi = float(ent["threshold_db"]) - 15, float(ent["threshold_db"]) + 2
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if both_awgn(mid) > 0.1 else (lo, mid)
    centre = 0.5 * (lo + hi)
    rng = np.random.default_rng([41, i])
    sch = A.SCHEME[qm]
    out = {"qm": qm, "rate1024": r1024, "mode": mode, "tb": n_tb, "centre_db": round(centre, 3),
           "ok_first": [], "ok_both": [], "p_both_model": []}
    batch = 20
    for b0 in range(0, n_tb, batch):
        m = min(batch, n_tb - b0)
        g1, g2, snr = [], [], []
        for _ in range(m):
            a, _ = drop_gains(rng)
            b, _ = drop_gains(rng)
            s = snr_for(a, qm, centre + rng.uniform(-1.5, 1.5))
            g1.append(10 ** (s / 10) * np.tile(a, N_RE // N_SC))
            g2.append(10 ** (s / 10) * np.tile(b, N_RE // N_SC))
            snr.append(s)
        g1, g2 = np.stack(g1), np.stack(g2)
        bits = np.stack([random_bits(tbs, rng) for _ in range(m)])
        x1 = modulate(sch_encode(bits, R, G, qm, rv=0).reshape(-1), sch).reshape(m, -1)
        x2 = modulate(sch_encode(bits, R, G, qm, rv=rv2).reshape(-1), sch).reshape(m, -1)
        z1 = (rng.standard_normal(x1.shape) + 1j * rng.standard_normal(x1.shape)) / math.sqrt(2)
        z2 = (rng.standard_normal(x2.shape) + 1j * rng.standard_normal(x2.shape)) / math.sqrt(2)
        r1 = sch_decode(demodulate((x1 + z1 / np.sqrt(g1)).reshape(-1), sch, (1 / g1).reshape(-1), method="maxlog")
                        .reshape(m, -1), tbs, R, qm, 1, rv=0, max_iter=20, algorithm="bp")
        ok1 = r1.tb_ok & np.all(r1.bits == bits, axis=1)
        r2 = sch_decode(demodulate((x2 + z2 / np.sqrt(g2)).reshape(-1), sch, (1 / g2).reshape(-1), method="maxlog")
                        .reshape(m, -1), tbs, R, qm, 1, rv=rv2, buffer=r1.buffer, max_iter=20, algorithm="bp")
        ok2 = r2.tb_ok & np.all(r2.bits == bits, axis=1)
        for k in range(m):
            d1, d2 = 10 * np.log10(g1[k]), 10 * np.log10(g2[k])
            p = []
            for d in FADING_SHIFTS:
                b1 = model.transmit(d1 + d, qm, R)
                p.append(round(model.transmit(d2 + d, qm, previous=b1, rv=rv2).bler, 5))
            out["p_both_model"].append(p)
        out["ok_first"] += ok1.tolist()
        out["ok_both"] += (ok1 | ok2).tolist()
    err = ~np.array(out["ok_both"])
    pm = np.array(out["p_both_model"])
    pred = pm.sum(axis=0)
    # the common SINR shift (dB) at which the model predicts as many failures as observed
    k = int(err.sum())
    out["fail_first"] = int(np.sum(~np.array(out["ok_first"])))
    out["fail_both"] = k
    out["predicted_both"] = round(float(pred[list(FADING_SHIFTS).index(0.0)]), 2)
    out["bias_db"] = (round(float(np.interp(k, pred[::-1], FADING_SHIFTS[::-1])), 3)
                      if pred[-1] <= k <= pred[0] else None)
    out["seconds"] = round(time.time() - t0, 1)
    print(f"{qm:2d} {r1024:7.1f} {mode:5s} fading: first failed {out['fail_first']}/{n_tb}, both failed {k}, "
          f"model {out['predicted_both']:.1f}, bias {out['bias_db']} dB  {out['seconds']:.0f} s", flush=True)
    if JOBS_LOG:
        with open(JOBS_LOG, "a") as fh:
            fh.write(json.dumps(out) + "\n")
    return out


def cmd_harq_fading(a):
    global MODEL_DATA, JOBS_LOG
    data = load(a.out)
    MODEL_DATA = data
    JOBS_LOG = a.out + ".harq-fading-jobs.jsonl"
    jobs = [(k, q, r, mode, a.harq_tb) for k, (q, r, mode) in enumerate(
        (q, r, mode) for q, r in HARQ_ENTRIES for mode in ("chase", "ir"))]
    jobs.sort(key=lambda j: -j[1])
    with Pool(a.workers) as p:
        res = p.map(harq_fading_job, jobs, chunksize=1)
    res.sort(key=lambda r: (r["qm"], r["rate1024"], r["mode"]))
    for r in res:                       # keep the totals (every block's numbers are in JOBS_LOG)
        r["predicted_by_shift"] = np.round(np.sum(r.pop("p_both_model"), axis=0), 2).tolist()
        r.pop("ok_first")
        r.pop("ok_both")
    data["harq_fading"] = {"shifts_db": FADING_SHIFTS.round(3).tolist(), "entries": res}
    for mode in ("chase", "ir"):
        b = np.array([r["bias_db"] for r in res if r["mode"] == mode and r["bias_db"] is not None], float)
        data["harq_fading"][mode] = {"bias_db": {"mean": round(float(b.mean()), 3), "max_abs": round(float(np.abs(b).max()), 3)}}
    save(a.out, data)
    print("HARQ on fading:", {k: data["harq_fading"][k] for k in ("chase", "ir")})


def cmd_harq_equal(a):
    global MODEL_DATA, JOBS_LOG
    data = load(a.out)
    MODEL_DATA = data
    JOBS_LOG = a.out + ".harq-equal-jobs.jsonl"
    jobs = [(k, q, r, mode, a.harq_tb) for k, (q, r, mode) in enumerate(
        (q, r, mode) for q, r in HARQ_ENTRIES for mode in ("chase", "ir"))]
    jobs.sort(key=lambda j: -j[1])
    with Pool(a.workers) as p:
        res = p.map(harq_equal_job, jobs, chunksize=1)
    res.sort(key=lambda r: (r["qm"], r["rate1024"], r["mode"]))
    err = np.array([r["threshold_model_db"] - r["threshold_sim_db"] for r in res])
    err = err[np.isfinite(err)]
    data["harq_equal"] = {"entries": res, "model_error_db": {"mean": round(float(np.mean(err)), 3),
                                                              "rms": round(float(np.sqrt(np.mean(err ** 2))), 3),
                                                              "max_abs": round(float(np.max(np.abs(err))), 3)}}
    save(a.out, data)
    print("HARQ (equal SNR) model error", data["harq_equal"]["model_error_db"])


def cmd_harq(a):
    global MODEL_DATA, JOBS_LOG
    data = load(a.out)
    MODEL_DATA = data
    JOBS_LOG = a.out + ".harq-jobs.jsonl"
    jobs = [(k, q, r, mode, f, a.harq_tb) for k, (q, r, mode, f) in enumerate(
        (q, r, mode, f) for q, r in HARQ_ENTRIES for mode in ("chase", "ir") for f in (-1.0, -3.0))]
    jobs.sort(key=lambda j: -j[1])
    with Pool(a.workers) as p:
        res = p.map(harq_job, jobs, chunksize=1)
    res.sort(key=lambda r: (r["qm"], r["rate1024"], r["mode"], -r["first_offset_db"]))
    err = np.array([r["threshold2_model_db"] - r["threshold2_sim_db"] for r in res])
    err = err[np.isfinite(err)]
    data["harq"] = {"entries": res, "model_error_db": {"mean": round(float(np.mean(err)), 3),
                                                        "rms": round(float(np.sqrt(np.mean(err ** 2))), 3),
                                                        "max_abs": round(float(np.max(np.abs(err))), 3)}}
    save(a.out, data)
    print("HARQ model error", data["harq"]["model_error_db"])


def cmd_rescore(a):
    """Recompute the model's side of the HARQ checks (after a change of the model or of its
    data), without decoding again."""
    data = load(a.out)
    model = L.L2SModel(data=data, beta=1.0)

    def summary(err):
        err = np.asarray(err, float)
        err = err[np.isfinite(err)]
        return {"mean": round(float(np.mean(err)), 3), "rms": round(float(np.sqrt(np.mean(err ** 2))), 3),
                "max_abs": round(float(np.max(np.abs(err))), 3)}

    if "harq" in data:
        e2, ee = [], []
        for r in data["harq"]["entries"]:
            qm, R = r["qm"], rate_from(r["rate1024"])
            rv = 0 if r["mode"] == "chase" else 2
            b1 = model.transmit(np.full(N_RE, r["first_snr_db"]), qm, R)

            def comb(s2, b1=b1, qm=qm, rv=rv):
                return model.transmit(np.full(N_RE, s2), qm, previous=b1, rv=rv)

            lo, hi = r["first_snr_db"] - 40, r["first_snr_db"] + 10
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if comb(mid).bler > 0.1 else (lo, mid)
            m2 = 0.5 * (lo + hi)
            r["bler_first_model"] = round(b1.bler, 4)
            r["threshold2_model_db"] = round(m2, 3)
            r["bler_combined_model"] = [round(comb(v).bler, 4) for v in r["snr2_db"]]
            sim = r["threshold2_sim_db"]
            r["effective_sinr_error_db"] = (round(float(comb(m2).cb_sinr_db[0] - comb(sim).cb_sinr_db[0]), 3)
                                            if np.isfinite(sim) else None)
            e2.append(m2 - sim)
            ee.append(np.nan if r["effective_sinr_error_db"] is None else r["effective_sinr_error_db"])
        data["harq"]["model_error_db"] = summary(e2)
        data["harq"]["effective_sinr_error_db"] = summary(ee)
        for mode in ("chase", "ir"):
            sel = [i for i, r in enumerate(data["harq"]["entries"]) if r["mode"] == mode]
            data["harq"][mode] = {"model_error_db": summary([e2[i] for i in sel]),
                                  "effective_sinr_error_db": summary([ee[i] for i in sel])}
        print("HARQ, retransmission at another SNR:", {k: data["harq"][k] for k in ("chase", "ir")})
    if "harq_equal" in data:
        err = []
        for r in data["harq_equal"]["entries"]:
            qm, R = r["qm"], rate_from(r["rate1024"])
            rv = 0 if r["mode"] == "chase" else 2

            def both(s, qm=qm, R=R, rv=rv):
                b1 = model.transmit(np.full(N_RE, s), qm, R)
                return b1.bler, model.transmit(np.full(N_RE, s), qm, previous=b1, rv=rv).bler

            lo, hi = r["threshold_first_db"] - 15, r["threshold_first_db"] + 2
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if both(mid)[1] > 0.1 else (lo, mid)
            r["threshold_model_db"] = round(0.5 * (lo + hi), 3)
            mb = [both(v) for v in r["snr_db"]]
            r["bler_first_model"] = [round(x, 4) for x, _ in mb]
            r["bler_combined_model"] = [round(y, 4) for _, y in mb]
            err.append(r["threshold_model_db"] - r["threshold_sim_db"])
        data["harq_equal"]["model_error_db"] = summary(err)
        for mode in ("chase", "ir"):
            data["harq_equal"][mode] = {"model_error_db": summary(
                [e for e, r in zip(err, data["harq_equal"]["entries"], strict=True) if r["mode"] == mode])}
        print("HARQ, both at the same SNR:", {k: data["harq_equal"][k] for k in ("chase", "ir")})
    save(a.out, data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["awgn", "fading-sim", "fading", "chase", "sizes", "harq", "harq-equal",
                                           "harq-fading", "rescore"])
    ap.add_argument("--cache", default="/tmp/l2s_drops")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--drops", type=int, default=1200)
    ap.add_argument("--only", default=None, help="comma-separated qm:rate1024 entries")
    ap.add_argument("--harq-tb", type=int, default=300)
    a = ap.parse_args()
    {"awgn": cmd_awgn, "fading-sim": cmd_fading_sim, "fading": cmd_fading, "chase": cmd_chase,
     "sizes": cmd_sizes, "harq": cmd_harq, "harq-equal": cmd_harq_equal, "harq-fading": cmd_harq_fading,
     "rescore": cmd_rescore}[a.step](a)


if __name__ == "__main__":
    main()
