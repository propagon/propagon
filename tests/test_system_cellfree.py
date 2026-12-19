"""User-centric cell-free massive MIMO (propagon.system.cellfree): the
running example of Demir, Bjornson and Sanguinetti, "Foundations of
User-Centric Cell-Free Massive MIMO" (2021)."""
import math

import numpy as np
import pytest

from propagon.system import cellfree as CF


@pytest.fixture(scope="module")
def small():
    net = CF.cellfree_network(n_ap=16, n_ant=2, n_ue=8, side=400.0, tau_p=4, seed=3)
    return net, CF.CellFreeEvaluation(net, n_real=300, seed=4)


def test_local_scattering_correlation():
    R = CF.local_scattering_R(4, 0.3, -0.2, math.radians(15), math.radians(15))
    assert np.allclose(R, R.conj().T) and np.isclose(np.trace(R).real, 4.0)
    assert np.linalg.eigvalsh(R).min() > -1e-12
    # Monte Carlo over the Gaussian angles agrees with the quadrature
    rng = np.random.default_rng(0)
    phi = 0.3 + math.radians(15) * rng.standard_normal(200000)
    th = -0.2 + math.radians(15) * rng.standard_normal(200000)
    m = np.arange(4)
    a = np.exp(1j * np.pi * m[:, None] * (np.sin(phi) * np.cos(th))[None])
    assert np.abs(a @ a.conj().T / len(phi) - R).max() < 0.01
    # no angular spread: the rank-one steering outer product
    R0 = CF.local_scattering_R(4, 0.3, 0.0, 0.0, 0.0)
    a0 = np.exp(1j * np.pi * m * math.sin(0.3))
    assert np.allclose(R0, np.outer(a0, a0.conj()))


def test_pilots_and_clusters(small):
    net, _ = small
    assert list(net.pilot[:net.tau_p]) == list(range(net.tau_p))
    assert net.serve[np.arange(net.K), net.master].all()                 # the master AP always serves
    assert np.array_equal(net.master, np.argmax(net.gain, axis=1))
    for l in range(net.L):                                                # at most one UE per pilot per AP
        ks = np.flatnonzero(net.serve[:, l])
        assert len(set(net.pilot[ks])) == len(ks) <= net.tau_p
    assert net.R.shape == (8, 16, 2, 2) and np.allclose(net.gain, np.trace(net.R, axis1=2, axis2=3).real / 2)


def test_mmse_estimation_error(small):
    net, ev = small
    err = (np.abs(ev.H - ev.Hhat) ** 2).sum(-1).mean(0)                   # (K, L) empirical
    tr_c = np.trace(ev.C, axis1=2, axis2=3).real
    strong = net.serve
    assert np.allclose(err[strong], tr_c[strong], rtol=0.25)
    assert ((0 < ev.nmse()) & (ev.nmse() < 1)).all()
    # pilot sharing: UEs on the same pilot get proportional estimates at an AP
    t = np.flatnonzero(np.bincount(net.pilot) > 1)[0]
    i, j = np.flatnonzero(net.pilot == t)[:2]
    assert np.isfinite(ev.Hhat[:, [i, j]]).all()


def test_closed_forms_match_monte_carlo():
    net = CF.cellfree_network(n_ap=16, n_ant=2, n_ue=8, side=400.0, tau_p=4, seed=3)
    ev = CF.CellFreeEvaluation(net, n_real=4000, seed=5)
    for link, mc in (("ul", ev.uplink("MR", distributed=True)), ("dl", ev.downlink("MR", distributed=True))):
        cf = ev.closed_form_mr(link)
        assert np.abs(mc - cf).max() < 0.05 * max(1.0, cf.max()), link


def test_ordering_of_schemes(small):
    net, ev = small
    mmse, pmmse, przf, mr = (ev.uplink(s) for s in ("MMSE", "P-MMSE", "P-RZF", "MR"))
    assert (mmse >= pmmse - 1e-9).all() and mmse.mean() >= przf.mean() >= mr.mean()
    assert (mmse >= ev.cellular_uplink() - 1e-9).all()                    # a superset of the small-cell AP
    lm, lp = ev.uplink("L-MMSE", distributed=True), ev.uplink("LP-MMSE", distributed=True)
    assert lm.mean() >= ev.uplink("MR", distributed=True).mean() and lm.mean() >= lp.mean() - 1e-9
    nopt = ev.uplink("LP-MMSE", distributed=True, lsfd="n-opt")
    none = ev.uplink("LP-MMSE", distributed=True, lsfd="none")
    assert (lp >= nopt - 1e-9).all() and (lp >= none - 1e-9).all()       # opt LSFD maximizes the SINR
    assert mmse.mean() > lm.mean()                                        # centralized beats distributed
    with pytest.raises(ValueError):
        ev.uplink("ZF")
    with pytest.raises(ValueError):
        ev.uplink("MR", distributed=True, lsfd="best")


def test_downlink_power_constraints(small):
    net, ev = small
    for scheme in ("P-MMSE", "MR"):
        se = ev.downlink(scheme)
        assert (se > 0).all()
        V = ev._central_v(scheme)
        per_ap = np.zeros(net.L)
        for k in range(net.K):
            ap = np.flatnonzero(net.serve[k])
            w = V[k] / math.sqrt((np.abs(V[k]) ** 2).sum(1).mean())
            per_ap[ap] += ev.rho_dl[k] * (np.abs(w.reshape(ev.n, len(ap), net.N)) ** 2).sum(-1).mean(0)
        assert per_ap.max() <= net.rho_max * (1 + 1e-9)                   # (7.43) meets every AP budget
    ev.downlink("LP-MMSE", distributed=True)
    assert np.allclose(ev.rho_dl_local.sum(0)[net.serve.any(0)], net.rho_max)   # (7.47) uses the full budget
    eq = ev.downlink("P-MMSE", power="equal")
    assert np.allclose(ev.rho_dl, net.rho_max / net.tau_p) and (eq > 0).all()


def test_cellular_counterpart(small):
    net, ev = small
    cell = net.cellular()
    assert (cell.serve.sum(1) == 1).all() and cell.serve[np.arange(net.K), net.master].all()
    ev_c = CF.CellFreeEvaluation(cell, n_real=300, seed=4)
    # same estimates, one serving AP: centralized MMSE over that AP is the small-cell L-MMSE (5.46)
    assert np.allclose(ev_c.uplink("MMSE"), ev.cellular_uplink(), rtol=1e-6)


def test_38901_channel_model():
    net = CF.cellfree_network(n_ap=9, n_ant=4, n_ue=4, side=300.0, tau_p=2, model="38.901", fc=3.5e9, seed=2)
    assert net.model == "38.901" and net.R.shape == (4, 9, 4, 4)
    R = net.R / net.gain[..., None, None]
    assert np.allclose(np.trace(R, axis1=2, axis2=3).real, 4.0)
    assert np.allclose(R, np.conj(np.swapaxes(R, -1, -2)))
    g_db = 10 * np.log10(net.gain) + net.noise_dbm                         # channel gain (dB)
    assert -160 < g_db.min() and g_db.max() < -40
    se = CF.CellFreeEvaluation(net, n_real=50, seed=1).uplink("P-MMSE")
    assert np.isfinite(se).all() and (se > 0).all()


def test_parameter_checks():
    with pytest.raises(ValueError):
        CF.cellfree_network(n_ap=10, ap_layout="grid")
    with pytest.raises(ValueError):
        CF.cellfree_network(n_ap=4, n_ue=2, model="free space")
    net = CF.cellfree_network(n_ap=16, n_ant=1, n_ue=4, ap_layout="grid", tau_p=2, seed=1)
    assert np.allclose(np.sort(net.ap_xy[:, 0])[::4], [125, 375, 625, 875])
