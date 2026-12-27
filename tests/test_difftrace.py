"""Gradients through the ray tracer (2.8): exact rebuild of every path kind,
gradients against finite differences, radio maps and antennas."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import propagon as pg  # noqa: E402
from propagon import objects as O  # noqa: E402
from propagon import radiomap as rm  # noqa: E402
from propagon.coverage import Site  # noqa: E402
from propagon.difftrace import DiffArray, DiffTracer, diff_radio_map  # noqa: E402

FC = 28e9
TX = np.array([0.0, -40.0, 6.0])


def _scene():
    sc = pg.city_grid(3, 3)
    sc.add_object(O.bus(position=(-30, -44, 0), velocity=(12, 0, 0), angular_velocity=(0, 0, 0.1)))
    sc.add_object(O.car(position=(20, -37, 0), orientation=(180, 0, 0), velocity=(-15, 0, 0)))
    return sc


def _rx(n=12, seed=1):
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(-60, 60, n), rng.uniform(-60, 60, n), np.full(n, 1.5)]


@pytest.mark.parametrize("kw", [
    dict(max_depth=2, refraction=True, wall_model="slab", roughness=0.01),
    dict(max_depth=3, mixed=True, scattering=True, scattering_pattern="backscattering", scattering_xpd=0.3,
         max_tiles=60, mixed_rays=48, mixed_band=90),
    dict(max_depth=2, scattering=True, scattering_xpd=0.3, tiles_per_user=24),     # weighted drawn tiles
])
def test_rebuild_equals_ray_tracer(kw):
    """Every path kind rebuilt in PyTorch equals the NumPy ray tracer."""
    rt = pg.RayTracer(_scene(), **kw)
    dt = DiffTracer(rt, FC)
    rx = _rx(20)
    P = dt.trace(TX, rx, tx_velocity=(0, 2, 0), rx_velocity=(1, 0, 0))
    ref = rt.trace(TX, rx, FC, tx_velocity=(0, 2, 0), rx_velocity=(1, 0, 0))
    v = ref.valid
    a = P.padded(P.a).detach().numpy()[v]
    rel = np.abs(a - ref.a[v]).max(axis=(1, 2)) / np.abs(ref.a[v]).max(axis=(1, 2))
    assert rel.max() < 1e-9
    assert np.abs(P.padded(P.delay).detach().numpy()[v] - ref.delay[v]).max() < 1e-15
    assert np.abs(P.padded(P.doppler).detach().numpy()[v] - ref.doppler[v]).max() < 1e-9
    assert len(np.unique(ref.kind[v])) >= 3


def _fd_check(dt, name, idx, h, loss_fn, rtol):
    t = getattr(dt, name) if isinstance(name, str) else name
    t.requires_grad_(True)
    g = torch.autograd.grad(loss_fn(), t)[0][idx].item()
    with torch.no_grad():
        x0 = t[idx].item()
        t[idx] = x0 + h
        lp = loss_fn().item()
        t[idx] = x0 - h
        lm = loss_fn().item()
        t[idx] = x0
    t.requires_grad_(False)
    fd = (lp - lm) / (2 * h)
    assert g == pytest.approx(fd, rel=rtol, abs=1e-9), (name, idx, g, fd)


def test_gradients_match_finite_differences():
    rt = pg.RayTracer(_scene(), max_depth=2, refraction=True, wall_model="slab", roughness=0.002)
    dt = DiffTracer(rt, FC)
    rx = torch.tensor(_rx())
    tx = torch.tensor(TX)
    f = torch.linspace(-50e6, 50e6, 5)

    def loss():
        P = dt.trace(tx, rx, tx_velocity=torch.tensor([0, 2.0, 0]))
        H = P.channel(f, times=torch.tensor([0.0, 1e-3]))
        g = P.gain()
        return torch.log(g[g > 0]).sum() + (H.abs() ** 2).sum() * 1e10

    _fd_check(dt, tx, (0,), 1e-5, loss, 1e-5)
    _fd_check(dt, rx, (0, 0), 1e-5, loss, 1e-5)
    for name, idx, h in (("eps_r", (0,), 1e-5), ("sigma", (0,), 1e-5), ("thickness", (0,), 1e-6),
                         ("roughness", (0,), 1e-6), ("object_position", (0, 0), 1e-6),
                         ("object_orientation", (1, 0), 1e-4), ("object_velocity", (0, 0), 1e-4)):
        _fd_check(dt, name, idx, h, loss, 1e-5)


def test_scattering_gradients():
    rt = pg.RayTracer(_scene(), max_depth=1, scattering=True, scattering_pattern="backscattering",
                      scattering_xpd=0.3, max_tiles=80)
    dt = DiffTracer(rt, FC)
    rx = _rx()

    def loss():
        g = dt.trace(TX, rx).gain()
        return torch.log(g[g > 0]).sum()

    for name, h in (("scattering_coefficient", 1e-6), ("xpd", 1e-6), ("alpha_r", 1e-5), ("alpha_i", 1e-5),
                    ("lambda_", 1e-6)):
        idx = () if name == "xpd" else (0,)
        _fd_check(dt, name, idx, h, loss, 1e-5)


def test_antenna_and_channel_match_numpy():
    rt = pg.RayTracer(pg.city_grid(3, 3), max_depth=2)
    dt = DiffTracer(rt, FC)
    arr = pg.AntennaArray(2, 2, "X", "3gpp")
    da = DiffArray(arr, FC)
    d = np.random.default_rng(0).normal(size=(50, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    ft, fp = da.field_gcs(torch.tensor(d), (30.0, 10.0, 5.0))
    rt_, rp_ = arr.with_fc(FC).field_gcs(d, (30.0, 10.0, 5.0))
    assert np.allclose(ft.numpy(), rt_, atol=1e-12) and np.allclose(fp.numpy(), rp_, atol=1e-12)
    rx = _rx(6)
    P = dt.trace(TX, rx)
    H = P.channel(tx_array=da, tx_orientation=(30.0, 10.0, 0.0))[:, 0, 0]          # (N, 1, ports)
    ch = P.reference.to_channel(tx_array=arr, tx_orientation=(30.0, 10.0, 0.0))
    for i, c in enumerate(ch):
        assert np.allclose(H[i].detach().numpy(), c.coeff[0].sum(-1), rtol=1e-9, atol=1e-15)


def test_radio_map_value_and_gradient():
    sc = pg.city_grid(3, 3, seed=2)
    rt = pg.RayTracer(sc, max_depth=1)
    fc = 3.5e9
    surf = rm.ground(np.arange(-58, 60, 12.0), np.arange(-58, 60, 12.0), 1.5, scene=sc)
    ant = pg.AntennaArray(2, 2, element="3gpp")
    pos = np.array([[0.0, 40.0, 25.0], [-40.0, -40.0, 22.0]])
    ori = np.array([[-90.0, 10.0, 0.0], [45.0, 5.0, 0.0]])
    W = rm.dft_codebook(ant, fc, n_az=3)
    sites = [Site(pos[i], antenna=ant, azimuth_deg=ori[i, 0], downtilt_deg=ori[i, 1]) for i in range(2)]
    ref = rm.radio_map(sites, surf, fc, tracer=rt, precoders=[W, None])
    dt = DiffTracer(rt, fc)
    da = DiffArray(ant, fc)
    O_ = torch.tensor(ori, requires_grad=True)
    m = diff_radio_map(dt, pos, surf, antennas=da, orientations=O_, precoders=[torch.tensor(W), None])
    assert np.allclose(m.beam_gain.detach().numpy(), ref.beam_gain, rtol=1e-10, atol=0)
    loss = 10 * torch.log10(m.path_gain().clamp_min(1e-30)).mean()
    loss.backward()
    h = 1e-4

    def L(o):
        with torch.no_grad():
            mm = diff_radio_map(dt, pos, surf, antennas=da, orientations=o, precoders=[torch.tensor(W), None])
            return (10 * torch.log10(mm.path_gain().clamp_min(1e-30))).mean().item()

    for i, j in ((0, 0), (1, 1)):
        op, om = O_.detach().clone(), O_.detach().clone()
        op[i, j] += h
        om[i, j] -= h
        assert O_.grad[i, j].item() == pytest.approx((L(op) - L(om)) / (2 * h), rel=1e-5)


def test_retrace_follows_geometry():
    """No fixed path set: moving the transmitter far changes which paths exist."""
    rt = pg.RayTracer(pg.city_grid(3, 3), max_depth=1)
    dt = DiffTracer(rt, FC)
    rx = _rx(8)
    n0 = dt.trace(TX, rx).n_paths
    n1 = dt.trace(TX + np.array([60.0, 80.0, 0.0]), rx).n_paths
    assert n0 != n1
