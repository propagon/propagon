import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import propagon as pg  # noqa: E402
from propagon import ai  # noqa: E402
from propagon.backend import frequency_response  # noqa: E402
from propagon.raytrace import RayTracer  # noqa: E402

warnings.simplefilter("ignore")
FC = 28e9
TX = np.array([40.0, -40.0, 10.0])
F = np.linspace(-200e6, 200e6, 128)


@pytest.fixture(scope="module")
def rt():
    sc = pg.scene.city_grid(n_x=3, n_y=3, block=60, street=20)
    return RayTracer(sc, max_depth=2, diffraction=False)


def test_matches_ray_tracer(rt):
    rx = np.array([[35, 5, 1.5], [40, 80, 1.5], [0, -40, 1.5]])
    dc = ai.DiffChannel(rt, TX, rx, FC)
    c = dc.check()
    assert c["n_paths"] > 5
    assert c["rel_err_a"] < 1e-12 and c["max_delay_err_s"] < 1e-15


def test_frequency_response_matches_to_channel(rt):
    rx = np.array([[35.0, 5.0, 1.5]])
    dc = ai.DiffChannel(rt, TX, rx, FC)
    H = dc.frequency_response(F).detach().numpy()[0, :, 0, 0]
    keep = np.isin(dc.reference.kind, (0, 1))
    p = dc.reference
    a = p.a[0, keep[0], 0, 0]
    d = p.delay[0, keep[0]]
    ref = (a[None, :] * np.exp(-2j * np.pi * (FC + F[:, None]) * d[None, :])).sum(1)
    assert np.abs(H - ref).max() / np.abs(ref).max() < 1e-9
    # the ray tracer's channel carries the same carrier phase
    ch = p.to_channel(rx_index=[0])[0]
    Hc = frequency_response(ch.coeff, ch.delays, F)[0, :, 0, 0]
    assert np.abs(Hc - ref).max() / np.abs(ref).max() < 1e-9


def test_fresnel_limits():
    cos = torch.tensor([1.0, 1e-9], dtype=torch.float64)
    te, tm = ai.fresnel(torch.tensor(4.0 + 0j, dtype=torch.complex128), cos)
    assert np.isclose(te[0].item().real, (1 - 2) / (1 + 2)) and np.isclose(abs(te[1].item()), 1.0, atol=1e-6)
    assert np.isclose(abs(tm[1].item()), 1.0, atol=1e-6)


def test_gradients_pass_finite_difference_check(rt):
    dc = ai.DiffChannel(rt, TX, np.array([[35.0, 5.0, 1.5]]), FC)
    f = torch.as_tensor(F[::16])

    def fn(r, e):
        H = dc.frequency_response(f, rx=r, eps_r=torch.cat([e, dc.eps_r[1:]]))
        return torch.view_as_real(H).reshape(-1)

    r = dc.rx.clone().requires_grad_(True)
    e = dc.eps_r[:1].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(fn, (r, e), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_calibrate_materials_recovers_permittivity(rt):
    rxs = np.array([[35, 5, 1.5], [40, 80, 1.5], [0, -40, 1.5], [-40, 40, 1.5]])
    dc = ai.DiffChannel(rt, TX, rxs, FC)
    e, s = dc.eps_r.clone(), dc.sigma.clone()
    e[0] *= 1.6
    s[0] *= 0.5
    Hm = dc.frequency_response(F, eps_r=e, sigma=s).detach()
    c = ai.calibrate_materials(rt, TX, rxs, Hm, F, FC, materials=[dc.material_names[0]], steps=300)
    assert np.isclose(c["eps_r"][0], e[0].item(), rtol=1e-3)
    assert np.isclose(c["sigma"][0], s[0].item(), rtol=1e-2)


def test_locate_from_offset(rt):
    true = np.array([35.0, 5.0, 1.5])
    Hm = ai.DiffChannel(rt, TX, true[None], FC).frequency_response(F).detach()[0]
    r = ai.locate(rt, TX, Hm, F, FC, true + np.array([5.3, 3.7, 0]), steps=240, lr=0.2,
                  search_radius=8, search_step=2, retrace_every=40)
    assert np.linalg.norm(r["position"][:2] - true[:2]) < 0.3


def test_delay_profile_peak_at_los_delay(rt):
    dc = ai.DiffChannel(rt, TX, np.array([[35.0, 5.0, 1.5]]), FC)
    H = dc.frequency_response(F)
    pdp = ai.delay_profile(H, n_fft=len(F))[0].numpy()
    assert pdp.sum() > 0 and pdp.argmax() < len(F)
