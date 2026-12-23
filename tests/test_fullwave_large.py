"""Large bodies (7.3): edge corrections, installed antennas, creeping waves."""
import numpy as np
import pytest

import propagon as pg
from propagon import fullwave as fw
from propagon.fullwave import edges

FC = pg.SPEED_OF_LIGHT          # a wavelength of one metre


def _wedge(N):
    a = N * np.pi
    x = np.array([[1.0, 0, 0], [np.cos(a), np.sin(a), 0]])
    n = np.array([[0, 1.0, 0], [np.sin(a), -np.cos(a), 0]])
    return edges.Wedges(np.array([[0, 0, -0.5]]), np.array([[0, 0, 0.5]]), x[None], n[None], np.array([N]), np.array([True]))


@pytest.mark.parametrize("N", [1.2, 1.5, 2.0])
def test_edge_currents_are_ufimtsevs_on_the_cone(N):
    w = _wedge(N)
    for p0 in np.radians([20, 70, 130, 200]):
        for p in np.radians([10, 60, 115, 170, 210]):
            ki, ks = -np.array([np.cos(p0), np.sin(p0), 0]), np.array([np.cos(p), np.sin(p), 0])
            D = edges.edge_currents(w, ki[None, None], ks[None, None])[0, 0]
            f, g = edges.fringe_2d(p, p0, N)
            assert D[2, 2] == pytest.approx(2 * f, abs=1e-8)
            assert np.cross(ks, [0, 0, 1.0]) @ D @ np.cross([0, 0, 1.0], ki) == pytest.approx(-2 * g, abs=1e-8)


def test_wedges_of_a_box_and_a_sheet():
    b = fw.box((1.0, 0.6, 0.3), 0.2)
    w = edges.wedges((b.vertices, b.faces[:, [0, 2, 1]]))                      # any orientation of a closed mesh
    assert w.solid.all() and np.allclose(w.N, 1.5) and w.length.sum() == pytest.approx(4 * 1.9)
    assert np.all(np.einsum("ei,ei->e", w.outwards, 0.5 * (w.a + w.b)) > 0)
    p = fw.plate(1.0, 0.5, 0.2)
    w = edges.wedges((p.vertices, p.faces))
    assert not w.solid.any() and np.allclose(w.N, 2) and w.length.sum() == pytest.approx(3.0)
    assert len(w.split(0.01)) == pytest.approx(300, abs=30)


def test_edges_correct_physical_optics():
    # bistatic field of a box and of a plate against the exact solution
    lam = 1.0
    ki = np.array([[-0.8, 0.1, -0.6]])
    t = np.radians(np.arange(0, 360, 12.0))
    ks = np.c_[np.sin(t) * np.cos(0.4), np.sin(t) * np.sin(0.4), np.cos(t)]
    for fine, coarse, limit in ((fw.box((1.4, 1.1, 0.8), lam / 7), fw.box((1.4, 1.1, 0.8), 9), 0.8),
                                (fw.plate(1.8, 1.5, lam / 7), fw.plate(1.8, 1.5, 9), 0.5)):
        X = fw.Model(fine).solve(FC, ki).scattering(ks)[0]
        mesh = coarse.vertices, coarse.faces
        far = np.repeat(ki, len(ks), 0)
        S = pg.radar.rcs(mesh, FC, far, ks, reference=np.zeros(3), edges=True)
        po = S - fw.edge_fields(edges.wedges(mesh), FC, far, ks)
        assert np.linalg.norm(S - X) < limit * np.linalg.norm(po - X)
        # points far away give the same as directions
        r = 3e4
        near = pg.radar.rcs(mesh, FC, source=-r * far / np.linalg.norm(ki), observer=r * ks, reference=np.zeros(3), edges=True)
        assert np.abs(near - S).max() < 2e-3 * np.abs(S).max()


def test_echo_of_a_large_plate_has_the_sign_of_a_reflection():
    v, f = pg.mesh.subdivide(np.array([[-4, -4, 0], [4, -4, 0], [4, 4, 0], [-4, 4, 0.0]]), np.array([[0, 1, 2], [0, 2, 3]]), 0.2)
    p = np.array([[0.01, 0.0, 8.0]])
    S = pg.radar.rcs((v, f), 3e9, source=p, observer=p, reference=np.zeros(3), edges=True)[0]
    assert np.allclose(S, -np.sqrt(4 * np.pi) * 8.0 / 2 * np.eye(2), atol=0.12 * np.sqrt(4 * np.pi) * 4)
