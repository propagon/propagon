"""Scattering tiles drawn for each receiver (``RayTracer(tiles_per_user=...)``), the library
loop that keeps the geometry between carriers, and pruning that keeps the drawn scattered power."""
import types
import warnings

import numpy as np
import pytest

import propagon as pg
from propagon import atlas
from propagon import raytrace as R
from propagon.atlas import community
from propagon.atlas.format import prune_paths

warnings.filterwarnings("ignore", message=".*extrapolated.*")

ONLY_SCATTERING = dict(max_depth=1, los=False, reflection=False, diffraction=False, ground=False,
                       scattering=True, tile_size=4.0)
TX = np.array([-45.0, -45.0, 60.0])


@pytest.fixture(scope="module")
def town():
    return pg.city_grid(2, 2, block=40.0, street=20.0)


@pytest.fixture(scope="module")
def users(town):
    return atlas.user_grid(town, 50.0, spacing=10.0).positions


def _scattered(p):
    """Scattered power of each receiver."""
    g = p.path_gain()
    return np.where(p.valid & (p.kind == R.KIND_SCATTERING), g, 0.0).sum(1)


def test_drawn_tiles_give_the_power_of_every_lit_tile_on_average(town, users):
    rx = users[::5]
    every = _scattered(R.RayTracer(town, max_tiles=10 ** 6, **ONLY_SCATTERING).trace(TX, rx, 3.5e9))
    rt = R.RayTracer(town, tiles_per_user=16, **ONLY_SCATTERING)
    draws = []
    for seed in range(200):
        rt.seed = seed
        draws.append(_scattered(rt.trace(TX, rx, 3.5e9)))
    draws = np.array(draws)
    seen = every > 0
    assert seen.sum() >= 5 and not np.any(draws[:, ~seen])         # no power where no lit tile is seen
    mean = draws.mean(0)
    assert mean.sum() == pytest.approx(every.sum(), rel=0.02, abs=0)
    np.testing.assert_allclose(mean[seen], every[seen], rtol=0.1)
    # one draw of 16 tiles among hundreds is noisy, but not wildly so
    assert np.median(np.abs(10 * np.log10(np.maximum(draws[:, seen], 1e-300) / every[seen]))) < 1.5


def _drawn(p, j):
    """The tiles of the scattering paths of receiver ``j``."""
    if p.tiles is None:
        return []
    return sorted(p.tiles[j][p.valid[j] & (p.kind[j] == R.KIND_SCATTERING), 0].tolist())


def test_the_draw_of_a_link_does_not_depend_on_the_others(town, users):
    rt = R.RayTracer(town, tiles_per_user=24, **ONLY_SCATTERING)
    rx = users[:12]
    together = rt.trace(TX, rx, 3.5e9)
    higher = rt.trace(TX, rx, 28e9)
    some = [j for j in range(len(rx)) if _drawn(together, j)]
    assert len(some) >= 4
    for j in some[:4]:
        alone = rt.trace(TX, rx[j:j + 1], 3.5e9)
        assert _drawn(alone, 0) == _drawn(together, j)
        assert _scattered(together)[j] == pytest.approx(_scattered(alone)[0], rel=1e-9, abs=0)
        assert _drawn(higher, j) == _drawn(together, j)                  # the same tiles at another carrier
    rt.seed = 7                                                          # another seed draws other tiles
    other = rt.trace(TX, rx, 3.5e9)
    assert any(_drawn(other, j) != _drawn(together, j) for j in some)


def test_visibility_in_pieces_gives_the_same_answers(town, users, monkeypatch):
    rt = R.RayTracer(town)
    a = np.repeat(TX[None], len(users), 0)
    whole = rt._blocked(a, users)
    monkeypatch.setattr(R.RayTracer, "_SEGMENTS_AT_ONCE", 7)
    np.testing.assert_array_equal(rt._blocked(a, users), whole)
    np.testing.assert_array_equal(rt._blocked(TX[None], users), whole)    # one start for every segment
    assert whole.any() and not whole.all()


def _fake_paths(powers, kinds):
    """Just what :func:`prune_paths` reads: power of each path (one receiver per row)."""
    pw = np.asarray(powers, float)
    a = np.zeros(pw.shape + (2, 2), complex)
    a[..., 0, 0] = np.sqrt(2 * pw)                                       # prune_paths: 0.5 |a|^2 over both pols
    return types.SimpleNamespace(a=a, kind=np.asarray(kinds), valid=pw > 0)


def _power(p):
    return np.where(p.valid, 0.5 * np.sum(np.abs(p.a) ** 2, axis=(-2, -1)), 0.0)


def test_pruning_keeps_the_drawn_scattered_power():
    S, L, D = R.KIND_SCATTERING, R.KIND_LOS, R.KIND_DIFFRACTION
    powers = [[1.0, 0.5, 0.2, 0.1, 0.1, 0.1, 0.1],            # some scattering paths are kept
              [1.0, 0.5, 0.08, 0.06, 0.06, 0.06, 0.06],       # none would be: together they beat the weakest kept
              [1.0, 0.5, 0.05, 0.01, 0.01, 0.01, 0.0]]        # none would be, and together they are weaker
    kinds = [[L, D, S, S, S, S, S], [L, D, D, S, S, S, S], [L, D, D, S, S, S, -1]]
    p = prune_paths(_fake_paths(powers, kinds), max_paths=3, keep_scattered_power=True)
    got, k = _power(p), np.asarray(kinds)
    scat = lambda x, r: x[r][k[r] == S].sum()
    before = _power(_fake_paths(powers, kinds))
    assert p.valid.sum(1).tolist() == [3, 3, 3]
    assert scat(got, 0) == pytest.approx(scat(before, 0), rel=1e-12)            # 0.2 kept, scaled to 0.6
    assert got[0, 2] == pytest.approx(0.6, rel=1e-12)
    np.testing.assert_array_equal(p.a[:, :2], _fake_paths(powers, kinds).a[:, :2])     # other paths as they were
    assert scat(got, 1) == pytest.approx(0.24, rel=1e-12) and not p.valid[1, 2]  # the 0.08 diffraction makes way
    assert p.valid[1, :2].all() and p.valid[1, 3:].sum() == 1
    assert scat(got, 2) == 0.0 and p.valid[2, :3].all()                          # 0.03 < 0.05: no change
    # without the option, plain pruning
    q = prune_paths(_fake_paths(powers, kinds), max_paths=3)
    assert scat(_power(q), 0) == pytest.approx(0.2) and scat(_power(q), 1) == 0.0


def test_library_files_record_the_draw_and_trace_again_the_same(town, tmp_path):
    bs = np.array([[-45.0, -45.0, 60.0], [45.0, 45.0, 55.0]])
    g = atlas.user_grid(town, 50.0, spacing=10.0)
    s = atlas.trace_scenario("drawn", town, {"bs": atlas.DeviceSet("bs", bs, "bs")}, {"grid": g}, [3.5e9, 28e9],
                             max_depth=2, scattering=True, tiles_per_user=32, max_paths=16,
                             meta=dict(city="Testville", country="Nowhere", continent="Europe", environment="urban"))
    assert s.tracer["tiles_per_user"] == 32 and s.meta["pruning"]["keep_scattered_power"] is True
    assert atlas.LIBRARY_TRACER["tiles_per_user"] == 400
    path = s.save(tmp_path / "drawn")
    s2 = atlas.load(path)
    assert s2.make_tracer().tiles_per_user == 32
    # all carriers traced together (the geometry kept between them) = each carrier on its own
    s2.retrace(28e9)
    for t in range(2):
        a, b = s.paths("bs", "grid", 28e9, t), s2.paths("bs", "grid", 28e9, t)
        np.testing.assert_array_equal(a.n_paths, b.n_paths)
        np.testing.assert_allclose(a.path_gain()[a.valid], b.path_gain()[b.valid], rtol=1e-6)
        assert (a.kind[a.valid] == R.KIND_SCATTERING).any()
    # the community check traces links again with the stored draw and pruning
    rep = community.check_upload(path, links=20, seed=1)
    assert rep["ok"], community.format_report(rep)
    assert rep["retrace"]["worst_db"] < 1e-6
    # files without the setting keep today's tiles
    old = atlas.trace_scenario("old", town, {"bs": atlas.DeviceSet("bs", bs, "bs")}, {"grid": g}, [3.5e9],
                               max_depth=1, scattering=True, max_paths=16)
    assert "tiles_per_user" not in old.tracer and "keep_scattered_power" not in old.meta["pruning"]
    assert old.make_tracer().tiles_per_user is None


def test_covered_tiles_are_those_of_every_tile_against_every_face():
    """Overlapping, touching and turned buildings: the pairs of coplanar faces miss no tile that lies on a lower face."""
    rng = np.random.default_rng(4)
    scene = pg.Scene()
    for _ in range(25):
        a, (x, y), (w, d) = rng.choice([0.0, 0.3]), rng.integers(-6, 6, 2) * 5.0, rng.integers(1, 4, 2) * 5.0
        c, s = np.cos(a), np.sin(a)
        corners = np.array([[x, y], [x + w, y], [x + w, y + d], [x, y + d]])
        scene.add_building(corners @ np.array([[c, s], [-s, c]]), height=float(rng.choice([6.0, 9.0])))
    rt = R.RayTracer(scene, tile_size=2.0)
    c, _, nrm, _ = rt._tiles()
    own, F = rt.faces.tri_face[rt._tile_tri], rt.faces
    want = np.zeros(len(c), bool)
    for f in range(len(F.normal)):
        on = np.flatnonzero((f < own) & (np.abs(c @ F.normal[f] - F.offset[f]) < 2e-3) & (np.abs(nrm @ F.normal[f]) > 1 - 1e-6))
        want[on[rt._inside_face(np.full(len(on), f), c[on])]] = True
    assert 0 < want.sum() < len(want)
    for most in (500_000, 7):                                    # all at once, and in small parts
        assert np.array_equal(rt._tiles_covered(np.arange(len(c)), max_checks=most), want)
