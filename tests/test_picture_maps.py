"""The mean of several height maps of Mars that come from pairs of pictures (made-up maps on the disk instead of the public ones)."""
import dataclasses
import json
import math
import urllib.error
import warnings
from pathlib import Path

import numpy as np
import pytest

from propagon import picture_maps as pm
from propagon import planets as pp
from propagon import surface
from propagon.terrain import MapProjection
from test_planets import write_map

R = pp.MARS.radius
KEYS = {1024: 1, 2057: R, 2058: R, 3075: 17, 3078: 10.6, 3088: 0.0}
HERE = (10.6, -100.5)
FOLDER = pm._COLLECTIONS["mars"].folder


def smooth(rng, n, *bands):
    """Random heights: ``(rms in m, shortest wavelength, longest wavelength in cells)`` of each part."""
    f, z = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]), np.zeros((n, n))
    for rms, short, long in bands:
        part = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((n, n))) * ((f < 1 / short) & (f > 1 / long)), (n, n))
        z += part * rms / part.std()
    return z


def ground(hills, half):
    """The true heights at ``2 half + 1`` points each way, 20 m apart around the place, which lies between the pixels."""
    z = np.flipud(hills)[209 - half:211 + half, 209 - half:211 + half]
    return (z[:-1, :-1] + z[1:, :-1] + z[:-1, 1:] + z[1:, 1:]) / 4


@pytest.fixture(scope="module")
def bucket(tmp_path_factory):
    """Eight maps of the same hills, each with its own noise, place, height and slope; number 3 is much worse than the others. Others do not cover the place."""
    root, rng, n = tmp_path_factory.mktemp("bucket"), np.random.default_rng(5), 420
    x0, y0 = (float(v) for v in MapProjection(dict(keys=KEYS)).to_map(*HERE))
    hills = smooth(rng, n, (25.0, 40, 400), (3.0, 15, 40))
    east, north = np.array([0, 60, -60, 20, -20, 40, -40, 0]), np.array([0, 0, 40, 60, -60, 0, 20, -20])
    pictures = [f"P{i:02d}_00000{i}_{1906 + i % 3}_XN_10N100W" for i in range(9)]
    names = []
    for i in range(8):
        name = f"{pictures[i]}__{pictures[i + 1]}"
        names.append(name)
        at = root / FOLDER / name
        at.mkdir(parents=True)
        ramp = np.linspace(-1, 1, n)
        z = np.roll(hills, (round(-north[i] / 20), round(east[i] / 20)), (0, 1)) + smooth(rng, n, (14.0 if i == 3 else 3.0, 3, 12)) + (i - 25 / 7) * (10 * ramp + 3) - 2000
        x, y = x0 - n * 10.0, y0 + n * 10.0
        write_map(at / f"{name}-DEM-geoid-adj.tif", z, x, y, 20.0, KEYS, tile=64)
        d = math.degrees(n * 9.9 / R)
        box = [[HERE[1] + a * d, HERE[0] + b * d] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
        shape = {"type": "MultiPolygon", "coordinates": [[[[0, 0], [1, 0], [0, 1]]], [box]]} if i == 5 else {"type": "Polygon", "coordinates": [box]}
        (at / f"{name}.json").write_text(json.dumps({"geometry": shape}), encoding="utf-8")
        (at / f"{name}-FINAL_geodiff-diff.csv").write_text(f"# Max difference:  9 meters\n# StdDev of difference:    {4 + i / 10} meters\n", encoding="utf-8")
    beside = names[0].replace("00000", "00001")                            # its outline lies 1 degree further east
    (root / FOLDER / beside).mkdir()
    (root / FOLDER / beside / f"{beside}.json").write_text(json.dumps({"geometry": {"type": "Polygon", "coordinates": [[[a + 1, b] for a, b in box]]}}), encoding="utf-8")
    far = [n.replace("10N100W", "10N103W") for n in names[:2]] + [n.replace("_19", "_21").replace("10N", "30N") for n in names[:2]]
    return root, hills, names, [beside, names[1].replace("00000", "00002"), *far]


@pytest.fixture
def maps(bucket, monkeypatch, tmp_path):
    root, hills, names, others = bucket
    listed, asked = sorted(names + others), []

    def get(url, first=None):
        asked.append(url)
        if "list-type" in url:                                             # two names on each page
            start, page = url.split("&prefix=")[1].split("&")[0][len(FOLDER):], int(url.split("token=")[1]) if "token=" in url else 0
            some = [n for n in listed if n.startswith(start)]
            return ("".join(f"<CommonPrefixes><Prefix>{FOLDER}{n}/</Prefix></CommonPrefixes>" for n in some[2 * page:2 * page + 2])
                    + (f"<NextContinuationToken>{page + 1}</NextContinuationToken>" if len(some) > 2 * page + 2 else "")).encode()
        if not Path(url).exists():
            raise urllib.error.HTTPError(url, 404, "not there", None, None)
        return Path(url).read_bytes()[:first]
    monkeypatch.setattr(pm, "_BUCKET", f"{root}/")
    monkeypatch.setattr(pm, "_get", get)
    # the global map: the same land without its small hills, 200 m apart
    x0, y0 = (float(v) for v in MapProjection(dict(keys=KEYS)).to_map(*HERE))
    coarse = hills[:420, :420].reshape(42, 10, 42, 10).mean((1, 3)) - 2000 + 40
    write_map(tmp_path / "global.tif", np.pad(coarse, 60, "symmetric"), x0 - 81 * 200.0, y0 + 81 * 200.0, 200.0, KEYS)
    monkeypatch.setattr(pp, "HEIGHT_MAPS", {"rest": pp.HeightMap("mars", 200.0, str(tmp_path / "global.tif"), "the whole of Mars", "nobody")})
    monkeypatch.setitem(pm._COLLECTIONS, "mars", dataclasses.replace(pm._COLLECTIONS["mars"], laser="rest"))
    return dict(cache_dir=tmp_path / "cache"), hills, names, others, asked


def test_maps_that_cover_a_place(maps):
    cache, _, names, others, asked = maps
    q = pm._COLLECTIONS["mars"]
    assert pm._names(q, cache["cache_dir"]) == tuple(sorted(names + others))
    n = len(asked)
    assert pm._names(q, cache["cache_dir"]) == tuple(sorted(names + others)) and len(asked) == n      # from the disk
    assert set(pm._near(q, names + others, *HERE, 4000)) == set(names + others[:2])            # those with other places in their names are not looked at
    assert pm._near(q, ["a__b"], *HERE, 4000) == []
    found = pm.find_maps("mars", *HERE, 4000, **cache)
    assert {m.name for m in found} == set(names) and found[0].name == names[0] and found[0].laser_rms == 4.0 and found[0].spacing == 20
    assert found[1].name == names[2]                                       # the second best has a picture of the best one
    assert len(pm.find_maps("mars", *HERE, most=3, **cache)) == 3
    assert pm.find_maps("mars", *HERE, 9000, **cache) == []                # no map is that large
    with pytest.raises(ValueError, match="no maps from pairs of pictures of Moon"):
        pm.find_maps("moon", *HERE, **cache)


def test_the_mean_of_several_maps(maps, monkeypatch):
    cache, hills, names, _, _ = maps
    a = pm.average_maps("mars", *HERE, 4000, **cache)
    assert a.z.shape == (205, 205) and a.x[102] == 0 and a.x[1] - a.x[0] == 20 and (a.count >= 6).all() and a.spacing == 20
    assert names[3] not in {m.name for m in a.maps} and len(a.maps) == 7    # the bad one
    place = {m.name: (m.east, m.north) for m in a.maps}
    assert np.allclose(np.subtract(place[names[1]], place[names[2]]), (120, -40), atol=6)
    off = a.z - ground(hills, 102)
    assert off.std() < 0.6 and a.noise == pytest.approx(3 / 7 ** 0.5, rel=0.15)
    monkeypatch.setattr(pm, "find_maps", None)                             # the second time from the disk
    b = pm.average_maps("mars", *HERE, 4000, **cache)
    assert (b.z == a.z).all() and b.maps == a.maps and b.noise == a.noise and (b.count == a.count).all()
    at = pp.travel(pp.MARS, HERE, np.array([0.0, 45, 90, 180, 270]), np.array([0.0, 200 * 2 ** 0.5, 400, 1000, 2500]))
    z = a.heights(*at)
    assert np.allclose(z[:4], [a.z[102, 102], a.z[112, 112], a.z[102, 122], a.z[52, 102]], atol=0.01) and np.isnan(z[4])
    for file in cache["cache_dir"].glob("*.npz"):                          # a damaged file is made again
        file.write_bytes(b"PK")
    with pytest.raises(TypeError):
        pm.average_maps("mars", *HERE, 4000, **cache)


def test_more_maps_are_read_where_the_first_ones_are_not_enough(maps, monkeypatch):
    cache, _, names, _, _ = maps
    read, heights = [], pp._heights

    def look(source, lat, *a):
        read.append((Path(str(source)).parent.name, lat.shape))
        return heights(source, lat, *a)
    monkeypatch.setattr(pp, "_heights", look)
    a = pm.average_maps("mars", *HERE, 4000, most=2, **cache)
    some, whole = ({n for n, s in read if n in names and (s[0] < 30) == few} for few in (True, False))
    assert len(some) == len(names) - 4 and some < whole                    # four at once, of the others first a few heights to find their gaps
    assert len(a.maps) == 2 and names[3] not in {m.name for m in a.maps}


def test_a_mean_with_maps_that_did_not_answer_is_not_kept(maps, monkeypatch):
    cache, _, names, _, _ = maps
    heights = pp._heights

    def slow(source, *a):
        if names[1] in str(source):
            raise TimeoutError("no answer")
        return heights(source, *a)
    with monkeypatch.context() as m:
        m.setattr(pp, "_heights", slow)
        a = pm.average_maps("mars", *HERE, 4000, **cache)
    b = pm.average_maps("mars", *HERE, 4000, **cache)
    assert {m.name for m in b.maps} - {m.name for m in a.maps} == {names[1]}


def test_no_answer_is_not_taken_for_no_map(monkeypatch):
    def answer(code):
        def urlopen(request, timeout):
            raise urllib.error.HTTPError(request.full_url, code, "", {}, None)
        return urlopen
    q = pm._COLLECTIONS["mars"]
    monkeypatch.setattr(pm.time, "sleep", lambda s: None)
    monkeypatch.setattr(pm.urllib.request, "urlopen", answer(404))
    assert pm._laser_rms(q, "a") == math.inf and not pm._covers(q, "a", *HERE)
    monkeypatch.setattr(pm.urllib.request, "urlopen", answer(503))
    for ask in (lambda: pm._laser_rms(q, "a"), lambda: pm._covers(q, "a", *HERE)):
        with pytest.raises(OSError, match="no answer"):
            ask()


def test_maps_of_flat_land_stay_where_they_are():
    rng, n = np.random.default_rng(7), 365
    g, inner = (np.arange(n) - n // 2) * 20.0, (slice(60, -60),) * 2
    noise = [(pm.PictureMap(f"{i}__{i + 9}", "", 20.0, 4.0), smooth(rng, n, (2.0, 3, 15))) for i in range(5)]
    a = pm._mean(pp.MARS, pm._COLLECTIONS["mars"], *HERE, noise, g, inner, 8, 600.0)
    assert len(a.maps) == 5 and all(m.east == m.north == 0 for m in a.maps) and a.z.std() < 0.5


def test_the_mean_as_source_of_heights_lines_and_skylines(maps):
    cache, hills, _, _, _ = maps
    T = pp.fetch_heights("mars", *HERE, 6000, source="mars-20m", flat=False, **cache)
    assert T.z.shape == (301, 301) and "Context Camera" in T.source
    rough = pp.fetch_heights("mars", *HERE, 6000, spacing=20, flat=False, **cache)
    fine, coarse = (np.std(q.z - ground(hills, 150)) for q in (T, rough))
    assert fine < 0.6 and coarse > 2.5
    x, z = pp.fetch_profile("mars", HERE, azimuth=90.0, length=3000, source="mars-20m", **cache)
    assert x[1] - x[0] == 20 and np.std(z - T.z[150, 150:301] - T.z.mean()) < 1.5
    with pytest.warns(RuntimeWarning, match="mean of the 20 m maps does not cover 8[89] % of these places"):
        wide = pp.fetch_heights("mars", *HERE, 12000, spacing=40, source=pm.average_maps("mars", *HERE, 4000, **cache), flat=False, **cache)
    assert np.isfinite(wide.z).all() and "nobody" in wide.source            # beyond the mean the global map goes on
    edge = np.abs(np.diff(wide.z, axis=1))
    assert edge[:, 99:102].max() < 1.5 * edge.max()
    look = dict(height=5.0, azimuths=24, reach=9000.0, **cache)
    assert np.allclose(pp.skyline("mars", *HERE, source="mars-20m", **look)[1], pp.skyline("mars", *HERE, source=["mars-20m", None], **look)[1])
    with pytest.raises(ValueError, match="covers 9 km"):
        pp.fetch_heights("mars", *HERE, 9000, source="mars-20m", **cache)
    with pytest.raises(ValueError, match="unknown height map 'mars-20m'"):
        pp.fetch_heights("moon", *HERE, 4000, source="mars-20m", **cache)


def test_many_lines_share_one_mean(monkeypatch):
    made, x = [], np.arange(-4200, 4201, 20.0)
    z = 5 * np.sin(x / 300)[None] * np.cos(x / 500)[:, None]

    def mean(world, lat, lon, size, **_):
        made.append(size)
        return pm.AverageMap("mars", lat, lon, 20.0, x, x.copy(), z, np.ones(z.shape, int), (), 1.0, "nobody")
    monkeypatch.setattr(pm, "average_maps", mean)
    lines = surface.ground_lines("mars", 4.5, 135.62, 433e6, length=1500, azimuths=6, starts=((0, 0), (1000, 0)), source="mars-20m", detail=0.3)
    assert made == [4000.0] and len(lines.loss_db) == 12                    # 2 km to each side of the middle between both masts


def test_noise_is_taken_out_of_a_mean_but_not_hills():
    rng, n = np.random.default_rng(2), 160
    noise = np.array([smooth(rng, n, (3.0, 3, 15)) for _ in range(6)])
    plain = pm._without_noise(noise.mean(0), noise - noise.mean(0), np.full((n, n), 6))
    assert plain.std() < 0.25 * noise.mean(0).std()
    hills = smooth(rng, n, (30.0, 8, 80))
    kept = pm._without_noise(hills + noise.mean(0), noise - noise.mean(0), np.full((n, n), 6))
    assert np.std(kept - hills) < 1.1 * noise.mean(0).std()
    assert np.allclose(pm._without_noise(hills, np.zeros((3, n, n)), np.full((n, n), 3))[32:-32, 32:-32], hills[32:-32, 32:-32], atol=1e-6)
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None])      # what the maps smear comes back
    smeared = np.fft.irfft2(np.fft.rfft2(hills) * np.exp(-2 * (np.pi * f) ** 2), (n, n))
    back = pm._without_noise(smeared, np.zeros((3, n, n)), np.full((n, n), 3), 1.0)
    assert np.std((back - hills)[32:-32, 32:-32]) < 0.35 * np.std((smeared - hills)[32:-32, 32:-32])


def test_noise_is_taken_out_of_a_single_map():
    rng, n = np.random.default_rng(3), 160
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None])
    noise = np.fft.rfft2(rng.standard_normal((n, n))) * np.sqrt(pm._NOISE)[np.digitize(f, np.geomspace(1.5 / 64, 0.5, 14))]
    noise = np.fft.irfft2(noise * (f > 1 / 80), (n, n))
    noise *= 3.0 / noise.std()
    for height, left in ((0.0, 1.0), (10.0, 2.4), (30.0, 2.7)):              # m; hills are smeared away at the shortest wavelengths
        hills = smooth(rng, n, (height, 25, 120)) if height else np.zeros((n, n))
        assert np.std(pm._without_noise(hills + noise, np.zeros((1, n, n)), np.ones((n, n))) - hills) < left


def test_bent_maps_get_their_long_waves_from_the_laser():
    rng, n = np.random.default_rng(4), 300
    land = smooth(rng, n, (3.0, 100, 290), (1.0, 5, 40))
    laser = smooth(rng, n, (0.5, 75, 290)) + land - smooth(rng, n, (1.0, 5, 40))
    for bend, most, left in ((12.0, 3, 0.45), (12.0, 2, 0.45), (2.0, 3, 0.7), (2.0, 1, 0.85)):          # a single map cannot say how much it is bent
        bent = np.array([smooth(rng, n, (bend, 100, 290)) for _ in range(most)])
        z = bent.mean(0)
        assert (pm._long_waves(land + z, bent - z, 0 * bent, laser, 20.0)[0] - land).std() < left * z.std()
    hills = smooth(rng, n, (40.0, 100, 290))                               # maps that agree are right, here the laser has missed the hills
    some = np.array([smooth(rng, n, (1.0, 100, 290)) for _ in range(3)])
    assert (pm._long_waves(hills + some.mean(0), some - some.mean(0), 0 * some, 0 * hills, 20.0)[0] - hills).std() < 1.5


def test_median_where_some_maps_have_nothing():
    z = np.random.default_rng(5).normal(size=(5, 40, 30))
    z[np.random.default_rng(6).random(z.shape) < 0.4] = np.nan
    z[:, 3, 4], z[0, 5, 6] = np.nan, 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert np.array_equal(pm._median(z), np.nanmedian(z, 0), equal_nan=True)
    assert np.isnan(pm._median(z)[3, 4])


def test_no_steps_at_the_edges_of_maps():
    on = np.ones((200, 150), bool)
    assert np.allclose(pm._fading(on), 1)                                  # the edge of the area is none of the map
    on[:, 90:] = False
    f = pm._fading(on)
    assert (f[:, 90:] == 0).all() and (f[:, :69] == 1).all() and 0 < f[100, 89] < 0.06 and (np.diff(f[100]) <= 0).all() and -np.diff(f[100]).min() < 0.06
