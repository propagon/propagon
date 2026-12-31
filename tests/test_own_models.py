"""Channel models of your own (propagon.models)."""
import copy
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

import propagon as pg
from propagon import models
from propagon.config import main, run_config
from propagon.models import ModelError, channel_model, check, path_model, rays, tracer
from propagon.system import Network, SystemSimulation, link_budget, rt_link_budget, rt_users

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = 299_792_458.0


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setenv(models.ENV, "")
    yield
    for n in list(models._CHANNEL) + list(models._PATHS):
        models.remove(n)
    models._LOADED.clear()


def harbour(**kw):
    @channel_model("Harbour", like="UMa", source="test", frequency_ghz=(3, 4), **kw)
    class Harbour:
        def line_of_sight(self, link):
            return np.exp(-link.distance_2d / 400)

        def path_loss(self, link):
            n = np.where(link.los, 21.0, 33.0)
            return 32.4 + n * np.log10(link.distance_3d) + 20 * np.log10(link.frequency_ghz), np.where(link.los, 3.0, 7.0)

        def parameters(self, link):
            return dict(DS=(-7.2, 0.0), n_clusters=9) if link.state == "LOS" else {}
    return Harbour


def link(name, seed=1, x=60.0, **kw):
    return pg.Simulation(name, fc=3.5e9, seed=seed, **kw).run(pg.Transmitter(position=np.array([0, 0, 25.0])), pg.Receiver(position=np.array([x, 10, 1.5])))


def network(name, seed=2):
    net = Network.hexagonal(isd=300, n_rings=1, sectors=3, scenario=name, fc=3.5e9, bandwidth=20e6)
    return link_budget(net, net.drop_ues(per_cell=4, seed=seed), seed=seed)


@pytest.mark.parametrize("like", ["UMa", "UMi", "RMa", "InH-Office-Open", "3D-UMa", "M.2412-UMa_A", "M.2135-UMi", "Dresden-UMa"])
def test_a_model_that_changes_nothing_gives_the_numbers_of_the_standard_model(like):
    fc = 2.6e9

    @channel_model("Copy", like=like)
    class Same:
        def parameters(self, link):
            return {}
    a, b = ([pg.Simulation(n, fc=fc, seed=s).run(pg.Transmitter(position=np.array([0, 0, 25.0])), pg.Receiver(position=np.array([50.0, 9, 1.5]))) for s in range(3)]
            for n in (like, "Copy"))
    for p, q in zip(a, b):
        assert p.state == q.state and np.array_equal(p.coeff, q.coeff) and np.array_equal(p.delays, q.delays)
    if like in ("UMa", "UMi", "RMa"):
        assert np.array_equal(network(like).coupling_db, network("Copy").coupling_db)


def test_the_simulators_use_the_formulas():
    harbour()
    lb = network("Harbour")
    geo = lb.network.geometry(lb.ues.position)
    n = np.where(lb.los, 21.0, 33.0)
    assert np.allclose(lb.pathloss_db, 32.4 + n * np.log10(geo["d3d"]) + 20 * np.log10(3.5))
    c = [link("Harbour", s) for s in range(40)]
    los = [x for x in c if x.state == "LOS"]
    assert 20 < len(los) < 40                                       # exp(-61 / 400) = 0.86
    assert all(np.isclose(x.lsp["DS"], 10 ** -7.2) for x in los)
    m = pg.coverage_map([pg.Site([0, 0, 25.0])], np.arange(50, 500, 50.0), np.array([0.0]), fc=3.5e9, method="3gpp", scenario="Harbour", seed=1)
    d = np.hypot(np.arange(50, 500, 50.0), 23.5)
    assert np.allclose(-m.gain_db[0, 0], 32.4 + np.where(m.los[0, 0], 21, 33) * np.log10(d) + 20 * np.log10(3.5))


def test_only_the_loss_keeps_the_shadowing_of_the_standard_model():
    @channel_model("Loss", like="UMi")
    class Loss:
        def path_loss(self, link):
            return 40 + 30 * np.log10(link.distance_3d)
    a, b = (pg.get_scenario(n).pathloss(np.array([50.0, 80]), np.array([51.0, 81]), 10.0, np.array([1.5, 1.5]), 3.5, np.array([True, False]))[1] for n in ("Loss", "UMi"))
    assert np.array_equal(a, b)
    assert hasattr(pg.get_scenario("M.2135-UMi"), "pathloss_xy")    # this law must give way
    channel_model("Loss", like="M.2135-UMi")(Loss)
    assert not hasattr(pg.get_scenario("Loss"), "pathloss_xy")
    assert np.isclose(link("Loss").loss_db[0] + link("Loss").lsp["SF"], 40 + 30 * np.log10(np.linalg.norm([60, 10, 23.5])))


def test_copies_and_pickles_and_options():
    harbour(station_height=12.0, los_correlation_m=7.0)
    sc = pg.get_scenario("Harbour")
    assert sc.h_bs_default == 12 and sc.los_corr_dist == 7 and repr(sc) == "<Scenario Harbour>"
    sc.los_corr_dist = 3.0
    for q in (copy.copy(sc), pickle.loads(pickle.dumps(sc))):
        assert q.los_corr_dist == 3 and q.pathloss(100.0, 103.0, 25.0, 1.5, 3.5, True) == sc.pathloss(100.0, 103.0, 25.0, 1.5, 3.5, True)
    assert pg.get_scenario("Harbour").los_corr_dist == 7


def test_further_features_take_the_tables_of_the_standard_model():
    harbour()
    from propagon.consistency import atoa_params, ssf_corr_dist
    a, b = pg.get_scenario("Harbour"), pg.get_scenario("UMa")
    assert ssf_corr_dist(a, "NLOS") == ssf_corr_dist(b, "NLOS") and atoa_params(a) == atoa_params(b)
    link("Harbour", near_field="3gpp", spherical_waves=True)


def test_a_complete_scenario_of_your_own():
    from propagon.scenarios import UMi

    @channel_model("Mine")
    class Mine(UMi):
        name = "Mine"

        def los_probability(self, d2d_out, h_ut, h_bs=None):
            return np.ones(np.shape(d2d_out))
    assert network("Mine").los.all() and check("Mine").ok


def test_names():
    for bad in ("UMa", "Freespace", "InF-SH-300x150", "", " x", "a/b", "a.json"):
        with pytest.raises(ModelError):
            channel_model(bad)(type("M", (), dict(line_of_sight=lambda s, link: 1.0)))
    with pytest.raises(ModelError, match="at least one"):
        channel_model("Empty")(type("M", (), {}))
    with pytest.raises(ValueError, match="unknown scenario"):
        channel_model("Odd", like="nothing")(type("M", (), dict(line_of_sight=lambda s, link: 1.0)))
    assert "Odd" not in pg.SCENARIOS and "Empty" not in pg.SCENARIOS
    harbour()
    harbour()                                                       # the same name again replaces it
    assert models.names() == ["Harbour"] == models.names("channel")
    models.remove("Harbour")
    with pytest.raises(ValueError, match="unknown scenario"):
        pg.get_scenario("Harbour")


@pytest.mark.parametrize("method, answer, words", [
    ("line_of_sight", lambda k: 1.4, "from 0 to 1"),
    ("line_of_sight", lambda k: np.ones(3), "one number per link"),
    ("line_of_sight", lambda k: 1.0 if k.distance_2d < 50 else 0.0, "truth value"),
    ("path_loss", lambda k: np.nan * k.distance_2d, "not a number"),
    ("path_loss", lambda k: (100.0, -1.0), "0 dB or more"),
    ("path_loss", lambda k: 100 + 30 * np.log10(k.distance_3d) + (0 if np.all(k.los) else 20), "np.where"),
    ("parameters", lambda k: [1], "dict"),
    ("parameters", lambda k: dict(DS=100e-9), "mean and a standard deviation"),
    ("parameters", lambda k: dict(DS=(100e-9, 0.1)), "logarithm of seconds"),
    ("parameters", lambda k: dict(ASA=(40, 0.1)), "logarithm of degrees"),
    ("parameters", lambda k: dict(SF=(0, 4)), "path_loss"),
    ("parameters", lambda k: dict(clusters=4), "does not know"),
    ("parameters", lambda k: dict(n_clusters=4.5), "not possible"),
    ("parameters", lambda k: dict(correlations=dict(DS_XX=0.4)), "correlations need"),
    ("parameters", lambda k: dict(correlation_distances=dict(DS=0)), "above 0"),
])
def test_the_check_names_the_mistake(method, answer, words):
    channel_model("Wrong")(type("M", (), {method: lambda self, link: answer(link)}))
    c = check("Wrong")
    assert not c.ok and words in str(c), str(c)


def test_the_check_finds_random_numbers_and_passes_a_good_model():
    harbour()
    c = check("Harbour")
    assert c.ok and not c.remarks and any("network" in d for d in c.done), str(c)
    rng = np.random.default_rng(0)
    channel_model("Dice")(type("M", (), dict(path_loss=lambda s, link: 90 + 20 * np.log10(link.distance_3d) + rng.normal())))
    assert not check("Dice").ok
    channel_model("Loud")(type("M", (), dict(path_loss=lambda s, link: 10 + 10 * np.log10(link.distance_3d))))
    c = check("Loud")
    assert c.ok and "less than in free space" in str(c)


def test_frequency_range_warns():
    harbour()
    with pytest.warns(pg.simulation.ExtrapolationWarning, match="3 to 4 GHz"):
        pg.Simulation("Harbour", fc=6e9, seed=1).run(pg.Transmitter(position=np.array([0, 0, 25.0])), pg.Receiver(position=np.array([60.0, 0, 1.5])))


# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
def ground(tx, rx, fc, rng, gamma=-1.0):
    """The direct path and the one over perfectly conducting ground."""
    image = rx * [1, 1, -1]
    v = np.array([rx - tx, image - tx])
    d = np.linalg.norm(v, axis=1)
    back = np.array([tx - rx, (tx * [1, 1, -1]) - rx])
    g = -20 * np.log10(4 * np.pi * d * fc / C)
    return rays(g, d / C, v, back, los=[True, False])


def test_paths_equal_the_ray_tracer():
    path_model("Ground")(ground)
    tx, rx = np.array([0, 0, 10.0]), np.array([[50, 20, 1.5], [-120, 5, 2.0]])
    v = np.array([[3.0, 1, 0], [0, -9, 0]])
    p = tracer("Ground").trace(tx, rx, 3.5e9, rx_velocity=v)
    s = pg.Scene([], ground_material="metal") if "ground_material" in pg.Scene.__init__.__code__.co_varnames else pg.Scene([])
    q = pg.RayTracer(s, max_depth=1).trace(tx, rx, 3.5e9, rx_velocity=v)
    assert p.valid.shape == q.valid.shape == (2, 2) and np.array_equal(p.kind, q.kind)
    for k in ("delay", "dod", "doa", "doppler"):
        assert np.allclose(getattr(p, k), getattr(q, k), atol=1e-6 if k == "doppler" else 1e-9), k
    assert np.allclose(p.a[:, 0], q.a[:, 0], atol=1e-12)            # the line of sight, both polarizations and the sign
    assert np.array_equal(p.los(), [True, True])


def test_paths_in_a_network_and_on_a_map():
    @path_model("Direct")
    def direct(tx, rx, fc, rng):
        d = np.linalg.norm(rx - tx)
        return rays([-20 * np.log10(4 * np.pi * d * fc / C)], [d / C], [rx - tx], [tx - rx], los=True)
    net = Network.from_sites([pg.Site([0, 0, 10.0]), pg.Site([200, 0, 10.0])], fc=3.5e9, bandwidth=20e6)
    ues = rt_users(n=6, area=((20, 180), (-60, 60)), seed=1)
    a = rt_link_budget(net, ues, tracer=tracer("Direct"))
    b = rt_link_budget(net, ues, tracer=pg.RayTracer(pg.Scene([]), max_depth=0, ground=False))
    assert np.allclose(a.coupling_db, b.coupling_db, atol=1e-6) and a.los.all()
    from propagon.system import RTNetworkChannel
    r = SystemSimulation(a, channel=RTNetworkChannel(a), n_slots=40, seed=1).run()
    assert r.throughput_bps().sum() > 0
    m = pg.coverage_map([pg.Site([0, 0, 10.0])], np.array([30.0, 60]), np.array([0.0]), fc=3.5e9, tracer=tracer("Direct"))
    assert np.allclose(m.gain_db[0, 0], [-20 * np.log10(4 * np.pi * np.hypot(x, 8.5) * 3.5e9 / C) for x in (30, 60)])
    assert check("Direct").ok


def test_path_phases_are_random_but_repeat():
    @path_model("Two")
    def two(tx, rx, fc, rng):
        return rays([-80, -90 + rng.normal()], [1e-6, 2e-6], [[0, 0], [30, 10]], [[180, 0], [90, 5]], xpr_db=8)
    p, q = (tracer("Two", s).trace([0, 0, 10], [[50, 0, 1.5], [60, 0, 1.5]], 3.5e9) for s in (1, 1))
    assert np.array_equal(p.a, q.a) and not np.allclose(np.angle(p.a[0]), np.angle(p.a[1]))
    assert not np.array_equal(p.a, tracer("Two", 2).trace([0, 0, 10], [[50, 0, 1.5], [60, 0, 1.5]], 3.5e9).a)
    assert np.allclose(np.abs(p.a[..., 0, 1]) / np.abs(p.a[..., 0, 0]), 10 ** (-8 / 20))
    one = tracer("Two", 1).trace([0, 0, 10], [60, 0, 1.5], 3.5e9)
    assert np.array_equal(one.a[0], p.a[1])                         # a link does not depend on the others


@pytest.mark.parametrize("fn, words", [
    (lambda tx, rx, fc, rng: rays([-80], [0.0], [rx - tx], [tx - rx], los=True), "faster than light"),
    (lambda tx, rx, fc, rng: rays([-80], [1e-5], [rx - tx], [rx - tx], los=True), "points another way"),
    (lambda tx, rx, fc, rng: rays([-80, -90], [1e-5], [rx - tx], [rx - tx]), "another number"),
    (lambda tx, rx, fc, rng: rays([-80], [1e-5], [[1, 2, 3, 4]], [rx - tx]), "departure"),
    (lambda tx, rx, fc, rng: -80.0, "must return"),
    (lambda tx, rx, fc, rng: rays([-80 + np.random.rand()], [1e-5], [rx - tx], [tx - rx]), "asked for again"),
])
def test_the_check_names_mistakes_in_paths(fn, words):
    path_model("Bad")(fn)
    c = check("Bad")
    assert not c.ok and words in str(c), str(c)


def test_no_paths():
    path_model("None")(lambda tx, rx, fc, rng: rays([], [], [], []))
    p = tracer("None").trace([0, 0, 10], [[50, 0, 1.5]], 3.5e9)
    assert p.n_paths.sum() == 0
    with pytest.raises(ModelError, match="unknown path model"):
        tracer("Other")


# --------------------------------------------------------------------------- #
# files, setups, studies, the command line
# --------------------------------------------------------------------------- #
FILE = '''
import numpy as np
from propagon import models

@models.channel_model("Pier", like="UMa", source="our pier")
class Pier:
    def line_of_sight(self, link):
        return np.ones(np.shape(link.distance_2d))

@models.path_model("Beam")
def beam(tx, rx, fc, rng):
    d = np.linalg.norm(rx - tx)
    return models.rays([-60 - 20 * np.log10(d)], [d / 299792458.0], [rx - tx], [tx - rx], los=True)
'''


@pytest.fixture
def file(tmp_path):
    f = tmp_path / "pier.py"
    f.write_text(FILE)
    return f


def test_files_and_setups(file, tmp_path):
    cfg = dict(simulation=dict(model="3gpp", scenario="Pier", fc=3.5e9), transmitters=[dict(position=[0, 0, 25])],
               receivers=dict(positions=[[2000.0, 0, 1.5]]))
    with pytest.raises(ValueError, match="unknown scenario"):       # a setup never loads a program by itself
        run_config(cfg, write=False)
    assert models.use(file) == ["Pier", "Beam"] == models.use(file)
    assert run_config(cfg, write=False)["summary"]["links"][0]["state"] == "LOS"
    cfg["simulation"].update(model="paths", scenario="Beam")
    assert np.isclose(run_config(cfg, write=False)["summary"]["links"][0]["gain_db"], -60 - 20 * np.log10(np.hypot(2000, 23.5)))
    cfg["simulation"]["model"], cfg["coverage"] = "coverage", dict(method="paths")
    cfg["receivers"] = dict(grid=dict(x=[100, 200, 2], y=[0, 0, 1], z=1.5))
    assert np.isclose(run_config(cfg, write=False)["coverage"].gain_db[0, 0, 0], -60 - 20 * np.log10(np.hypot(100, 23.5)))
    with pytest.raises(FileNotFoundError):
        models.use(tmp_path / "no.py")
    (tmp_path / "e.py").write_text("x = 1\n")
    with pytest.raises(ModelError, match="defines no model"):
        models.use(tmp_path / "e.py")


def test_error_bars_of_maps_with_your_own_models(file):
    models.use(file)
    cfg = dict(simulation=dict(model="coverage", scenario="Pier", fc=3.5e9), transmitters=[dict(position=[0, 0, 25])],
               coverage=dict(method="3gpp", error_bars=True), receivers=dict(grid=dict(x=[100, 300, 5], y=[0, 100, 3], z=1.5)))
    assert "error_bars" in run_config(cfg, write=False)             # with the shadowing of the model
    cfg["simulation"]["scenario"] = "Beam"                          # a model that computes paths claims no accuracy: it has to be given
    cfg["coverage"] = dict(method="paths", error_bars=True, error_sd_db=6.0)
    assert "error_bars" in run_config(cfg, write=False)


def test_another_process_loads_the_file(file):
    models.use(file)
    env = dict(os.environ, PYTHONPATH=ROOT)
    out = subprocess.run([sys.executable, "-c", "import propagon as pg; print(pg.get_scenario('Pier'))"], env=env, capture_output=True, text=True)
    assert out.stdout.strip() == "<Scenario Pier>", out.stderr


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["model", "new", "My town"]) == 0 and (tmp_path / "my_town.py").exists()
    assert main(["model", "new", "My town"]) == 1 and main(["model", "new", "UMa"]) == 1
    assert main(["model", "check", "my_town.py"]) == 0
    assert "My town: ready to use" in capsys.readouterr().out
    assert main(["model", "check", "nothing.py"]) == 1
    (tmp_path / "s.toml").write_text('[simulation]\nmodel = "3gpp"\nscenario = "My town"\n[[transmitters]]\nposition = [0, 0, 25]\n'
                                     '[receivers]\npositions = [[80, 0, 1.5]]\n')
    assert main(["run", "s.toml", "--models", "my_town.py", "--out", "r"]) == 0 and (tmp_path / "r" / "summary.json").exists()


def test_a_study_with_a_model_of_your_own(file):
    from propagon import studies
    from propagon.studies.core import SettingError
    small = dict(spacings_m=[300.0, 600.0], slots=40, repeats=2, processes=2)
    with pytest.raises(SettingError, match="--models"):
        studies.run("spacing", channel_model="Pier", **small)
    models.use(file)
    r = studies.run("spacing", channel_model="Pier", **small)       # in worker processes
    assert any("channel model Pier (our pier)" in a for a in r.assumptions)
    s = studies.run("spacing", **small)
    assert [v.value for v in r.data["both"]] != [v.value for v in s.data["both"]]
