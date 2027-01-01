"""Channel models by name for Mars and the Moon (propagon.scenarios.worlds)."""
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

from propagon import Receiver, Simulation, Transmitter, models, small_hills
from propagon.scenarios import SCENARIOS, get_scenario, worlds
from propagon.simulation import ExtrapolationWarning
from propagon.system import Network, link_budget

NAMES = ("Mars-plains", "Mars-hills", "Moon-pole")
D = np.geomspace(30, 5000, 25)


@pytest.mark.parametrize("name", NAMES)
def test_the_view_gets_rarer_with_distance_and_better_with_height(name):
    s = SCENARIOS[name]()
    p = s.los_probability(D, 1.5, 10.0)
    assert 1 >= p[0] > 0.9 and 0.1 < p[-1] < 0.45 and np.all(np.diff(p) < 0)
    assert np.all(s.los_probability(D, 1.5, 30.0) > p) and np.all(s.los_probability(D, 5.0, 10.0) > p)
    assert s.los_probability(1000.0, 10.0, 1.5) == pytest.approx(s.los_probability(1000.0, 1.5, 10.0))      # the same both ways


@pytest.mark.parametrize("name", NAMES)
def test_loss(name):
    s = get_scenario(name)
    for f in (0.15, 0.9, 2.4, 5.8):
        d3 = np.hypot(D, 8.5)
        free = 32.44 + 20 * np.log10(d3 * f)
        (view, a), (hidden, b) = (s.pathloss(D, d3, 10.0, 1.5, f, q) for q in (True, False))
        assert np.all(hidden >= view) and np.all(np.diff(view) > 0) and np.all(a >= 1) and np.all(b >= 3)
        assert np.all(view > free - 4) and np.all(hidden - free < 90)
    mixed = s.pathloss(D, np.hypot(D, 8.5), 10.0, 1.5, 2.4, np.arange(25) % 2 == 0)[0]
    assert np.allclose(mixed[::2], s.pathloss(D, np.hypot(D, 8.5), 10.0, 1.5, 2.4, True)[0][::2])
    with pytest.warns(ExtrapolationWarning, match="0.15 to 5.8 GHz"):
        s.pathloss(100.0, 100.0, 10.0, 1.5, 28.0, True)


@pytest.mark.parametrize("name", NAMES)
def test_share_of_the_ground_below_a_loss(name):
    """The formulas against the computed links on real ground (docs/world-ground.json)."""
    q = json.loads((Path(__file__).parent.parent / "docs" / "world-ground.json").read_text())[name]["shares"]
    s, d = get_scenario(name), np.array(q["distance_m"])
    for f, by_loss in q["ground"].items():
        p = s.los_probability(d, 1.5, 10.0)
        (a, sa), (b, sb) = (s.excess(d, 10.0, 1.5, float(f), v) for v in (True, False))
        for loss, real in by_loss.items():
            phi = np.vectorize(NormalDist().cdf)
            share = p * phi((float(loss) - a) / sa) + (1 - p) * phi((float(loss) - b) / sb)
            assert np.sqrt(np.mean((share - np.array(real)) ** 2)) < 0.07


@pytest.mark.parametrize("name", NAMES)
def test_links_and_networks(name):
    ds = {"LOS": [], "NLOS": []}
    for k in range(60):
        ch = Simulation(name, fc=2.4e9, seed=k).run(Transmitter(position=np.array([0, 0, 10.0])), Receiver(position=np.array([2000.0, 50.0, 1.5])))
        ds[ch.state].append(np.log10(ch.rms_delay_spread()))
    for state, v in ds.items():             # the paths have the spread that the table says
        q = get_scenario(name).params(state, 2.4, 2000, 1.5, 10)
        assert len(v) > 10 and abs(np.median(v) - q.mu["DS"]) < 0.5 * q.sigma["DS"]
    net = Network.hexagonal(isd=2000, n_rings=1, scenario=name, h_bs=10.0, fc=2.4e9)
    ues = net.drop_ues(per_cell=10, seed=1)
    assert not ues.indoor.any()                         # no houses of 4 to 8 floors out there
    lb = link_budget(net, ues, seed=2)
    assert np.isfinite(lb.pathloss_db).all()


def test_which_model_fits_a_place(monkeypatch):
    class Map:
        relief = 3.0
    monkeypatch.setattr(small_hills, "add_small_hills", lambda *a, **k: Map)
    assert worlds.name_for("mars", 4.5, 135.6) == "Mars-plains"
    Map.relief = 20.0
    assert worlds.name_for("mars", -5.0, 137.8) == "Mars-hills"
    assert worlds.name_for("moon", -89.5, 120.0) == "Moon-pole"
    with pytest.raises(ValueError, match="south pole"):
        worlds.name_for("moon", 20.0, 30.0)


def test_a_model_of_your_own_on_top():
    @models.channel_model("Near my base", like="Mars-hills")
    class Base:
        def line_of_sight(self, link):
            return np.exp(-link.distance_2d / 900)
    try:
        assert models.check("Near my base").ok
    finally:
        models.remove("Near my base")


@pytest.mark.parametrize("fields", [False, True])
def test_who_stands_in_a_hollow_is_hidden_from_several_masts(fields):
    net = Network.hexagonal(isd=1500, n_rings=1, sectors=1, scenario="Mars-hills", h_bs=10.0, fc=2.4e9)
    ues = net.drop_ues(n=6000, seed=1)
    lb = link_budget(net, ues, seed=2, spatial_consistency=fields)
    d = np.linalg.norm(ues.position[:, None, :2] - np.array([c.position[:2] for c in net.cells])[None], axis=2)
    p = get_scenario("Mars-hills").los_probability(d, 1.5, 10.0)
    hidden = (~lb.los).all(1).mean()
    assert abs(lb.los.mean() - p.mean()) < (0.06 if fields else 0.02)          # each mast by itself stays as it was
    assert hidden > 1.5 * np.prod(1 - p, 1).mean()
