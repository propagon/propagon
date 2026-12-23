"""Drive tests with cells on several carriers, cells that sleep and interference that follows the traffic."""
import math
from collections import Counter

import numpy as np
import pytest

from propagon.stack import ControlConfig, DriveTest, NrCell, RadioTrace, measurement_config, read_message, rrc_message
from propagon.stack.rrc import read_measurements, rsrp_dbm, rsrp_index
from propagon.system.network import Network
from propagon.system.traffic import Packets

HIGH, LOW = NrCell(pci=1, identity=0x10, fc=3.5e9, prbs=273), NrCell(pci=2, identity=0x11, fc=2.6e9, prbs=106, band=41)


def stream(T, users=(0,), direction="DL", mbps=1.0, size=1250, start=0.1, name="x"):
    t = np.arange(start, T - 0.2, 8 * size / (mbps * 1e6))
    n = len(t) * len(users)
    return Packets(np.repeat(users, len(t)), np.tile(t, len(users)), np.full(n, 8.0 * size), np.full(n, math.inf),
                   np.zeros(n, int), [name], direction).sort()


def drive(cells, levels, traffic=None, control=None, **kw):
    """Phones with these levels (frames, cells), which connect at once because they have something to send."""
    T, users = len(levels[0]) * 0.01, range(len(levels))
    n = len(users)
    first = Packets(np.array(users), np.full(n, 0.05), np.full(n, 800.0), np.full(n, math.inf), np.zeros(n, int),
                    ["hello"], "UL")
    traffic = Packets.concat([traffic if traffic is not None else stream(T), first])
    return DriveTest(cells, traffic, {n: 9 for n in traffic.names}, len(levels), T,
                     traces=[RadioTrace(np.asarray(x, float)) for x in levels],
                     control=ControlConfig(inactivity=math.inf, **(control or {})), **kw)


def ramp(*points, T):
    """Levels every 10 ms on straight lines through (time, level) points."""
    t, x = zip(*points)
    return np.interp(np.arange(round(T / 0.01)) * 0.01, t, x)


# --------------------------------------------------------------------------- what phones measure
def test_measurement_configuration_travels():
    c = measurement_config(HIGH, 2.0, 1.0, 0.08, 8, [LOW], (-105, -100), {2: 3, 9: -6}, 0.24)
    sent = rrc_message("DL-DCCH", "rrcReconfiguration", {"measConfig": c}, 0)
    m = read_measurements(read_message("DL-DCCH", sent)[1]["measConfig"])
    assert [m["objects"][k]["arfcn"] for k in (1, 2)] == [LOW.arfcn_dl, HIGH.arfcn_dl]
    assert m["objects"][1]["offsets"] == {2: 3} and m["objects"][2]["offsets"] == {9: -6} and m["filter_k"] == 8
    a3, a5, all_ = (m["reports"][k] for k in (1, 2, 3))
    assert (a3["event"], a3["offset"], a3["hysteresis"], a3["ttt"]) == ("A3", 2.0, 1.0, 0.08)
    assert (a5["event"], a5["thresholds"]) == ("A5", (-105, -100))
    assert (all_["event"], all_["interval"], all_["cells"]) == (None, 0.24, 8)
    assert m["ids"] == {1: (1, 2), 2: (1, 3), 3: (2, 1), 4: (2, 3)}
    # in the other cell the two events change places, everything else stays
    third = NrCell(pci=9)
    m = read_measurements(measurement_config(LOW, 2.0, 1.0, 0.08, 8, [HIGH, third], (-105, -100), {9: 0}, 0.24), m)
    assert m["ids"] == {1: (1, 1), 2: (1, 3), 3: (2, 2), 4: (2, 3)} and m["objects"][2]["offsets"] == {9: 0}
    assert m["objects"][1]["offsets"] == {2: 3}                                       # nobody took it away


def test_rsrp_numbers():
    """TS 38.133 Table 10.1.6.1-1."""
    assert [rsrp_index(x) for x in (-156.1, -156, -140.5, -31.5, -20)] == [0, 1, 16, 125, 126]
    assert rsrp_dbm(rsrp_index(-90.2)) == -90.5


def test_periodic_reports():
    T = 4.0
    n = round(T / 0.01)
    r = drive([HIGH, LOW], [np.c_[np.full(n, -80.0), np.full(n, -90.0)]], control=dict(report_period=0.24)).run()
    kinds = Counter(read_message("UL-DCCH", s.data)[1]["measResults"]["measId"] for s in r.messages()
                    if s.name == "measurementReport")
    connected = r.connections()[0].connected
    assert set(kinds) == {2, 4} and all(abs(k - (T - connected) / 0.24) < 2 for k in kinds.values())
    heard = r.driver.links[0].network.heard
    assert set(heard) == {1, 2} and T - heard[2][1] < 0.3
    assert abs(rsrp_dbm(heard[1][0]) + 80) < 3 and abs(rsrp_dbm(heard[2][0]) + 90) < 3


def test_handover_to_another_carrier():
    """The strong carrier fades away: event A5 sends the phone to the other one, not event A3."""
    T = 9.0
    own = ramp((0, -90), (2, -90), (8, -125), T=T)
    r = drive([HIGH, LOW], [np.c_[own, np.full(len(own), -100.0)]], control=dict(report_period=0.48)).run()
    m, = r.moves()
    assert (m.kind, m.source, m.target) == ("handover", 1, 2) and not r.failures()
    at = own[round(m.left / 0.01)]
    assert -118 < at < -112                                                           # not when LOW was 3 dB better
    phone = r.driver.links[0].phone.measurements
    assert phone["ids"][1] == (1, 1) and phone["ids"][3] == (2, 2)                    # now LOW is the serving carrier
    assert np.isfinite(r.packets()["done"]).all()
    network = r.driver.links[0].network
    assert network.handovers[0][1:3] == (1, 2) and 0 < network.handovers[0][3] - m.arrived < 0.05
    assert network.link.stack.pdcp["DL"][1].stats["integrity_failures"] == 0


def test_offsets_move_the_border():
    """With 6 dB for the neighbour the phone changes earlier; the new cell takes the offset away."""
    T = 8.0
    cells = [NrCell(pci=1), NrCell(pci=2, identity=0x20)]
    a, b = ramp((0, -80), (8, -100), T=T), ramp((0, -100), (8, -80), T=T)
    left = []
    for db in (0, 6):
        t = drive(cells, [np.c_[a, b]])

        def change(test, db=db):
            test.drv.offsets[1] = {2: db}
            for link in test.drv.links:
                link.network.measure_anew()
        t.actions = [(1.0, change)] if db else []
        r = t.run()
        m, = r.moves()
        left.append(m.left)
        assert (m.source, m.target) == (1, 2) and np.isfinite(r.packets()["done"]).all()
    assert left[0] - left[1] == pytest.approx(6 / 5, abs=0.4)                         # they part by 5 dB per second
    assert r.driver.links[0].phone.measurements["objects"][1]["offsets"] == {2: 0}


def test_an_earlier_answer_does_not_complete_a_handover():
    """New measurements, and a handover right behind them: the answer to the first message arrives while the handover
    is being prepared or carried out."""
    for preparation in (0.001, 0.010, 0.050):
        t = drive([NrCell(pci=1), NrCell(pci=2, identity=0x20)], [np.full((300, 2), -80.0)],
                  control=dict(preparation=preparation, offset_db=10.0))       # it does not come back by itself

        def order(test):
            network = test.drv.links[0].network
            here = network.cell.pci
            test.drv.offsets[here] = {3 - here: 1}
            network.measure_anew()
            assert network.prepare(test.cells[2 - here])
        t.actions = [(1.0, order)]
        r = t.run()
        (when, old, new, done), = r.driver.links[0].network.handovers
        m, = r.moves()
        assert (m.source, m.target, m.kind) == (old, new, "handover") and done > m.arrived > when and not r.failures()
        assert np.isfinite(r.packets()["done"]).all()


# --------------------------------------------------------------------------- the radio
def test_two_carriers():
    """Each carrier has the channel that it has alone, and cells of one place are one base station."""
    a, b = (Network.hexagonal(500, 0, fc=f) for f in (3.5e9, 2.6e9))
    kw = dict(n_users=2, duration=3.0, seed=4, speed_kmh=30)
    cells = [NrCell(prbs=51), NrCell(prbs=51, fc=2.6e9, band=41)]
    both = DriveTest([a, b], stream(3.0, (0, 1)), {"x": 9}, cell=cells, **kw)
    alone = DriveTest(a, stream(3.0, (0, 1)), {"x": 9}, cell=cells[0], **kw)
    r, q = both.run(), alone.run()
    n = a.n_cells
    assert len(both.cells) == 2 * n and len({c.pci for c in both.cells}) == 2 * n
    assert len({c.identity >> 4 for c in both.cells}) == a.n_sites and len({c.identity for c in both.cells}) == 2 * n
    assert np.array_equal(r.way(1), q.way(1))
    for c in range(n):
        assert np.allclose(r.sinr_db(0, c), q.sinr_db(0, c))
    shared = np.corrcoef(both.ways[0].gain(0), both.ways[0].gain(n))[0, 1]
    assert abs(shared) < 0.999                                                        # fast fading of its own
    assert np.isfinite(r.packets()["done"]).all()


def test_wide_and_narrow_cells():
    """A cell with 106 resource blocks carries 106/273 of the traffic of one with 273."""
    T, rate = 2.0, []
    n = round(T / 0.01)
    for level in ((-70, -110), (-110, -70)):
        r = drive([HIGH, LOW], [np.tile(np.asarray(level, float), (n, 1))], stream(T, mbps=900, size=30000), load=0.0,
                  scheduler="pf").run()
        rate.append(r.packets()["acked_bits"].sum())
        assert r.load()[50:, int(level[1] == -70)].mean() > 0.99
    assert rate[1] / rate[0] == pytest.approx(106 / 273, rel=0.03)


def test_changing_loads_are_the_same_sum():
    """The SINR with loads per frame is the same as with one load for the whole time."""
    net = Network.hexagonal(500, 0, fc=3.5e9)
    t = DriveTest(net, stream(1.0), {"x": 9}, duration=1.0, load=0.4)
    t._prepare()
    w = t.ways[0]
    steady = [w.sinr(c).copy() for c in range(3)]
    middle = w.mean_sinr(1, 20, 60)
    t.air.vary()
    for c in range(3):
        assert np.allclose(w.sinr(c), steady[c], rtol=1e-6) and w.at(c, 33) == pytest.approx(steady[c][33])
    assert w.mean_sinr(1, 20, 60) == pytest.approx(middle)
    per_cell = DriveTest(net, stream(1.0), {"x": 9}, duration=1.0, load=[0.4, 0.4, 0.0])
    per_cell._prepare()
    assert (per_cell.ways[0].sinr(0) >= steady[0] - 1e-12).all()
    assert per_cell.ways[0].sinr(2) == pytest.approx(steady[2])                       # its own load does not count


def test_traffic_disturbs_the_neighbour():
    """Two phones in two cells of a carrier. The second one starts a download, and the first one gets worse by what
    the formula says; on another carrier nothing happens."""
    T = 3.0
    n = round(T / 0.01)
    x = [np.tile([-80.0, -90.0], (n, 1)), np.tile([-90.0, -80.0], (n, 1))]
    tr = Packets.concat([stream(T, (0,), mbps=1, name="x"),
                         stream(T, (1,), mbps=1500, start=1.5, size=60000, name="y")])
    for other, drop in ((NrCell(pci=2, identity=0x20), 10.0), (LOW, None)):
        t = drive([HIGH, other], x, tr, load=0.0, mutual=True)
        r = t.run()
        s, use = r.sinr_db(0, 0), r.load()
        assert use[100:140, 1].max() < 0.1 and use[200:250, 1].mean() > 0.95
        quiet, loud = s[100:140].mean(), s[200:250].mean()
        if drop is None:
            assert loud == pytest.approx(quiet)
        else:
            assert loud == pytest.approx(drop, abs=0.3) and quiet > 25
            k = 220
            p, noise = 10 ** (x[0][k] / 10), t.ways[0].noise
            assert 10 ** (s[k] / 10) == pytest.approx(p[0] / (use[k - 1, 1] * p[1] + noise))


def test_a_cell_goes_to_sleep():
    """The cell of the phone is switched off without a word: the phone finds the other cell, and when the cell is back
    it returns by a handover. While it sleeps, the cell does not disturb."""
    T = 9.0
    n = round(T / 0.01)
    cells = [NrCell(pci=1), NrCell(pci=2, identity=0x20)]
    r = drive(cells, [np.tile([-80.0, -90.0], (n, 1))], load=0.5,
              actions=[(2.0, lambda t: t.sleep(0)), (6.0, lambda t: t.sleep(0, False))]).run()
    assert [(m.kind, m.source, m.target) for m in r.moves()] == [("reestablishment", 1, 2), ("handover", 2, 1)]
    a, b = r.moves()
    assert 2.2 < a.left < 3.4 and 6.0 < b.left < 6.6                                  # nobody answers; event A3
    assert [w for _, _, w in r.failures()][0] in ("T310", "random access", "RLC") and len(r.failures()) == 1
    s = r.sinr_db(0, 1)
    assert s[100:190].mean() == pytest.approx(-10 + 3.0, abs=0.1) and s[210:590].min() > 25
    assert np.isinf(r.sinr_db(0, 0)[250]) or r.sinr_db(0, 0)[250] < -200
    on = r.switched_on[:, 0]
    assert on[:200].all() and not on[200:600].any() and on[600:].all() and r.switched_on[:, 1].all()
    assert r.load()[210:590, 0].max() == 0 and np.isfinite(r.packets()["done"][-50:]).all()


def test_nobody_connects_to_a_sleeping_cell():
    n = 400
    r = drive([NrCell(pci=1), NrCell(pci=2, identity=0x20)], [np.tile([-80.0, -95.0], (n, 1))],
              actions=[(0.0, lambda t: t.sleep(0))]).run()
    assert not r.failures() and set(r.serving[0]) == {-1, 1} and len(r.connections()) == 1
