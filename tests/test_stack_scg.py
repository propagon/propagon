"""A second base station that comes and goes: the messages (TS 38.331), the
times (TS 38.133), and what becomes of the data when it is changed, lost and
taken away."""
import math

import numpy as np
import pytest

from propagon.stack import (BearerPath, ControlConfig, Download, DriveTest, DualConnectivity, Internet, NrCell, Ping,
                            ProtocolBench, RadioTrace, RlcConfig, RlfTimers, Upload, radio_bearers, read_message,
                            rrc_message)
from propagon.stack.scg import _second_group, read_ways, way_config
from propagon.system.traffic import Packets


def second_station(app=Ping, duration=1.5, path=None, away=(), traffic=None, users=1, seed=1, **control):
    """One cell at every base station. ``away``: (from, until, user) while
    the phone and the second one do not hear each other."""
    control = dict(dict(rlf=RlfTimers(t310=0.2), patience=math.inf), **control)
    actions = [x for a, b, u in away for x in ((a, lambda r, u=u: r.block(u)), (b, lambda r, u=u: r.block(u, False)))]
    a = ProtocolBench(duration=duration, dl_bits=1500.0, ul_bits=800.0, seed=seed, n_users=users, traffic=traffic,
                      flows={"x": 9} if traffic is not None else None, internet=Internet(100),
                      apps=[app(user=u) for u in range(users)] if app and traffic is None else [])
    b = ProtocolBench(duration=duration, dl_bits=3000.0, ul_bits=800.0, seed=seed + 1, n_users=users,
                      control=ControlConfig(**control), actions=actions)
    return DualConnectivity(a, b, path=path or BearerPath())


def on_the_way(points: list, duration: float, app=Ping, path=None, seed=1, **control):
    """Millimetre-wave cells with the levels ``points``: for every cell
    (time, dBm) pairs."""
    t = np.arange(round(100 * duration)) / 100
    trace = RadioTrace(np.stack([np.interp(t, *zip(*p)) for p in points], 1))
    cells = [NrCell(pci=11 * (i + 1), identity=0x110 * (i + 1), fc=28e9, scs_khz=120, prbs=66)
             for i in range(len(points))]
    control = dict(dict(rlf=RlfTimers(t310=0.2), patience=math.inf), **control)
    return DualConnectivity(
        ProtocolBench(duration=duration, apps=[app()], internet=Internet(100), dl_bits=1500.0, ul_bits=800.0,
                      seed=seed),
        DriveTest(cells, duration=duration, traces=[trace], load=0.0, seed=seed + 1, control=ControlConfig(**control)),
        path=path or BearerPath())


def contents(r, name: str) -> list:
    """(message, what it says) of all messages of this name."""
    return [(s, read_message(f"{s.direction}-DCCH", s.data)[1]) for s in r.messages() if s.name == name]


def names(r) -> list:
    return [s.name for s in r.messages()]


ADDED = ["rrcReconfiguration", "rrcReconfigurationComplete", "measurementReport", "rrcReconfiguration",
         "rrcReconfigurationComplete"]
RELEASED = ["rrcReconfiguration", "rrcReconfigurationComplete"]


# ---------------------------------------------------------------- the messages
def test_the_ways_of_a_bearer_travel_in_a_message():
    b = radio_bearers(ProtocolBench(apps=[Ping()], duration=0.01).run().driver.bearers)[0]
    for path in (BearerPath("split", threshold=0.0, t_reordering=0.1), BearerPath("duplicate", t_reordering=0.02),
                 BearerPath("split", "secondary", math.inf, t_reordering=0.5), BearerPath("master", t_reordering=0.3)):
        v = {"radioBearerConfig": way_config([(b, path)], recover=True)}
        data = rrc_message("DL-DCCH", "rrcReconfiguration", v, 1)
        got = read_message("DL-DCCH", data)[1]["radioBearerConfig"]
        assert read_ways(got) == {b.name: path if path.mode != "master" else BearerPath("master", t_reordering=0.3)}
        assert got["drb-ToAddModList"][0]["recoverPDCP"] == "true"
    # what lies between two values of the standard becomes the larger one
    x = read_ways(way_config([(b, BearerPath(threshold=30_000, t_reordering=0.21))]))[b.name]
    assert (x.threshold, x.t_reordering) == (51_200, 0.22)


def test_a_phone_gets_a_second_base_station():
    r = second_station(duration=0.5).run()
    assert names(r) == ADDED
    first, second = (v for _, v in contents(r, "rrcReconfiguration"))
    # the master node lets the phone look for the cells of the other carrier (event A4)
    (event,) = first["measConfig"]["reportConfigToAddModList"][:1]
    assert "eventA4" in event["reportConfig"]["reportConfigNR"]["reportType"]["eventTriggered"]["eventId"]
    # the command holds a message of the secondary node (TS 38.331 Clause 5.3.5.3)
    inside = _second_group(second)["setup"]["mrdc-SecondaryCellGroup"]["nr-SCG"]
    v = inside["criticalExtensions"]["rrcReconfiguration"]
    group = v["secondaryCellGroup"]
    assert group["cellGroupId"] == 1 and group["spCellConfig"]["servCellIndex"] == 1
    assert "rlf-TimersAndConstants" in group["spCellConfig"] and "mac-CellGroupConfig" in group
    assert group["spCellConfig"]["reconfigurationWithSync"]["newUE-Identity"] == r.second.driver.links[0].phone.c_rnti
    drb, = second["radioBearerConfig"]["drb-ToAddModList"]
    assert drb["pdcp-Config"]["moreThanOneRLC"]["primaryPath"] == {"cellGroup": 0}
    assert [x["servedRadioBearer"]["drb-Identity"] for x in group["rlc-BearerToAddModList"]] == [drb["drb-Identity"]]
    # from now on the secondary node says what to measure
    assert second["measConfig"]["measIdToRemoveList"] and v["measConfig"]["measIdToAddModList"]
    answer = contents(r, "rrcReconfigurationComplete")[1][1]["nonCriticalExtension"]["nonCriticalExtension"]
    assert answer["scg-Response"]["nr-SCG-Response"]["rrc-TransactionIdentifier"] == inside["rrc-TransactionIdentifier"]
    assert [s for _, s in r.states()] == ["alone", "connected"]


@pytest.mark.parametrize("high", [False, True])
def test_how_long_it_takes(high):
    """TS 38.331 Clause 12: 16 ms for a message that adds a secondary cell
    group; TS 38.133 Clause 8.9.2: 20 ms to get ready for a cell below 7 GHz,
    40 ms above 24 GHz, 2 ms of margin and one SS/PBCH block."""
    r = (on_the_way([[(0, -80), (1, -80)]], 0.6) if high else second_station(duration=0.6)).run()
    order, complete = r.messages()[3:5]
    move, = r.moves()
    assert complete.sent - order.received == pytest.approx(0.016, abs=1e-9)
    ready = (0.040 if high else 0.020) + 0.002 + 0.020
    assert move.left == pytest.approx(complete.sent, abs=1e-9)
    assert ready < move.arrived - move.left < ready + 0.012            # and the wait for a random access occasion


# ------------------------------------------------------- what becomes of the data
def regular(n, every, size, direction):
    return Packets(np.zeros(n, int), 0.05 + every * np.arange(n), np.full(n, 8.0 * size), np.full(n, np.inf),
                   np.zeros(n, int), ["x"], direction)


@pytest.mark.parametrize("direction", ["DL", "UL"])
@pytest.mark.parametrize("path", [dict(threshold=0.0), dict(mode="duplicate"), dict(mode="secondary")])
def test_nothing_is_lost(direction, path):
    """The second base station comes at 0.32 s, is out of reach from 0.8 to
    1.2 s and comes again."""
    split = "threshold" in path                                       # 40 and 6 Mbit/s: too much for the first alone
    n, every = (8000, 0.00024) if direction == "DL" else (1200, 0.0016) if split else (800, 0.0024)
    traffic = regular(n, every, 1200, direction)
    r = second_station(None, 2.2, BearerPath(**path), [(0.8, 1.2, 0)], traffic).run()
    t = r.driver.ip_done
    assert np.isfinite(t).all() and (np.diff(t) >= 0).all()
    assert [s for _, s in r.second.driver.links[0].states] == ["alone", "connected", "failed", "alone", "connected"]
    w = r.ways()[direction]
    assert w["secondary"] > 0.1 * w["master"]
    p = r.driver.stacks[0].pdcp["UL" if direction == "DL" else "DL"][4].stats
    assert p["lost"] == p["integrity_failures"] == 0
    late = t - 0.05 - every * np.arange(n)
    assert late[-50:].max() < 0.05


def test_a_download_uses_both_and_goes_on_alone():
    pair = second_station(Download, 2.3, away=[(1.2, 1.7, 0)], patience=0.1)
    r = pair.run()
    a = r.apps["download"]
    alone, both, lost = a.goodput(0.1, 0.3), a.goodput(0.7, 1.2), a.goodput(1.4, 1.7)
    assert both > 2.7 * alone and lost == pytest.approx(alone, rel=0.1)
    assert a.summary()["retransmissions"] == 0


def test_a_weak_second_link_does_not_stop_the_first():
    """A hand in front of the antenna takes 45 dB. A block still gets through
    now and then, so nobody reports an outage, but what waits there goes the
    first way, and the second one is used again as soon as it can."""
    t = np.arange(190) / 100
    level = np.where((t >= 0.9) & (t < 1.3), -125.0, -80.0)
    pair = DualConnectivity(
        ProtocolBench(apps=[Download()], internet=Internet(100), duration=1.9, dl_bits=430.0, ul_bits=215.0, seed=1),
        DriveTest([NrCell(pci=7, fc=28e9, scs_khz=60, prbs=24)], traces=[RadioTrace(level[:, None])], duration=1.9,
                  load=0.0, seed=2))
    r = pair.run()
    a, split = r.apps["download"], pair.splits[0]["DL"][4]
    one, both, weak, again = (a.goodput(*x) / 1e6 for x in ((0.1, 0.3), (0.6, 0.9), (0.95, 1.3), (1.35, 1.9)))
    assert 9 < one < 10.5 and both > 5 * one and weak > 0.9 * one and again > 2.5 * one
    assert split.stats["rescued"] > 50 and split.stats["recovered"] == 0 and not r.failures()
    assert a.summary()["retransmissions"] == 0


# ------------------------------------------------------------ failure and release
def test_the_phone_tells_what_happened():
    """TS 38.331 Clause 5.7.3: why, how long after the last command, and what
    the phone hears."""
    r = on_the_way([[(0, -84), (1.2, -84), (1.21, -150), (9, -150)], [(0, -100), (9, -100)]], 2.2).run()
    (when, _, cause), = r.failures()
    assert cause == "T310" and names(r) == ADDED + ["scgFailureInformation"] + ADDED[-2:]
    (s, v), = contents(r, "scgFailureInformation")
    f = v["failureReportSCG"]
    assert s.sent == when and f["failureType"] == "t310-Expiry" and f["failedPSCellId-r17"]["physCellId-r17"] == 11
    assert f["timeSCGFailure-r17"] == int(10 * (when - r.messages()[3].received - 0.016))
    (row,) = f["measResultSCG-Failure"]["measResultPerMOList"]
    assert row["measResultServingCell"]["physCellId"] == 11
    assert [x["physCellId"] for x in row["measResultNeighCellListNR"]] == [22]
    assert "previousPSCellId-r17" not in f
    # the network takes the cell that the phone hears
    assert [(m.kind, m.source, m.target) for m in r.moves()] == [("addition", None, 11), ("change", 11, 22)]
    assert r.second.driver.links[0].network.failures[0][1] == "t310-Expiry"
    assert r.moves()[1].arrived - when < 0.15


def test_the_network_gives_up_first():
    """Without a decoded block for ``XnLink.outage`` and ``patience`` seconds
    the network takes the second base station away. A shorter absence costs
    nothing but time."""
    r = second_station(Download, 1.6, away=[(0.6, 0.65, 0), (0.9, 1.3, 0)], patience=0.1,
                       rlf=RlfTimers(t310=1.0)).run()
    assert names(r) == ADDED + RELEASED + ADDED[2:]
    order = r.messages()[5]
    assert 0.9 + 0.05 + 0.1 <= order.sent < 0.9 + 0.05 + 0.1 + 0.012 and not r.failures()
    assert _second_group(contents(r, "rrcReconfiguration")[2][1]) == {"release": None}


def test_the_whole_way():
    """The first cell, a better one (A3), which is lost at once, the first
    one again, which fades slowly (A2), and comes back."""
    pair = on_the_way([[(0, -84), (1.2, -84), (1.4, -90), (3.6, -90), (3.9, -118), (5.0, -118), (5.1, -85)],
                       [(0, -140), (1.2, -140), (1.3, -78), (2.6, -78), (2.61, -150), (9, -150)]], 6.0)
    r = pair.run()
    assert [(m.kind, m.source, m.target) for m in r.moves()] == [
        ("addition", None, 11), ("change", 11, 22), ("change", 22, 11), ("addition", None, 11)]
    link = r.second.driver.links[0]
    assert [s for _, s in link.states] == ["alone", "connected", "failed", "connected", "alone", "connected"]
    assert names(r).count("ulInformationTransferMRDC") == 3            # twice a better cell, once a weak one
    f = contents(r, "scgFailureInformation")[0][1]["failureReportSCG"]
    assert f["previousPSCellId-r17"]["physCellId-r17"] == 11
    assert link.phone.cell.pci == link.network.cell.pci == 11 and link.phone.c_rnti == link.network.c_rnti
    assert link.network.procedure is None and link.phone.procedure is None
    ping = r.apps["ping"].summary()
    assert ping["answered"] >= ping["sent"] - 1 > 20


def test_the_target_vanishes_during_a_change():
    """The phone does not reach it, says so, and the network goes back."""
    def drive(gone):
        return on_the_way([[(0, -90), (9, -90)], [(0, -140), (0.5, -140), (0.51, -80), (gone, -80), (gone + 0.01, -150),
                                                  (9, -150)]], 1.9).run()
    r = drive(8.0)
    assert [m.target for m in r.moves()] == [11, 22] and not r.failures()
    r = drive(math.floor(100 * r.moves()[1].left) / 100 - 0.01)
    kinds = [(m.kind, m.source, m.target, m.arrived is not None) for m in r.moves()]
    assert kinds == [("addition", None, 11, True), ("change", 11, 22, False), ("change", 22, 11, True)]
    (s, v), = contents(r, "scgFailureInformation")
    assert v["failureReportSCG"]["failureType"] == "randomAccessProblem"
    assert v["failureReportSCG"]["previousPSCellId-r17"]["physCellId-r17"] == 11


@pytest.mark.parametrize("app, cause, seen", [(Download, "random access", "randomAccessProblem"),
                                              (Upload, "RLC", "rlc-MaxNumRetx")])
def test_rlc_gives_up(app, cause, seen):
    """At the network it means a new start in the same cell, at the phone a
    failure of the radio link."""
    path = BearerPath(rlc=RlcConfig("AM", max_retx=4, t_poll_retransmit=0.02))
    r = second_station(app, 1.6, path, [(0.6, 1.1, 0)], rlf=RlfTimers(t310=4.0)).run()
    assert [c for _, _, c in r.failures()] == [cause]
    assert r.second.driver.links[0].network.failures[0][1] == seen
    p = r.driver.stacks[0].pdcp["DL" if app is Upload else "UL"][4].stats
    assert p["lost"] == 0 and p["rx_duplicates"] < 0.1 * p["rx_pdus"]
    assert r.apps[app.kind].summary()["retransmissions"] == 0


def test_every_phone_for_itself():
    r = second_station(Ping, 1.2, away=[(0.6, 1.1, 1)], users=3).run()
    links = r.second.driver.links
    assert [[s for _, s in x.states] for x in links] == [
        ["alone", "connected"], ["alone", "connected", "failed", "alone"], ["alone", "connected"]]
    assert len({x.phone.c_rnti for x in links if x.phone.c_rnti is not None}) == 2
    assert sorted(m.user for m in r.moves()) == [0, 1, 2]


def test_what_does_not_fit():
    a, b = ProtocolBench(duration=0.1, control=ControlConfig()), ProtocolBench(duration=0.1)
    with pytest.raises(ValueError, match="control=None"):
        DualConnectivity(a, b)
    p = second_station(duration=0.1)
    p.run()
    with pytest.raises(ValueError, match="the radio decides"):
        p.outage(0)
