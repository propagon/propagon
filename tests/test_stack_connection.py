"""Phones that connect, sleep, get paged and move between cells (v4.2)."""
import math
import struct
from collections import Counter

import numpy as np
import pytest

from propagon.stack import (ControlConfig, DriveTest, DrxConfig, NrCell, ProtocolBench, RaConfig, RadioTrace, RlfTimers,
                            StackDriver, UeMacConfig, l3_tables, prach_for, read_message, tdd_masks,
                            wireshark_options, write_pcap, write_rrc_pcap)
from propagon.system import Handover, MobilitySimulation, Packets, network_36839

SETUP = ["rrcSetupRequest", "rrcSetup", "rrcSetupComplete", "securityModeCommand", "securityModeComplete",
         "rrcReconfiguration", "rrcReconfigurationComplete"]
RESUME = ["rrcResumeRequest", "rrcResume", "rrcResumeComplete"]
COMEBACK = ["rrcReestablishmentRequest", "rrcReestablishment", "rrcReestablishmentComplete", "rrcReconfiguration",
            "rrcReconfigurationComplete"]


def packets(times, d="DL", n_bytes=500, users=None):
    n = len(times)
    return Packets(np.zeros(n, int) if users is None else np.asarray(users, int), np.asarray(times, float),
                   np.full(n, 8.0 * n_bytes), np.full(n, math.inf), np.zeros(n, int), [d.lower()], d)


def both_ways(n_users, duration, gap, seed=1):
    """Packets at random times in both directions."""
    rng, out = np.random.default_rng(seed), []
    for d in ("DL", "UL"):
        n = rng.poisson(n_users * duration / gap)
        out.append(packets(np.sort(rng.uniform(0, duration, n)), d, 300, rng.integers(n_users, size=n)))
    return Packets.concat(out)


FLOWS = {"dl": 9, "ul": 9}


def names(r, u=0, paging=False):
    return [s.name for s in r.messages(u) if paging or s.name != "paging"]


def agree(r):
    """Both ends of every connection are in the same state and hold the same
    keys, and no message was damaged."""
    for x in r.driver.links:
        assert x.phone.state == x.network.state, x.u
        if x.phone.state == "connected":
            assert (x.phone.cell.pci, x.phone.c_rnti) == (x.network.cell.pci, x.network.c_rnti)
            assert x.phone.keys.key("RRC-int") == x.network.keys.key("RRC-int")
    t = r.driver.totals()
    assert t["mac"]["malformed"] == 0
    assert t["pdcp_dl"]["integrity_failures"] == t["pdcp_ul"]["integrity_failures"] == 0


# ---------------------------------------------------------------- one phone, one cell
def test_setup():
    r = ProtocolBench(packets([0.5], "UL"), FLOWS, duration=1.0, control=ControlConfig()).run()
    assert names(r) == SETUP
    m = {s.name: s for s in r.messages(0)}
    longest = l3_tables()["rrc_delay_ms"]
    for command, answer, what in (("rrcSetup", "rrcSetupComplete", "setup"),
                                  ("securityModeCommand", "securityModeComplete", "security"),
                                  ("rrcReconfiguration", "rrcReconfigurationComplete", "reconfiguration")):
        assert 1e3 * (m[answer].sent - m[command].received) == pytest.approx(longest[what][-1])
    for s in r.messages(0):                                            # bytes that decode to what the name says
        assert read_message(f"{s.direction}-{s.channel}", s.data)[0] == s.name
        assert 0 < s.received - s.sent < 0.012
    c, = r.connections()
    assert (c.kind, c.preambles, c.ended) == ("setup", 1, None) and c.asked < c.connected < c.first
    assert r.packets("UL")["done"][0] == c.first and c.first < 0.6
    assert [s for _, s in r.states()] == ["idle", "connected"] and not r.failures() and not r.moves()
    agree(r)


def test_faster_phone():
    slow, fast = (ProtocolBench(packets([0.5], "UL"), FLOWS, duration=1.0, control=ControlConfig(phone=x)).run()
                  for x in (1.0, 0.2))
    assert 0.008 < slow.connections()[0].first - fast.connections()[0].first < 0.03


@pytest.mark.parametrize("suspend", [False, True])
def test_paging(suspend):
    """The network calls the phone in its own paging occasion."""
    r = ProtocolBench(packets([0.3, 3.0]), FLOWS, duration=5.0,
                      control=ControlConfig(inactivity=0.5, suspend=suspend)).run()
    call = [s for s in r.messages(0) if s.name == "paging"]
    assert names(r) == SETUP + ["rrcRelease"] + (RESUME if suspend else SETUP) + ["rrcRelease"]
    link, cell = r.driver.links[0], r.driver.cells[0]
    for s, key in zip(call, ("ng-5G-S-TMSI", "fullI-RNTI" if suspend else "ng-5G-S-TMSI")):
        record, = read_message("PCCH", s.data)[1]["pagingRecordList"]
        assert list(record["ue-Identity"]) == [key] and s.received is not None
        every, frame, _ = cell.cell.paging.occasion(link.phone.tmsi % 1024, None)
        assert int(s.sent / 0.010 + 1e-6) % every == frame
    cause = [read_message("UL-CCCH", s.data)[1] for s in r.messages(0) if s.name.endswith("Request")]
    assert [c.get("establishmentCause") or c.get("resumeCause") for c in cause] == ["mt-Access"] * 2
    assert np.isfinite(r.packets()["done"]).all()
    assert [s for _, s in r.states()][::2] == ["idle"] + ["inactive" if suspend else "idle"] * 2
    agree(r)


def test_resume_changes_the_keys():
    r = ProtocolBench(packets([0.1, 2.0], "UL"), FLOWS, duration=3.5, control=ControlConfig(inactivity=0.5)).run()
    assert names(r) == SETUP + ["rrcRelease"] + RESUME + ["rrcRelease"]
    (_, first), (_, second) = r.driver.ue_keys
    assert first.key("RRC-int") != second.key("RRC-int")
    link = r.driver.links[0]
    assert link.phone.context["short"] == link.network.context["short"]
    assert link.phone.context["ncc"] == link.network.context["ncc"]
    kinds = [(c.kind, c.preambles) for c in r.connections()]
    assert kinds == [("setup", 1), ("resume", 1)]
    first, again = r.connections()
    assert again.first - again.asked < 0.6 * (first.first - first.asked)   # resumption is much quicker


def test_idle_phone_keeps_nothing():
    r = ProtocolBench(packets([0.1], "UL"), FLOWS, duration=2.0,
                      control=ControlConfig(inactivity=0.5, suspend=False)).run()
    link = r.driver.links[0]
    assert link.phone.state == link.network.state == "idle"
    assert not link.phone.bearers and not link.network.bearers and link.phone.keys is link.network.keys is None
    assert not link.stack.pdcp["UL"] and not link.stack.pdcp["DL"]


def test_skipped_slots_change_nothing(monkeypatch):
    b = ProtocolBench(both_ways(3, 3.0, 0.7), FLOWS, 3, 3.0, control=ControlConfig(inactivity=0.2),
                      stack=dict(record=True))
    fast = b.run()
    monkeypatch.setattr(StackDriver, "next_event", lambda self: 0.0)
    slow = b.run()
    assert [(e[0], e[5]) for e in fast.driver.log] == [(e[0], e[5]) for e in slow.driver.log]
    assert fast.use == slow.use and np.array_equal(fast.driver.activity, slow.driver.activity)


# ---------------------------------------------------------------- many phones, bad radio
@pytest.mark.parametrize("radio", [dict(pattern="DDDSU"), dict(pattern="FDD", scs_khz=15), dict(pattern="DUDU")])
def test_everything_arrives_in_spite_of_errors(radio):
    n = 8
    r = ProtocolBench(both_ways(n, 4.0, 0.8), FLOWS, n, 9.0, bler=0.5, retx_gain=1.4, harq_max_tx=2, **radio,
                      control=ControlConfig(inactivity=0.3, drx=DrxConfig(), ciphering=True, integrity=True)).run()
    for d in ("DL", "UL"):
        assert np.isfinite(r.packets(d)["done"]).all()
    assert r.driver.lost_blocks["DL"] + r.driver.lost_blocks["UL"] > 20
    assert {x.phone.state for x in r.driver.links} == {"inactive"}
    agree(r)


def test_collisions():
    n = 40
    access = RaConfig(prach_for(tdd_masks("DDDSU")[1], 30), preambles=6)
    r = ProtocolBench(packets(np.linspace(0.1, 0.15, n), "UL", users=range(n)), FLOWS, n, 4.0,
                      cell=NrCell(access=access), control=ControlConfig()).run()
    tries = [c.preambles for c in r.connections()]
    assert max(tries) > 1 and np.isfinite(r.packets("UL")["done"]).all()
    assert len({x.phone.c_rnti for x in r.driver.links}) == n
    agree(r)


def test_access_barring():
    cell = NrCell(barring=(0.0, 4.0))
    r = ProtocolBench(Packets.concat([packets([0.1], "UL"), packets([0.1], "DL", users=[1])]), FLOWS, 2, 3.0, cell=cell,
                      control=ControlConfig()).run()
    assert not r.connections(0) and r.states(0) == [(0.0, "idle")]     # its own data are barred
    assert len(r.connections(1)) == 1 and np.isfinite(r.packets("DL")["done"]).all()      # an answer to paging is not


def test_silent_network():
    b = ProtocolBench(packets([0.1], "UL"), FLOWS, duration=2.5, control=ControlConfig())
    b.chance = lambda u, cell, what, **how: 0.0 if what == "msg3" else 1.0
    r = b.run()
    assert {w for _, _, w in r.failures()} == {"T300"} and len(r.failures()) == 2
    assert all(c.connected is None and c.preambles > 5 for c in r.connections()[:2])
    assert r.states() == [(0.0, "idle")]


def test_sleep_saves_power_and_costs_time():
    p = packets(np.arange(0.2, 6.0, 0.5))
    awake, asleep = (ProtocolBench(p, FLOWS, duration=6.5, control=ControlConfig(drx=x)).run()
                     for x in (None, DrxConfig(cycle=0.160, on_duration=0.008, inactivity=0.020)))
    assert asleep.power().power < 0.5 * awake.power().power
    late = [np.mean(r.ip_latency("dl")[2:]) for r in (awake, asleep)]
    assert late[0] < 0.005 and 0.03 < late[1] < 0.16


def test_phone_without_data_leaves():
    r = ProtocolBench(packets([0.1], "UL"), FLOWS, duration=6.0, control=ControlConfig(
        inactivity=math.inf, mac=UeMacConfig(data_inactivity_timer=1.0))).run()
    assert [w for _, _, w in r.failures()] == ["no data"]
    assert [s for _, s in r.states()] == ["idle", "connected", "idle"]
    agree(r)


# ---------------------------------------------------------------- several cells
CELLS = [NrCell(pci=10, identity=0x100), NrCell(pci=20, identity=0x200)]


def crossing(duration, at, width, high=-80.0, low=-110.0):
    """A phone goes from the first cell to the second one."""
    x = np.arange(round(duration / 0.01)) * 0.01
    s = 1 / (1 + np.exp(-(x - at) / width))
    return RadioTrace(np.c_[high + (low - high) * s, low + (high - low) * s])


def drive(trace, duration, cells=CELLS, gap=0.01, test=DriveTest, **control):
    t = np.arange(0.1, duration - 0.3, gap)
    p = Packets.concat([packets(t), packets(t + 0.003, "UL", 100)])
    return test(cells, p, FLOWS, duration=duration, traces=[trace], stack=dict(record=True),
                control=ControlConfig(inactivity=math.inf, **control)).run()


@pytest.mark.parametrize("dedicated", [True, False])
def test_handover(dedicated):
    r = drive(crossing(6.0, 3.0, 1.0), 6.0, dedicated=dedicated)
    assert names(r) == SETUP + ["measurementReport", "rrcReconfiguration", "rrcReconfigurationComplete"]
    m, = r.moves()
    assert (m.kind, m.source, m.target) == ("handover", 10, 20) and not r.failures()
    t = l3_tables()["mobility_ms"]["handover"]
    longest = t["processing"] + t["margin"] + 20 + 20 + 10             # SMTC period, and the way to the next occasion
    assert 20 < 1e3 * m.interruption < longest + 10 * (not dedicated)
    # nothing is lost, and the packets stay in order
    for d in ("DL", "UL"):
        done = r.packets(d)["done"]
        assert np.isfinite(done).all() and (np.diff(done) >= 0).all()
    assert max(r.ip_latency("dl")) > m.first - m.last - 0.02
    report = next(s for s in r.messages() if s.name == "measurementReport")
    v = read_message("UL-DCCH", report.data)[1]["measResults"]["measResultNeighCells"]["measResultListNR"]
    assert v[0]["physCellId"] == 20
    command = [s for s in r.messages() if s.name == "rrcReconfiguration"][1]
    sync = read_message("DL-DCCH", command.data)[1]["nonCriticalExtension"]["masterCellGroup"]["spCellConfig"][
        "reconfigurationWithSync"]
    assert sync["spCellConfigCommon"]["physCellId"] == 20 and ("rach-ConfigDedicated" in sync) == dedicated
    assert sync["newUE-Identity"] == r.driver.links[0].phone.c_rnti
    assert len(r.driver.cells[1].dedicated) == 8 and not r.driver.cells[1].expected       # the preamble is free again
    (at, old, new, end), = r.driver.links[0].network.handovers
    assert (old, new) == (10, 20) and at < m.left < min(m.arrived, end) and abs(end - m.arrived) < 0.01
    assert set(r.serving[0]) == {-1, 0, 1} and np.nanmin(r.sinr_db()) > -10
    agree(r)


def test_there_and_back():
    """Every handover gives new keys, and the way back works as well."""
    a = crossing(12.0, 3.0, 1.0).rsrp_dbm
    r = drive(RadioTrace(np.r_[a[:600], a[:600][:, ::-1]]), 12.0)
    assert [(m.source, m.target) for m in r.moves()] == [(10, 20), (20, 10)]
    keys = [k.key("RRC-enc") for _, k in r.driver.ue_keys]
    assert len(keys) == len(set(keys)) == 3
    assert np.isfinite(r.packets("DL")["done"]).all()
    agree(r)


def test_late_handover_becomes_a_reestablishment():
    r = drive(crossing(5.0, 2.0, 0.1), 5.0, rlf=RlfTimers(t310=0.3))
    assert names(r)[:7] == SETUP and [n for n in names(r)[7:] if n != "measurementReport"] == COMEBACK
    assert [w for _, _, w in r.failures()] == ["T310"]
    m, = r.moves()
    assert (m.kind, m.source, m.target) == ("reestablishment", 10, 20)
    t = l3_tables()["mobility_ms"]["reestablishment"]
    assert t["detection"] + t["known"][0] < 1e3 * m.interruption < 330
    assert [s for _, s in r.states()] == ["idle", "connected"]         # the connection went on
    assert np.mean(np.isfinite(r.packets("DL")["done"])) > 0.9
    agree(r)


class DeafCell(DriveTest):
    """The second cell does not hear preambles."""

    def chance(self, u, c, what, **how):
        return 0.0 if c == 1 and what == "preamble" else super().chance(u, c, what, **how)


def test_failed_handover_goes_back():
    n = 400
    r = drive(RadioTrace(np.c_[np.full(n, -80.0), np.r_[np.full(150, -100.0), np.full(n - 150, -76.0)]]), 4.0,
              test=DeafCell, t304=0.5)
    assert r.failures()[0][2] == "handoverFailure"
    a, b = r.moves()[:2]
    assert (a.kind, a.target, a.arrived) == ("handover", 20, None)
    assert b.kind == "reestablishment" and b.source == 20 and 0.49 < b.left - a.left < 0.51
    request = next(s for s in r.messages() if s.name == "rrcReestablishmentRequest")
    v = read_message("UL-CCCH", request.data)[1]
    assert v["reestablishmentCause"] == "handoverFailure" and v["ue-Identity"]["physCellId"] == 10   # the old cell


def test_out_of_coverage():
    n, x = 1200, np.full((1200, 2), -90.0)
    x[:, 1] -= 15
    x[200:900] = -145.0
    r = drive(RadioTrace(x), n * 0.01, gap=0.05)
    assert [w for _, _, w in r.failures()][:2] == ["T310", "T311"]
    assert [s for _, s in r.states()] == ["idle", "connected", "idle", "connected"]
    assert r.moves()[0].arrived is None and r.moves()[0].target is None
    assert r.states()[-1][0] > 9.0                                     # not before the signal is back
    done, t = r.packets("DL")["done"], r.packets("DL")["t"]
    assert np.isfinite(done[t > 7.0]).all() and np.isnan(done).any()   # the network dropped what it had for the phone
    agree(r)


def test_forgotten_connection():
    """The release does not reach the phone; when it comes back, the network
    does not know it any more and starts from the beginning. The packet that
    waited in the old bearer goes with it."""
    x = np.full((900, 1), -90.0)
    x[130:230] = -145.0
    p = Packets.concat([packets([0.1]), packets([4.0, 5.6], "UL")])
    r = DriveTest(CELLS[:1], p, FLOWS, duration=9.0, traces=[RadioTrace(x)], control=ControlConfig(
        inactivity=0.5, suspend=False, rlf=RlfTimers(t310=2.0))).run()
    release = next(s for s in r.messages() if s.name == "rrcRelease")
    assert release.received is None
    after = names(r)[len(SETUP) + 1:]
    assert after[:2] == ["rrcReestablishmentRequest", "rrcSetup"]
    assert [c.kind for c in r.connections()] == ["setup", "setup"]
    assert np.isfinite(r.packets("UL")["done"]).tolist() == [False, True]
    agree(r)


def test_same_handovers_as_the_mobility_model():
    """The messages change the handovers little where the radio is good."""
    net, n, T = network_36839("macro-only"), 4, 20.0
    t = np.arange(0.05, T - 0.1, 0.25)
    p = packets(np.tile(t, n), users=np.repeat(np.arange(n), len(t)))
    c = ControlConfig(inactivity=math.inf)
    r = DriveTest(net, p, FLOWS, n, T, speed_kmh=90, load=1.0, seed=8, control=c, radio=dict(fading="ETU")).run()
    q = MobilitySimulation(net, Handover(ttt=c.ttt), speed_kmh=90, duration=T, n_ues=n, seed=8).run()
    ours, theirs = (Counter(x) for x in (((m.user, m.source - 1, m.target - 1) for m in r.moves()),
                                         ((e["ue"], e["src"], e["dst"]) for e in q.events if e["kind"] == "ho")))
    assert sum(theirs.values()) >= 8 and sum((ours - theirs).values()) + sum((theirs - ours).values()) <= 2
    assert np.isfinite(r.packets()["done"]).all()
    assert r.way(2).shape == (2000, 2) and len(r.times) == 2000
    times, level = r.rsrp_dbm(1)
    assert len(times) == 500 and all(len(v) == 500 for v in level.values())
    agree(r)


def test_capture_of_a_handover(tmp_path):
    r = drive(crossing(6.0, 3.0, 1.0), 6.0, gap=0.1)
    assert write_pcap(tmp_path / "a.pcap", r.driver) == len(r.driver.log)
    kinds = Counter((e[1], e[6]) for e in r.driver.log)
    assert kinds["DL", 2] == 2 and kinds["DL", 0] == kinds["DL", 4] == 2   # two responses, two cells
    assert {e[8] for e in r.driver.log} == {0, 1, 2}                   # a number for every set of keys
    keys = [x for x in wireshark_options(r.driver) if "ue_keys" in x]
    assert len(keys) == 2 and keys[0].startswith('uat:pdcp_nr_ue_keys:"1",') and keys[0][24:] != keys[1][24:]


def test_messages_alone_in_a_capture(tmp_path):
    r = ProtocolBench(packets([0.1, 2.0], "UL"), FLOWS, duration=3.0, control=ControlConfig(inactivity=0.5)).run()
    n = write_rrc_pcap(tmp_path / "a.pcap", r.driver)
    raw, k, seen = (tmp_path / "a.pcap").read_bytes(), 24, []
    assert int.from_bytes(raw[20:24], "little") == 252                 # LINKTYPE_WIRESHARK_UPPER_PDU
    while k < len(raw):
        s, us, size, _ = struct.unpack("<IIII", raw[k:k + 16])
        f, k = raw[k + 16:k + 16 + size], k + 16 + size
        i, tags = 0, {}
        while (tag := int.from_bytes(f[i:i + 2], "big")):
            m = int.from_bytes(f[i + 2:i + 4], "big")
            tags[tag], i = f[i + 4:i + 4 + m], i + 4 + m
        channel = tags[12].rstrip(b"\0").decode().removeprefix("nr-rrc.").replace(".", "-").upper()
        name = "mib" if channel == "BCCH-BCH" else read_message(channel, f[i + 4:])[0]
        seen.append((name, s + 1e-6 * us, tags[20]))
    assert n == len(seen) and [x[0] for x in seen] == ["mib", "systemInformationBlockType1"] + names(r)
    assert [x[1] for x in seen[2:]] == pytest.approx([s.sent for s in r.messages()], abs=1e-6)
    assert {x[2] for x in seen} == {bytes([10, 0, 0, 1]), bytes([10, 1, 0, 1])}


@pytest.mark.parametrize("nea", [0, 2])
def test_ciphering_algorithm(nea):
    """Without ciphering every message can be read in the radio blocks."""
    r = ProtocolBench(packets([0.1, 2.0], "UL"), FLOWS, duration=3.0, stack=dict(record=True),
                      control=ControlConfig(inactivity=0.5, nea=nea)).run()
    air, last = b"".join(e[5] for e in r.driver.log), [s for s in r.messages() if s.name == "rrcRelease"][-1]
    assert (last.data in air) == (nea == 0) and np.isfinite(r.packets("UL")["done"]).all()
    command = next(s for s in r.messages() if s.name == "securityModeCommand")
    chosen = read_message("DL-DCCH", command.data)[1]["securityConfigSMC"]["securityAlgorithmConfig"]
    assert chosen == {"cipheringAlgorithm": f"nea{nea}", "integrityProtAlgorithm": "nia2"}
    agree(r)
    with pytest.raises(ValueError, match="nea"):
        ControlConfig(nea=1)


def test_wrong_use():
    with pytest.raises(ValueError, match="frames"):
        drive(RadioTrace(np.zeros((10, 2))), 6.0)
    with pytest.raises(ValueError, match="same duplex pattern"):
        DriveTest([NrCell(), NrCell(pci=2, pattern="DDSU")], packets([0.1]), FLOWS, traces=[None])
    r = ProtocolBench(packets([0.1]), FLOWS, duration=0.3).run()
    with pytest.raises(ValueError, match="connected from the start"):
        r.messages()
