"""The phone against test sequences of TS 38.523-1 V19.7.0 (UE conformance),
clause by clause: random access, sleep cycles and RRC. The network of the
simulator plays the "system simulator" (SS) of the document; a script changes
what it does where a sequence asks for it. Steps with functions that Propagon
does not have (UE capabilities, counter check, registration, preamble group
B, time alignment timer) are left out."""
import math

import numpy as np
import pytest

from propagon.stack import (ControlConfig, DriveTest, Drx, DrxConfig, NrCell, PrachOccasions, ProtocolBench, RaConfig,
                            RadioTrace, RandomAccess, Rar, RarGrant, RlfTimers, UeMacConfig, encode_rar, l3_tables,
                            read_message, rrc_message)
from propagon.system import Packets

SETUP = ["rrcSetupRequest", "rrcSetup", "rrcSetupComplete", "securityModeCommand", "securityModeComplete",
         "rrcReconfiguration", "rrcReconfigurationComplete"]
RESUME = ["rrcResumeRequest", "rrcResume", "rrcResumeComplete"]
MOVE = ["rrcReconfiguration", "rrcReconfigurationComplete"]
COMEBACK = ["rrcReestablishmentRequest", "rrcReestablishment", "rrcReestablishmentComplete"] + MOVE
CELLS = [NrCell(pci=10 * i, identity=16 * i, fc=2.14e9, prbs=106, scs_khz=15, pattern="FDD") for i in (1, 2, 3)]
FLOWS = {"dl": 9, "ul": 9}


def packets(times=(), d="DL", n_bytes=200):
    n = len(times)
    return Packets(np.zeros(n, int), np.asarray(times, float), np.full(n, 8.0 * n_bytes), np.full(n, math.inf),
                   np.zeros(n, int), [d.lower()], d)


class Scripted:
    """A simulation in which ``script(link)`` prepares the sequence."""
    def _loop(self, drv, *a):
        drv.at(0.0, lambda: self.script(drv.links[0]))
        return super()._loop(drv, *a)


class Bench(Scripted, ProtocolBench):
    def chance(self, u, cell, what, **how):
        return 1.0


class Drive(Scripted, DriveTest):
    pass


def bench(script, duration, traffic=None, **control):
    b = Bench(traffic or packets(), FLOWS, duration=duration, bler=0.0, control=ControlConfig(**control))
    b.script = script
    return b.run()


def drive(script, duration, levels, traffic=None, **control):
    """``levels``: (time, dBm of cell 1, of cell 2, ...) from which on they
    hold; None: the cell is off."""
    x = np.empty((round(100 * duration), len(levels[0]) - 1))
    for t, *row in levels:
        x[round(100 * t):] = [-150.0 if v is None else v for v in row]
    b = Drive(CELLS[:x.shape[1]], traffic or packets([0.1]), FLOWS, duration=duration, traces=[RadioTrace(x)],
              control=ControlConfig(**{"inactivity": math.inf, **control}))
    b.script = script or (lambda link: None)
    return b.run()


def names(r, a=0.0, b=math.inf):
    """The messages sent between two times."""
    return [s.name for s in r.messages() if a <= s.sent < b and s.name != "paging"]


def value(s):
    channel = f"{s.direction}-{s.channel}"
    return read_message(channel, s.data)[1]


def the(r, name, k=0):
    return [s for s in r.messages() if s.name == name][k]


def page(link, *identities):
    """The SS pages in the next occasion of the phone."""
    cell = link.driver.cells[0]
    n = cell.paging_slot(link.phone.tmsi, link.cycle, link.now + 0.02)
    cell.paged[n] = rrc_message("PCCH", "paging", {"pagingRecordList": [{"ue-Identity": x} for x in identities]})


def tmsi(link, change=0):
    return {"ng-5G-S-TMSI": f"{link.phone.tmsi ^ change:048b}"}


def i_rnti(link, change=0):
    return {"fullI-RNTI": f"{int(link.phone.context['full'], 2) ^ change:040b}"}


# --------------------------------------------------------------------- 7.1.1.1 random access
class Preambles:
    """A phone that needs random access, and the SS that listens."""
    def __init__(self, preamble=None, seed=1):
        self.cfg = RaConfig()
        self.ra = RandomAccess(self.cfg, 1e-3, rng=seed, preamble=preamble)
        self.occasions = PrachOccasions(self.cfg.prach)
        self.sent = []                                                # (end of the preamble, its index)

    def preamble(self):
        """The phone sends its next preamble."""
        o, k = self.ra.transmit(self.occasions.next(self.ra.ready))
        assert o.start >= self.ra.ready - 1e-9
        self.sent.append((o.end, k))
        return k

    def respond(self, preamble, backoff=None):
        """The SS sends a response in the middle of the window."""
        t = sum(self.ra.window) / 2
        pdu = encode_rar([Rar(preamble, 0, RarGrant.for_bytes(7, 106), 0x4601)], backoff)
        return self.ra.response(pdu, self.ra.occasion.rnti, t)

    def silence(self):
        """Nothing more comes before the timer of this state expires."""
        t = self.ra.deadline
        self.ra.tick(t - 1e-4)
        assert self.ra.state in ("response", "contention")
        self.ra.tick(t)
        assert self.ra.state == "select"
        return t


def test_7_1_1_1_1_preamble_given_by_the_network():
    p = Preambles(preamble=52)
    assert p.preamble() == 52                                         # step 3
    power, t = p.ra.target_power_dbm(), p.silence()
    assert p.ra.ready == t and p.preamble() == 52                     # step 4: the same again, without backoff
    assert p.ra.target_power_dbm() == power + p.cfg.ramping_db
    assert p.respond(52) is not None and p.ra.state == "done"         # step 5: complete with the response


def test_7_1_1_1_2_preambles_in_connected_mode():
    p, backoff = Preambles(), l3_tables()["backoff_ms"]
    p.preamble()                                                      # step 4
    assert p.ra.window[1] - p.ra.window[0] == pytest.approx(p.cfg.window * 1e-3)
    p.silence()
    k = p.preamble()                                                  # step 5: no response
    assert p.respond((k + 1) % 64) is None                            # step 6: only for others
    t = p.silence()
    assert p.ra.ready == t
    k = p.preamble()                                                  # step 7
    assert p.respond((k + 1) % 64, backoff=12) is None                # step 8: for another one, with a backoff
    t = p.silence()
    assert backoff[12] == 960 and t < p.ra.ready <= t + 0.960         # step 9
    k = p.preamble()
    assert p.respond(k, backoff=13).preamble == k and p.ra.state == "msg3"        # steps 10 and 11
    p.ra.msg3_sent(p.ra.window[1])
    assert p.ra.deadline == pytest.approx(p.ra.window[1] + p.cfg.contention_timer)
    t = p.silence()                                                   # step 12: nobody answers Msg3
    assert backoff[13] == 1920 and t <= p.ra.ready <= t + 1.920       # step 13
    k = p.preamble()
    assert p.respond(k) is not None                                   # step 14
    p.ra.msg3_sent(p.ra.window[1])
    p.ra.resolved()                                                   # step 16: a grant for the C-RNTI
    p.ra.tick(math.inf)
    assert p.ra.state == "done" and p.ra.sent == 5                    # step 17


def test_7_1_1_1_6_contention_resolution():
    """The answer to Msg3 is missing, then names another phone, then the
    right one."""
    answers, sent = [], []

    def script(link):
        send = link.answer

        def scripted(request, name=None, message=None):
            answers.append(link.now)
            if len(answers) == 2:
                send(bytes(6), name, message)                         # step 9
            elif len(answers) == 3:
                sent.append([s.name for s in link.signals].count("rrcSetupComplete"))
                send(request, name, message)                          # step 13

        link.answer = scripted
        link.driver.at(1.0, lambda: page(link, tmsi(link)))           # step 1

    b = Bench(packets(), FLOWS, duration=3.0, bler=0.0, control=ControlConfig(), stack=dict(record=True))
    b.script = script
    r = b.run()
    responses = [e[0] for e in r.driver.log if e[6] == 2]
    assert len(responses) == len(answers) == 3 and sent == [0]        # steps 2, 6 and 10; no RRCSetupComplete before
    assert answers[1] - answers[0] > RaConfig().contention_timer > answers[2] - answers[1]
    assert names(r).count("rrcSetupRequest") == 1 and names(r)[-5:] == SETUP[2:]  # step 14
    assert r.connections()[0].preambles == 3


# --------------------------------------------------------------------- 7.1.1.5 sleep cycles
class Listener:
    """A phone with DRX at 15 kHz; the SS looks at PDCCH occasions, one per
    slot of 1 ms, counted from the start of a frame."""
    def __init__(self, **config):
        self.drx = Drx(DrxConfig(start=7, inactivity=0.010, cycle=0.640, **config), 15)

    def hears(self, n):
        return self.drx.active(n * 1e-3 + 1e-7)

    def block(self, n, ok=True, process=0, command=None):
        """The SS sends a transport block in slot ``n``; the feedback goes
        out four slots later. Returns the slots in which the phone listens
        for a retransmission."""
        assert self.hears(n), n
        self.drx.new_transmission(n * 1e-3 + 2e-3 / 14)
        end = (n + 5) * 1e-3
        self.drx.harq("DL", process, end, ok)
        if command:
            self.drx.command((n + 1) * 1e-3, long=command == "long")
        return n + 5 + 4                                              # 56 symbols after the feedback

    def grant(self, n):
        assert self.hears(n), n
        self.drx.new_transmission(n * 1e-3 + 2e-3 / 14)
        self.drx.harq("UL", 0, (n + 5) * 1e-3)
        return n + 5 + 4


def test_7_1_1_5_1_long_cycle():
    p = Listener(on_duration=0.020, retransmission_dl=8, retransmission_ul=8)
    assert not p.hears(6)
    p.block(7)                                                        # step 3: first slot of the on-duration
    assert p.hears(26) and not p.hears(27)
    last = 640 + 26
    p.block(last)                                                     # step 5: last slot of the next one
    p.block(last + 10)                                                # step 7: last slot of the inactivity timer
    assert p.hears(last + 20) and not p.hears(last + 21)
    last += 640
    again = p.block(last, ok=False)                                   # step 9: the block is broken
    assert p.hears(again)
    p.drx.harq("DL", 0, (again + 5) * 1e-3, True)                     # step 11: retransmission in the first slot
    last += 640
    again = p.block(last, ok=False)                                   # step 13
    assert p.hears(again + 7) and not p.hears(again + 8)              # step 15: last slot of 8
    last += 640
    again = p.grant(last)                                             # step 17
    assert p.hears(again + 7) and not p.hears(again + 8)              # step 19


def test_7_1_1_5_2_drx_command():
    p = Listener(on_duration=0.040, retransmission_dl=80, retransmission_ul=80)
    p.block(20)                                                       # step 3
    p.block(25, command="short")                                      # step 5: sleep at once
    assert not any(p.hears(n) for n in range(26, 640 + 7))            # step 6A
    n = 640 + 40
    again = p.block(n, ok=False)                                      # step 7
    p.block(n + 3, process=1, command="short")                        # step 8A: the RTT timer goes on
    assert not p.hears(again - 1) and p.hears(again)
    p.block(again + 10, process=1, command="short")                   # step 9: the retransmission timer goes on
    assert p.hears(again + 79) and not p.hears(again + 80)            # step 11


def test_7_1_1_5_3_short_cycle():
    p = Listener(on_duration=0.020, retransmission_dl=80, retransmission_ul=80, short_cycle=0.080, short_cycles=7)
    p.block(7)                                                        # step 3
    p.block(87 + 19)                                                  # step 5: last slot of a short cycle
    end = 87 + 19 + 11                                                # inactivity timer, then 7 short cycles
    heard = [n for n in range(end, 1400) if p.hears(n) and not p.hears(n - 1)]
    assert heard == [167, 247, 327, 407, 487, 567, 647, 1287]         # step 7: 647 belongs to both, then the long one
    p.block(1287)                                                     # step 8


def test_7_1_1_5_4_drx_command_with_short_cycle():
    p = Listener(on_duration=0.040, retransmission_dl=80, retransmission_ul=80, short_cycle=0.080, short_cycles=7)
    p.block(20)                                                       # step 3
    p.block(25, command="short")                                      # step 5
    assert not any(p.hears(n) for n in range(26, 87)) and p.hears(87)             # step 6A: until the short cycle ends
    again = p.block(100, ok=False)                                    # step 7
    p.block(103, process=1, command="short")                          # step 8A
    assert not p.hears(again - 1) and p.hears(again)
    p.block(again + 10, process=1, command="short")                   # step 9
    assert p.hears(again + 79)                                        # step 11


def test_7_1_1_5_5_long_drx_command():
    p = Listener(on_duration=0.020, retransmission_dl=80, retransmission_ul=80, short_cycle=0.080, short_cycles=7)
    p.block(10)                                                       # step 3
    p.block(90, command="long")                                       # step 5
    assert not any(p.hears(n) for n in range(91, 647))                # no short cycle any more
    p.block(647)                                                      # step 7
    p.block(1287 + 19)                                                # step 9: last slot of a later on-duration


def test_7_1_1_10_1_data_inactivity_timer():
    wait = 10.0
    t = wait / 2 + 1
    traffic = Packets.concat([packets([t, 3 * t]), packets([2 * t, 4 * t], "UL")])                # steps 1 to 12
    r = bench(lambda link: link.after(0.1, lambda: page(link, tmsi(link))), 36.0, traffic, inactivity=math.inf,
              mac=UeMacConfig(data_inactivity_timer=wait))
    (_, _), (up, a), (down, b) = r.states()
    assert (a, b) == ("connected", "idle") and up < 2.0
    assert 4 * t + wait <= down < 4 * t + wait + 0.1                  # steps 13 and 14
    assert np.isfinite(r.packets()["done"]).all() and r.failures()[0][2] == "no data"


# --------------------------------------------------------------------- 8.1 RRC
def test_8_1_1_1_1_paging_with_several_records():
    seen = []

    def script(link):
        look = lambda: seen.append([s.name for s in link.signals])  # noqa: E731
        at = link.driver.at
        at(1.0, lambda: page(link, *(tmsi(link, k) for k in (1, 2, 4))))                          # step 1
        at(11.5, lambda: (look(), page(link, tmsi(link, 1), tmsi(link, 2), tmsi(link))))          # step 3
        at(14.0, link.network.release)                                                            # step 11a1
        at(15.0, lambda: page(link, *(i_rnti(link, k) for k in (1, 2, 4))))                       # step 11a2
        at(25.5, lambda: (look(), page(link, i_rnti(link, 1), i_rnti(link, 2), i_rnti(link))))    # step 11a4

    r = bench(script, 28.0, inactivity=math.inf)
    assert seen == [[], SETUP + ["rrcRelease"]]                       # steps 2 and 11a3
    assert names(r) == SETUP + ["rrcRelease"] + RESUME                # steps 4 to 11a7
    assert value(the(r, "rrcSetupRequest"))["establishmentCause"] == "mt-Access"
    assert value(the(r, "rrcResumeRequest"))["resumeCause"] == "mt-Access"


def test_8_1_1_2_1_t300_expires():
    def script(link):
        usual, silent = link.network.handlers, {}
        at = link.driver.at
        link.network.handlers = silent
        at(1.0, lambda: page(link, tmsi(link)))                       # step 1
        at(9.0, lambda: (setattr(link.network, "handlers", usual), page(link, tmsi(link))))

    r = bench(script, 11.0, inactivity=math.inf)
    asked, again = the(r, "rrcSetupRequest"), the(r, "rrcSetupRequest", 1)
    (t, _, why), = r.failures()
    assert why == "T300" and t - asked.sent == pytest.approx(CELLS[0].timers["t300"], abs=1e-3)    # step 3
    assert again.sent > 9.0                                           # step 4: nothing in between
    assert [s for _, s in r.states()] == ["idle", "connected"]        # step 5: it was idle and can be paged


def test_8_1_1_4_2_setup_instead_of_resume_and_t319():
    def script(link):
        at = link.driver.at
        at(0.1, lambda: page(link, tmsi(link)))
        at(3.0, link.network.release)
        at(3.9, link.network._forget)                                 # the SS will answer with RRCSetup
        at(4.0, lambda: page(link, i_rnti(link)))                     # step 1
        at(7.0, link.network.release)                                 # step 5
        at(7.9, lambda: setattr(link.network, "handlers", {}))
        at(8.0, lambda: page(link, i_rnti(link)))                     # step 6

    r = bench(script, 12.0, inactivity=math.inf)
    assert names(r) == SETUP + ["rrcRelease", "rrcResumeRequest"] + SETUP[1:] + ["rrcRelease", "rrcResumeRequest"]
    first, second = (value(the(r, "rrcSetupComplete", k))["ng-5G-S-TMSI-Value"] for k in (0, 1))
    assert list(first) == ["ng-5G-S-TMSI-Part2"] and first["ng-5G-S-TMSI-Part2"] == \
        second["ng-5G-S-TMSI"][:9] and len(second["ng-5G-S-TMSI"]) == 48                          # step 4
    (t, _, why), = r.failures()
    assert why == "T319" and t - the(r, "rrcResumeRequest", 1).sent == pytest.approx(CELLS[0].timers["t319"], abs=1e-3)
    assert r.states()[-1][1] == "idle"                                # step 9


@pytest.mark.parametrize("pattern, scs", [("FDD", 15), ("DDDSU", 30)])
def test_8_1_5_8_1_processing_delays(pattern, scs):
    """A grant that comes N ms after a message carries the answer."""
    def script(link):
        at = link.driver.at
        at(0.1, lambda: page(link, tmsi(link)))
        at(3.0, link.network.release)
        at(4.0, lambda: page(link, i_rnti(link)))

    b = Bench(packets(), FLOWS, duration=6.0, bler=0.0, pattern=pattern, scs_khz=scs,
              control=ControlConfig(inactivity=math.inf))
    b.script = script
    r = b.run()
    for ask, reply, ms in (("rrcSetup", "rrcSetupComplete", 10), ("securityModeCommand", "securityModeComplete", 5),
                           ("rrcReconfiguration", "rrcReconfigurationComplete", 10),
                           ("rrcResume", "rrcResumeComplete", 10)):
        assert the(r, reply).sent - the(r, ask).received == pytest.approx(ms * 1e-3), ask


def test_8_1_3_1_2_event_a3():
    def script(link):
        link.network.handlers = {k: v for k, v in link.network.handlers.items() if k != "measurementReport"}

    levels = [(0.0, -85, -91), (4.0, -85, -79), (14.0, -85, -91)]
    r = drive(script, 24.0, levels, offset_db=3.0, ttt=0.16)
    reports = [s for s in r.messages() if s.name == "measurementReport"]
    assert reports and 4.16 <= reports[0].sent < 5.0 and reports[-1].sent < 14.5                  # steps 4 and 6
    v = value([s for s in reports if s.sent < 14.0][-1])["measResults"]
    cells = v["measResultNeighCells"]["measResultListNR"]
    level = lambda c: c["measResult"]["cellResults"]["resultsSSB-Cell"]["rsrp"]  # noqa: E731
    assert v["measId"] == 1 and [c["physCellId"] for c in cells] == [20]
    # TS 38.133 Table 10.1.6.1-1: RSRP_72 is -85 to -84 dBm; the layer 3 filter approaches -79 dBm from below
    assert level(v["measResultServingMOList"][0]["measResultServingCell"]) == 72 and level(cells[0]) in (77, 78)


def test_8_1_4_1_2_handover_with_and_without_preamble():
    levels = [(0.0, -85, -91), (4.0, -85, -79), (8.0, -85, -91)]
    for dedicated in (True, False):
        traffic = Packets.concat([packets([0.1, 6.0, 10.0]), packets([6.5, 10.5], "UL")])
        r = drive(None, 12.0, levels, traffic, dedicated=dedicated)
        assert names(r, 4.0) == 2 * (["measurementReport"] + MOVE)    # steps 4 to 6 and 10 to 12
        command = value(the(r, "rrcReconfiguration", 1))["nonCriticalExtension"]
        sync = command["masterCellGroup"]["spCellConfig"]["reconfigurationWithSync"]
        assert ("rach-ConfigDedicated" in sync) == dedicated and "masterKeyUpdate" in command
        assert [(m.source, m.target) for m in r.moves()] == [(10, 20), (20, 10)]
        assert np.isfinite(r.packets()["done"]).all() and not r.failures()                        # steps 6A and 12A


def test_8_1_4_1_5_handover_fails_and_the_connection_goes_on():
    """The target cell does not answer: after T304 the phone goes on in the
    source cell with keys from the network's counter."""
    ncc = []

    def script(link):
        chance = link.driver.radio.chance
        link.driver.radio.chance = lambda u, c, what, **how: 0.0 if c == 1 and what == "preamble" else chance(
            u, c, what, **how)

    levels = [(0.0, -85, -95), (4.0, -85, -79), (4.7, -85, -95), (9.0, -85, -79), (9.7, -85, -95)]
    r = drive(script, 14.0, levels, packets([0.1, 7.0, 12.0]))
    assert names(r, 4.0) == 2 * (["measurementReport", "rrcReconfiguration", "rrcReconfigurationComplete"] + COMEBACK)
    commands = [s for s in r.messages() if s.name == "rrcReconfiguration" and s.sent > 4.0
                and "masterCellGroup" in value(s).get("nonCriticalExtension", {})
                and "spCellConfig" in value(s)["nonCriticalExtension"]["masterCellGroup"]]
    failures = r.failures()
    assert [f[2] for f in failures] == ["handoverFailure"] * 2 and len(commands) == 2
    for c, f in zip(commands, failures):                              # step 3: for the duration of T304
        assert f[0] - c.received == pytest.approx(1.0 + 0.010, abs=2e-3)
    for k in (0, 1):                                                  # steps 4 to 6 and 10 to 12
        ask = value(the(r, "rrcReestablishmentRequest", k))
        assert ask["ue-Identity"]["physCellId"] == 10 and ask["reestablishmentCause"] == "handoverFailure"
        ncc.append(value(the(r, "rrcReestablishment", k))["nextHopChainingCount"])
    assert len(set(ncc)) == 2 and np.isfinite(r.packets()["done"]).all()


def test_8_1_4_1_6_wrong_key_in_the_re_establishment():
    def script(link):
        radio, send = link.driver.radio, link.network._send
        chance = radio.chance
        radio.chance = lambda u, c, what, **how: 0.0 if c == 1 and what == "preamble" else chance(u, c, what, **how)

        def wrong(name, v=None, transaction=None):
            if name == "rrcReestablishment":                          # step 5
                v = dict(v, nextHopChainingCount=(v["nextHopChainingCount"] + 1) % 8)
            send(name, v, transaction)

        link.network._send = wrong

    r = drive(script, 9.0, [(0.0, -85, -95), (4.0, -85, -79), (4.7, -85, None)])
    assert names(r, 4.0)[3:5] == COMEBACK[:2] and "rrcReestablishmentComplete" not in names(r)
    assert [f[2] for f in r.failures()] == ["handoverFailure", "integrity"]
    assert r.states()[-1][1] == "idle" or r.states()[-2][1] == "idle"                             # step 6


def test_8_1_5_6_1_radio_link_failure():
    """A short outage has no consequence; a longer one leads to the next
    cell after T310, and from there to a cell that starts anew."""
    def script(link):
        link.driver.at(12.0, link.network._forget)                    # step 10: the SS answers with RRCSetup

    t310 = 2.0
    levels = [(0.0, -85, None, None), (3.0, None, None, None), (4.5, -85, None, None),            # rows T0 and T0A
              (8.0, None, -85, None), (13.0, None, None, -85)]                                    # rows T1 and T2
    r = drive(script, 18.0, levels, rlf=RlfTimers(t310=t310), ttt=5.12)
    assert names(r, 3.0, 8.0) == [] and r.states()[1][1] == "connected"                           # steps 0D and 0E
    first, second = the(r, "rrcReestablishmentRequest"), the(r, "rrcReestablishmentRequest", 1)
    assert first.sent > 8.0 + t310                                    # step 2
    assert names(r, 8.0, 13.0) == COMEBACK                            # steps 3 to 7
    assert second.sent > 13.0 + t310 and names(r, 13.0) == ["rrcReestablishmentRequest"] + SETUP[1:]
    assert [(m.source, m.target) for m in r.moves()] == [(10, 20), (20, 30)]
    assert [f[2] for f in r.failures()] == ["T310", "T310"]


def test_8_1_5_6_3_t311_expires():
    r = drive(None, 16.0, [(0.0, -85, None), (2.0, None, None), (15.0, -85, None)], rlf=RlfTimers(t311=10.0))
    (lost, _, a), (end, _, b) = r.failures()
    assert (a, b) == ("T310", "T311") and end - lost == pytest.approx(10.0, abs=1e-3)
    assert names(r, 2.0) == [] and [s for _, s in r.states()] == ["idle", "connected", "idle"]    # step 4
