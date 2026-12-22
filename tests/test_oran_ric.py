"""The controller: what it knows, when it knows it, and who may decide."""
import numpy as np
import pytest

from propagon.oran import (ControlModel, KpmModel, Label, Preference, Refused, Ric, ServiceModel, XApp, e2ap_decode,
                           load_policy, slice_policy)
from propagon.stack import (ControlConfig, DriveTest, Meter, NrCell, Ping, ProtocolBench, RadioTrace, RrmPolicyRatio,
                            Slice)
from propagon.system import PeriodicTraffic

CELLS = [NrCell(pci=1, identity=1600, prbs=51, fc=3.5e9), NrCell(pci=2, identity=1601, prbs=51, fc=3.55e9),
         NrCell(pci=3, identity=1616, prbs=51, fc=3.55e9)]


def packets(n_users, duration):
    return PeriodicTraffic(20, 5000, direction="DL").arrivals(n_users, duration, seed=1)


def bench(xapps, duration=1.0, n_users=2, **ric):
    c = Ric(xapps, **ric)
    return c, ProtocolBench(packets(n_users, duration), {"periodic": (9, Slice(1))}, n_users=n_users,
                            duration=duration, ric=c).run()


def drive(xapps, duration=2.0, users=1, levels=(-80.0, -88.0, -88.0), actions=(), apps=None, **ric):
    c = Ric(xapps, **ric)
    r = DriveTest(CELLS, apps=apps or [Ping(user=u, start=0.3) for u in range(users)], n_users=users,
                  duration=duration, ric=c, load=0.0, actions=[(t, lambda _, f=f: f(c)) for t, f in actions],
                  traces=[RadioTrace(np.tile(np.asarray(levels, float), (int(100 * duration), 1)))
                          for _ in range(users)]).run()
    return c, r


class Reader(XApp):
    def __init__(self, names=("RRU.PrbUsedDl",), every=0.2, name="Reader"):
        self.names, self.period, self._name = names, every, name

    @property
    def name(self):
        return self._name

    def start(self):
        self.got = []

    def on_node(self, node):
        self.subs = [self.measure(list(self.names), self.period, c.pci) for c in node.cells]

    def on_report(self, report):
        self.got.append((self.now, report))


class Script(XApp):
    """Does what a list of (time, function of the xApp) says."""

    def __init__(self, *steps, name="Script", priority=0, watch=True):
        self.steps, self._name, self.priority, self.watch = steps, name, priority, watch
        self.ended, self.phones_at = [], []

    @property
    def name(self):
        return self._name

    def start(self):
        for t, f in self.steps:
            self.after(t, lambda f=f: f(self))

    def on_node(self, node):
        if self.watch:
            self.watch_phones(node.id, 0.2)

    def on_phones(self, node):
        self.phones_at.append((self.now, dict(self.phones)))

    def on_outcome(self, action):
        self.ended.append(action)


# -------------------------------------------------------------------- messages and what they say
def test_information_takes_its_time():
    c, _ = bench([Reader()], delay=0.004, processing=0.003)
    x = c.xapps[0]
    assert [round(t, 3) for t, _ in x.got] == [0.218, 0.418, 0.618, 0.818]        # 4+3+4 ms for the request
    t, r = x.got[0]
    assert (r.start, r.end) == (pytest.approx(0.011), pytest.approx(0.211)) and (r.cell, r.node) == (1, 1)
    assert [m.name for m in c.log[:4]] == ["E2setupRequest", "E2setupResponse", "RICsubscriptionRequest",
                                           "RICsubscriptionResponse"]
    assert [round(m.sent, 3) for m in c.log[:4]] == [0.0, 0.007, 0.007, 0.011]
    assert all(m.arrives == pytest.approx(m.sent + 0.004) and m.message.name == m.name for m in c.log)
    n, size = c.traffic()["RICindication"]
    assert n == 4 and size == sum(len(m.data) for m in c.log if m.name == "RICindication")


def test_a_reader_does_not_change_the_network():
    _, a = bench([Reader()])
    b = ProtocolBench(packets(2, 1.0), {"periodic": (9, Slice(1))}, n_users=2, duration=1.0).run()
    assert np.array_equal(a.ip_latency("periodic"), b.ip_latency("periodic"), equal_nan=True)


def test_equal_subscriptions_are_shared():
    a, b, d = Reader(name="A"), Reader(name="B"), Reader(name="C", every=0.1)
    c, _ = bench([a, b, d])
    assert a.subs == b.subs != d.subs and c.traffic()["RICsubscriptionRequest"][0] == 2
    assert [t for t, _ in a.got] == [t for t, _ in b.got] and len(d.got) > len(a.got) > 0


def test_a_subscription_ends_with_its_last_reader():
    a, b = Reader(name="A"), Reader(name="B")
    leave = Script((0.3, lambda x: a.subs[0].cancel(a)), (0.7, lambda x: b.subs[0].cancel(b)), watch=False)
    c, _ = bench([a, b, leave])
    assert len(a.got) == 1 and len(b.got) == 3 and a.subs[0].state == "ended"
    assert c.traffic()["RICsubscriptionDeleteRequest"][0] == 1


def test_refused_subscriptions_say_why():
    class Wrong(XApp):
        def on_node(self, node):
            self.subs = [self.measure(["DRB.Coffee"], 0.1, 1), self.measure(["PEE.AvgPower"], 0.1, 1, phones=0)]
            self.good = self.measure(["RRU.PrbDl"], 0.1, node=node.id)
            with pytest.raises(ValueError, match="no function"):
                self.ric.subscribe(self, node.id, "1.2.3", b"", [], None, None)

    c, _ = bench([Wrong()], 0.3)
    x = c.xapps[0]
    assert [(s.state, s.reason) for s in x.subs] == [("refused", "action-not-supported")] * 2
    assert x.good.state == "active"


def test_the_picture_of_the_network():
    x = Script((1.0, lambda x: x.ask_cells(100, lambda v: states.append(v))))
    states = []
    c, r = drive([x], users=2)
    assert {k: (v.node, v.prbs, v.on) for k, v in c.cells.items()} == {1: (100, 51, True), 2: (100, 51, True),
                                                                      3: (101, 51, True)}
    assert c.cells[1].carrier != c.cells[2].carrier == c.cells[3].carrier
    t, phones = x.phones_at[-1]
    assert set(phones) == {0, 1} and phones[0].cell == 1 and set(phones[0].levels) == {1, 2, 3}
    assert states == [{1: dict(on=True, phones=2, DL={}, UL={}, offsets={}),
                       2: dict(on=True, phones=0, DL={}, UL={}, offsets={})}]
    assert ControlModel.oid in c.nodes[100].functions and KpmModel.oid in c.nodes[101].functions


def test_every_and_after():
    beats = []

    class Clock(XApp):
        def start(self):
            self.every(0.25, lambda: beats.append(round(self.now, 6)))

    bench([Clock()])
    assert beats == [0.25, 0.5, 0.75, 1.0]


# --------------------------------------------------------------------------------- actions
def test_orders_and_their_outcome():
    x = Script((1.0, lambda x: x.hand_over(0, 2)), (1.5, lambda x: x.set_offset(2, 3, 4)),
               (1.6, lambda x: x.set_offset(2, 3, 5)), (1.7, lambda x: x.hand_over(9, 2)))
    c, r = drive([x])
    assert [(a.kind, a.outcome, a.reason) for a in c.actions] == [
        ("handover", "done", ""), ("offset", "done", ""), ("offset", "done", ""),
        ("handover", "refused", "nobody knows where the phone is")]
    assert x.ended == c.actions[:3] and c.actions[0].what == dict(phone=0, target=2, source=1)
    assert 1.03 < c.actions[0].finished < 1.2 and c.phones[0].cell == 2
    assert c.driver.offsets[2] == {3: 5}


def test_an_order_the_base_station_cannot_carry_out():
    x = Script((1.0, lambda x: x.set_offset(1, 2, 23)))               # not a value of TS 38.331
    c, _ = drive([x])
    assert (c.actions[0].outcome, c.actions[0].reason) == ("failed", "control-message-invalid")


@pytest.mark.parametrize("first, second, when, ok", [
    (lambda x: x.hand_over(0, 2), lambda x: x.hand_over(0, 3), 0.5, False),                      # the same phone
    (lambda x: x.hand_over(0, 2), lambda x: x.hand_over(1, 2), 0.5, True),                       # the same target
    (lambda x: x.hand_over(0, 2), lambda x: x.switch(2, False), 0.5, False),                     # its new cell
    (lambda x: x.switch(2, False), lambda x: x.switch(2, True), 0.5, False),
    (lambda x: x.switch(3, True), lambda x: x.hand_over(0, 3), 0.5, True),                       # it is on for everybody
    (lambda x: x.switch(3, True), lambda x: x.switch(3, False), 0.5, False),
    (lambda x: x.set_offset(1, 2, 3), lambda x: x.set_offset(1, 2, -3), 0.5, False),
    (lambda x: x.set_offset(1, 2, 3), lambda x: x.set_offset(2, 1, -3), 0.5, True),
    (lambda x: x.set_shares(1, {Slice(1): RrmPolicyRatio(10)}),
     lambda x: x.set_shares(1, {Slice(1): RrmPolicyRatio(20)}), 0.5, False),
    (lambda x: x.set_shares(1, {Slice(1): RrmPolicyRatio(10)}),
     lambda x: x.set_shares(1, {Slice(2): RrmPolicyRatio(20)}), 0.5, True),
    (lambda x: x.set_offset(1, 2, 3), lambda x: x.set_offset(1, 2, -3), 1.1, True)])             # after the hold time
def test_who_decides_first(first, second, when, ok):
    a, b = Script((1.0, first), name="A"), Script((1.0 + when, second), name="B")
    c, _ = drive([a, b], users=2, duration=2.5, hold=1.0)
    one, two = c.actions
    assert one.outcome == "done" and (two.outcome == "done") == ok
    if not ok:
        assert two.outcome == "refused" and two.reason.startswith("A has decided about") and two not in b.ended
        assert sum(m.name == "RICcontrolRequest" for m in c.log) == 1


def test_priority_and_changing_ones_own_mind():
    a = Script((1.0, lambda x: x.set_offset(1, 2, 3)), (1.1, lambda x: x.set_offset(1, 2, 4)), name="A")
    b = Script((1.2, lambda x: x.set_offset(1, 2, -3)), name="B", priority=1)
    c, _ = drive([a, b])
    assert [x.outcome for x in c.actions] == ["done"] * 3 and c.driver.offsets[1][2] == -3


def test_a_failed_order_protects_nothing():
    a = Script((1.0, lambda x: x.set_offset(1, 2, 23)), name="A")
    b = Script((1.2, lambda x: x.set_offset(1, 2, 3)), name="B")
    c, _ = drive([a, b])
    assert [x.outcome for x in c.actions] == ["failed", "done"]


def test_a_phone_on_its_way():
    a = Script((1.0, lambda x: x.hand_over(0, 2)), (1.01, lambda x: x.hand_over(0, 3)), name="A")
    c, _ = drive([a])
    assert (c.actions[1].outcome, c.actions[1].reason) == ("refused", "the phone is already on its way")


def test_no_phone_is_sent_to_a_cell_that_sleeps():
    a = Script((0.9, lambda x: x.switch(2, False)), (1.0, lambda x: x.hand_over(0, 2)))
    c, _ = drive([a])
    assert (c.actions[1].outcome, c.actions[1].reason) == ("refused", "the cell is switched off")
    assert not c.cells[2].on and list(c.run.asleep) == [False, True, False]


# -------------------------------------------------------------------------------- questions
class Judge(XApp):
    def __init__(self, to, name="Judge", priority=0):
        self.to, self._name, self.priority, self.asked = to, name, priority, []

    @property
    def name(self):
        return self._name

    def on_node(self, node):
        self.ask_handovers(node.id)

    def on_handover(self, phone, cell, candidates):
        self.asked.append((self.now, phone, cell, candidates))
        return self.to


def fade(xapps):
    """One phone loses its first cell; the other two are on its carrier."""
    cells = [NrCell(pci=i + 1, identity=1600 + i, prbs=51) for i in range(3)]
    x = np.tile([-80.0, -87.0, -88.5], (200, 1))
    x[100:, 0] = -100.0
    c = Ric(xapps)
    DriveTest(cells, apps=[Ping(start=0.3)], duration=2.0, traces=[RadioTrace(x)], ric=c, load=0.0,
              control=ControlConfig(ttt=0.1), seed=3).run()
    return c, [h[2] for h in c.driver.links[0].network.handovers if h[3] is not None]


@pytest.mark.parametrize("judges, ends", [
    ([Judge(3)], [3]), ([Judge(None)], [2]), ([Judge(False)], []), ([Judge(None, "A"), Judge(3, "B")], [3]),
    ([Judge(2, "A"), Judge(3, "B", priority=1)], [3])])
def test_who_answers(judges, ends):
    c, way = fade(judges)
    assert way == ends
    t, phone, cell, near = judges[-1].asked[0]
    assert (phone, cell, [n[0] for n in near]) == (0, 1, [2, 3]) and near[0][1] == pytest.approx(-87, abs=3)
    assert c.traffic()["RICsubscriptionRequest"][0] == 1
    if ends == [3]:
        a = next(a for a in c.actions if a.kind == "answer")
        assert a.outcome == "done" and a.what == dict(phone=0, target=3, source=1)


def test_rules_without_a_question():
    class Rule(XApp):
        def on_node(self, node):
            self.prefer(node.id, Preference("forbid", [2]))

    c, way = fade([Rule()])
    assert way == [3] and "RICindication" not in c.traffic()


# ------------------------------------------------------------------------ when the line breaks
def test_an_outage():
    x, lost = Script((1.0, lambda x: x.hand_over(0, 2))), []
    x.on_lost = lambda node: lost.append((round(x.now, 6), node.id))
    r = Reader(every=0.1)
    c, sim = drive([x, r], duration=3.0, actions=[(1.01, lambda c: c.disconnect(100)), (2.0, lambda c: c.reconnect())])
    assert lost == [(1.01, 100)] and set(c.nodes) == {100, 101}
    a = c.actions[0]
    assert (a.outcome, a.reason) == ("failed", "the connection was lost") and a.finished == pytest.approx(1.01)
    assert not [m for m in c.log if m.node == 100 and 1.01 < m.sent < 2.0]
    assert [m for m in c.log if m.node == 101 and 1.01 < m.sent < 2.0]
    times = [t for t, rep in r.got if rep.node == 100]
    assert max(np.diff(times)) > 1.0 and times[-1] > 2.5
    assert c.phones[0].cell == 2                                      # the base station went on alone
    ping = sim.apps["ping"].summary()
    assert ping["answered"] >= ping["sent"] - 2


def test_a_base_station_that_does_not_answer():
    class Deaf(ControlModel):
        def control(self, header, message, call, done):
            pass

    x = Script((0.5, lambda x: x.switch(2, False)))
    c, _ = drive([x], models=(KpmModel, Deaf), timeout=0.3)
    a, = c.actions
    assert (a.outcome, a.reason, a.finished) == ("failed", "no answer", pytest.approx(0.8)) and c.cells[2].on
    m, = [m for m in c.log if m.name == "ErrorIndication"]
    assert e2ap_decode(m.data)["Cause"] == {"ricRequest": "control-timer-expired"}


# ------------------------------------------------------------------------------ models of one's own
class Thermometer(ServiceModel):
    oid, name, description = "1.2.3.4", "THERMO", "Temperature of the base station"

    def definition(self):
        return b"celsius"

    def subscribe(self, s):
        if s.trigger != b"every second":
            raise Refused("eventTriggerNotSupported")
        self._tell(s)
        return {a.id: Refused("action-not-supported") for a in s.actions if a.kind != "report"}

    def _tell(self, s):
        if s.open:
            d = self.node.driver
            s.indicate(s.actions[0].id, b"", str(20 + round(d.now)).encode())
            d.at(d.now + 1.0, lambda: self._tell(s))


def test_a_service_model_of_ones_own():
    class Nurse(XApp):
        def start(self):
            self.read = []

        def on_node(self, node):
            self.ok = self.ric.subscribe(self, node.id, "1.2.3.4", b"every second", [("report", b"", None)],
                                         lambda m: int(m["RICindicationMessage"]), self.read.append)
            self.bad = self.ric.subscribe(self, node.id, "1.2.3.4", b"often", [("report", b"", None)], None, None)

    c, _ = bench([Nurse()], 2.5, models=(KpmModel, ControlModel, Thermometer))
    x = c.xapps[0]
    assert x.read == [20, 21, 22] and x.ok.state == "active"
    assert (x.bad.state, x.bad.reason) == ("refused", "eventTriggerNotSupported")


# --------------------------------------------------------------------------------------- policies
def test_policies_reach_their_xapps():
    class Follower(XApp):
        policy_types = ("ORAN_SliceSLATarget_3.0.0",)

        def start(self):
            self.seen = []

        def on_policy(self, policies):
            self.seen.append((round(self.now, 6), [p.id for p in policies]))
            for p in policies:
                self.enforce(p)

    p, q = slice_policy(1, 1e6, id="p"), slice_policy(2, 1e6, id="q")
    other = load_policy(1600, 0.5, [1601])
    x = Follower()
    c, _ = drive([x], duration=1.0, policies=[p, other], actions=[
        (0.4, lambda c: c.put_policy(q)), (0.5, lambda c: c.put_policy(slice_policy(3, 1e6, id="p"))),
        (0.6, lambda c: c.delete_policy("q")), (0.7, lambda c: c.delete_policy(other.id))])
    assert x.seen == [(0.0, ["p"]), (0.4, ["p", "q"]), (0.5, ["p", "q"]), (0.6, ["p"])]
    assert p.enforced and q.history == [(0.4, {"enforceStatus": "ENFORCED"})] and not other.enforced
    assert c.policies["p"].slice == Slice(3)


def test_a_controller_can_be_used_again():
    c = Ric([Reader()])
    runs = []
    for _ in range(2):
        ProtocolBench(packets(1, 0.5), {"periodic": 9}, duration=0.5, ric=c, meter=Meter()).run()
        runs.append([(m.sent, m.data) for m in c.log])
    assert runs[0] == runs[1]


def test_reports_name_the_slice():
    class Two(XApp):
        def on_node(self, node):
            self.measure({"DRB.MacSduTransmittedVolumeDL": [Label(slice=1), Label(slice=Slice(1)), Label(slice=2)]},
                         0.5, 1)

        def on_report(self, r):
            self.last = [r.get("DRB.MacSduTransmittedVolumeDL", slice=s) for s in (1, Slice(1), 2)]

    c, _ = bench([Two()])
    a, b, none = c.xapps[0].last
    assert a == b == pytest.approx(2 * 25 * 5000 * 8 / 1000, rel=0.05) and not none             # two phones, kbit
