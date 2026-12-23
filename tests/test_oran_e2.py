"""The base station's end of E2: the protocol, the measurement model and the
control model, driven by a controller that only sends what a test tells it."""
import numpy as np
import pytest

from propagon.oran import (Condition, ControlModel, KpmAction, KpmJobs, KpmModel, Label, Preference, control_asn1,
                           control_order, e2ap_decode, e2ap_encode, kpm_trigger, phone_id, read_reports)
from propagon.oran.control import read_function, read_phones, read_question, read_states
from propagon.oran.e2node import nodes_of, wait_name
from propagon.stack import (ControlConfig, Download, DriveTest, Meter, NrCell, Ping, ProtocolBench, RadioTrace,
                            RrmPolicyRatio, Slice)
from propagon.system import FTPModel3, Packets, PeriodicTraffic

S1, S2 = Slice(1), Slice(2, 7)


class Tap:
    """Sends (time, message name, elements) to the first base station and
    keeps the answers as (time, E2apMessage)."""

    def __init__(self, sends=(), models=(KpmModel, ControlModel)):
        self.sends, self.models, self.got = sends, models, []

    def connect(self, radio):
        self.driver = radio._driver
        self.nodes = nodes_of(radio, self.models, lambda n, d: self.got.append((self.driver.now, e2ap_decode(d))))
        self.node = next(iter(self.nodes.values()))
        for n in self.nodes.values():
            self.driver.at(0.0, n.set_up)
        for t, name, v in self.sends:
            self.driver.at(t, lambda name=name, v=v: self.node.receive(v if name is None else e2ap_encode(name, v)))

    def named(self, *names):
        return [(t, m) for t, m in self.got if m.name in names]


def head(number, function):
    return {"RICrequestID": dict(ricRequestorID=1, ricInstanceID=number), "RANfunctionID": function}


def subscribe(number, function, trigger, *actions):
    return "RICsubscriptionRequest", {**head(number, function), "RICsubscriptionDetails": {
        "ricEventTriggerDefinition": trigger, "ricAction-ToBeSetup-List": [
            {"ricActionID": i, "ricActionType": kind, "ricActionDefinition": d, **more}
            for i, (kind, d, more) in enumerate(actions)]}}


def measure(number, period, *actions):
    return subscribe(number, 1, kpm_trigger(period), *(("report", a.encode(), {}) for a in actions))


def order(number, kind, call=None, **v):
    h, m = control_order(kind, **v)
    return "RICcontrolRequest", {**head(number, 2), **({} if call is None else {"RICcallProcessID": call}),
                                 "RICcontrolHeader": h, "RICcontrolMessage": m, "RICcontrolAckRequest": "ack"}


def cause(m):
    return next(iter(m["Cause"].values()))


# --------------------------------------------------------------------- the measurement model
NAMES = ["DRB.UEThpDl", "RRU.PrbDl", "RRU.PrbUsedDl", "DRB.PdcpSduVolumeDL", "DRB.RlcSduDelayDl"]
ACTIONS = [
    KpmAction(NAMES),
    KpmAction({"RRU.PrbUsedDl": [Label(S1), Label(S2), Label(2)], "TB.TotNbrDl.1": Label(),
               "DRB.PdcpSduVolumeDL": Label(total=True), "CARR.PDSCHMCSDist": Label(bins=(1, 1, 1))}, cell=0x10),
    KpmAction(NAMES, phones=1),
    KpmAction(NAMES[:2], 0.2, phones=[0, 2]),
    KpmAction(NAMES[:2], 0.2, where=[Condition("slice", "=", S2)]),
    KpmAction(NAMES[:2], where=[Condition("5qi", "=", 9, or_next=True), Condition("gbr"),
                                Condition("rsrp", ">", -99.5)]),
    KpmAction(NAMES[:2], where={NAMES[0]: Condition("5qi", "=", 9), NAMES[1]: Condition("slice", "=", 2)}),
    KpmAction(NAMES, only={"RRU.PrbDl": [(">", 60, True), ("<", 10)]})]


@pytest.mark.parametrize("a", ACTIONS)
def test_action_definitions_survive_the_trip(a):
    b = KpmAction.decode(data=a.encode())
    assert b == a and b.encode() == a.encode() and b.style == a.style


def test_several_actions_in_one():
    jobs = KpmJobs({1: ACTIONS[0], 5: ACTIONS[2]}, single=False)
    b = KpmAction.decode(jobs.encode())
    assert b == jobs


def test_actions_that_make_no_sense():
    with pytest.raises(ValueError):
        KpmAction(NAMES, phones=1, where=[Condition()])
    with pytest.raises(ValueError):
        KpmAction(NAMES, where={NAMES[0]: [Condition()]})             # the others need conditions, too


@pytest.fixture(scope="module")
def run():
    """Four phones with files in one slice and calls in another, and one
    subscription with every kind of report."""
    acts = [KpmAction(NAMES), KpmAction({"RRU.PrbUsedDl": [Label(S1), Label(S2)], "DRB.PdcpSduVolumeDL": Label(
        total=True), "TB.TotNbrDl.1": None}), KpmAction(NAMES, phones=1), KpmAction(NAMES[:2], 0.2, phones=[0, 2]),
        KpmAction(NAMES[:2], 0.2, where=[Condition("slice", "=", S2)]),
        KpmAction(NAMES[:2], where={NAMES[0]: Condition("5qi", "=", 9), NAMES[1]: Condition("5qi", "=", 77)}),
        KpmAction(NAMES, only={"RRU.PrbDl": [(">", 60)]}),
        KpmJobs({1: KpmAction(NAMES[:2]), 5: KpmAction(NAMES[:1], phones=0)}),
        KpmAction(["PEE.AvgPower"]), KpmAction(NAMES, 0.03), KpmAction(NAMES, cell=77)]
    traffic = Packets.concat([FTPModel3(3.0, 2e5).arrivals(4, 1.0, seed=1).named("files"),
                              PeriodicTraffic(20, 1000, direction="DL").arrivals(4, 1.0, seed=2).named("call")])
    tap = Tap([(0.0, *measure(0, 0.2, *acts))])
    r = ProtocolBench(traffic, dict(files=(9, S1), call=(1, S2)), n_users=4, duration=1.0, ric=tap,
                      meter=Meter(period=0.1)).run()
    reports = {i: [] for i in range(len(acts))}
    for t, m in tap.named("RICindication"):
        i = m["RICactionID"]
        reports[i] += [(t, x) for x in read_reports(acts[i], m["RICindicationHeader"], m["RICindicationMessage"])]
    return tap, r, reports


def test_the_setup_names_functions_and_measurements(run):
    tap, _, _ = run
    m = tap.named("E2setupRequest")[0][1]
    assert [f["ranFunctionOID"] for f in m["RANfunctionsAdded"]] == [KpmModel.oid, ControlModel.oid]
    assert m["GlobalE2node-ID"]["gNB"]["global-gNB-ID"]["gnb-id"]["gnb-ID"] == f"{tap.node.station:032b}"
    assert len(m["RANfunctionsAdded"][0]["ranFunctionDefinition"]) > 5000


def test_actions_are_admitted_or_refused_one_by_one(run):
    (_, m), = run[0].named("RICsubscriptionResponse")
    assert [a["ricActionID"] for a in m["RICactions-Admitted"]] == list(range(9))
    # 0.2 s are not a multiple of 0.03 s, and there is no such cell
    assert {a["ricActionID"]: next(iter(a["cause"].values())) for a in m["RICactions-NotAdmitted"]} == {
        9: "action-not-supported", 10: "action-not-supported"}
    assert all(x.series("PEE.AvgPower") == [None, None] for _, x in run[2][8])      # nobody told the bench


def test_reports_have_the_numbers_of_the_meter(run):
    tap, r, reports = run
    meter = tap.node.radio.meter
    seen = 0
    for t, x in reports[0]:
        assert x.end == pytest.approx(t) and x.start == pytest.approx(t - 0.2)
        for name in NAMES:
            for i, v in enumerate(x.series(name)):
                want = meter.value(name, t - 0.2 + 0.1 * i, t - 0.1 + 0.1 * i, 0)
                assert (v is None) == (want is None or np.isnan(want)) and (v is None or v == pytest.approx(want))
                seen += v is not None
    assert seen > 30 and len(reports[0]) == 5


def test_labels(run):
    tap, _, reports = run
    meter = tap.node.radio.meter
    t, x = reports[1][-1]
    for s in (S1, S2):
        assert x.series("RRU.PrbUsedDl", slice=s)[1] == meter.value("RRU.PrbUsedDl", t - 0.1, t, 0, slice=s)
    assert x.series("DRB.PdcpSduVolumeDL", total=True)[1] == pytest.approx(
        meter.value("DRB.PdcpSduVolumeDL", 0.0, t, 0), abs=1)
    assert x.series("TB.TotNbrDl.1")[1] == meter.value("TB.TotNbrDl.1", t - 0.1, t, 0)


def test_phones_by_name_and_by_condition(run):
    _, _, reports = run
    assert {tuple(x.phones) for _, x in reports[2]} == {(1,)}
    assert {tuple(x.phones) for _, x in reports[3]} == {(0, 2)}
    assert {tuple(sorted(x.phones)) for _, x in reports[4]} == {(0, 1, 2, 3)}                      # all have a call
    last = reports[5][-1][1]                                          # nobody has a flow with 5QI 77
    assert last.get("DRB.UEThpDl", phone=last.phones[0]) is not None or len(last.phones) > 0
    assert all(last.get("RRU.PrbDl", phone=u) is None for u in last.phones)


def test_only_values_that_matter(run):
    _, _, reports = run
    values = [v for _, x in reports[6] for v in x.series("RRU.PrbDl")]
    every = [v for _, x in reports[0] for v in x.series("RRU.PrbDl")]
    assert [v for v in values if v is not None] == [v for v in every if v > 60]


def test_integrated_reports(run):
    _, _, reports = run
    assert [x.job for _, x in reports[7][:2]] == [1, 5]
    assert reports[7][0][1].series("DRB.UEThpDl") == reports[0][0][1].series("DRB.UEThpDl")[:2]


# --------------------------------------------------------------------------- the protocol
def test_requests_that_are_refused():
    a = KpmAction(NAMES[:1])
    n, v = measure(3, 0.1, a, a)
    v["RICsubscriptionDetails"]["ricAction-ToBeSetup-List"][1]["ricActionID"] = 0
    late, w = measure(4, 0.1, a)
    w["RICsubscriptionStartTime"] = bytes(8)
    tap = Tap([(0.01, *measure(0, 0.1, a)), (0.02, *measure(0, 0.1, a)),
               (0.03, *subscribe(1, 9, b"", ("report", b"", {}))),
               (0.04, *subscribe(2, 1, b"\xff", ("report", b"", {}))),
               (0.05, n, v), (0.06, late, w), (0.07, *measure(5, 0.1, KpmAction(["DRB.Coffee"])))])
    ProtocolBench(PeriodicTraffic(10, 100).arrivals(1, 0.1), {"periodic": 9}, duration=0.1, ric=tap).run()
    assert len(tap.named("RICsubscriptionResponse")) == 1
    assert [(round(t, 3), cause(m)) for t, m in tap.named("RICsubscriptionFailure")] == [
        (0.02, "duplicate-ric-request-id"), (0.03, "ran-function-id-invalid"), (0.04, "eventTriggerNotSupported"),
        (0.05, "duplicate-action"), (0.06, "ric-subscription-end-time-invalid"), (0.07, "action-not-supported")]


def test_delete_reset_and_nonsense():
    a = KpmAction(NAMES[:1])
    tap = Tap([(0.0, *measure(0, 0.1, a)), (0.0, *measure(1, 0.1, a)),
               (0.25, "RICsubscriptionDeleteRequest", head(0, 1)),
               (0.26, "RICsubscriptionDeleteRequest", head(0, 1)), (0.27, "RICsubscriptionDeleteRequest", head(0, 7)),
               (0.35, "ResetRequest", {"TransactionID": 9, "Cause": {"misc": "om-intervention"}}),
               (0.36, None, b"\xff\xff\xff"), (0.37, "RICqueryRequest", {**head(2, 1), "RICqueryHeader": b"",
                                                                       "RICqueryDefinition": b""}),
               (0.38, "RICcontrolRequest", {**head(3, 1), "RICcontrolHeader": b"", "RICcontrolMessage": b""}),
               (0.39, "E2connectionUpdate", {"TransactionID": 1})])
    ProtocolBench(PeriodicTraffic(10, 100).arrivals(1, 0.6), {"periodic": 9}, duration=0.6, ric=tap).run()
    when = {i: [round(t, 2) for t, m in tap.named("RICindication") if m["RICrequestID"]["ricInstanceID"] == i]
            for i in (0, 1)}
    assert when == {0: [0.1, 0.2], 1: [0.1, 0.2, 0.3]}
    assert [m["RICindicationSN"] for _, m in tap.named("RICindication")
            if m["RICrequestID"]["ricInstanceID"] == 1] == [0, 1, 2]
    assert len(tap.named("RICsubscriptionDeleteResponse")) == 1
    assert [cause(m) for _, m in tap.named("RICsubscriptionDeleteFailure")] == ["request-id-unknown",
                                                                               "ran-function-id-invalid"]
    assert tap.named("ResetResponse")[0][1]["TransactionID"] == 9
    assert [cause(m) for _, m in tap.named("ErrorIndication")] == ["transfer-syntax-error",
                                                                  "message-not-compatible-with-receiver-state"]
    assert cause(tap.named("RICqueryFailure")[0][1]) == "invalid-information-request"
    assert cause(tap.named("RICcontrolFailure")[0][1]) == "control-message-invalid"


def test_waiting_times():
    assert [wait_name(x) for x in (0.001, 0.0011, 0.05, 0.3, 1.0, 100.0)] == ["w1ms", "w2ms", "w50ms", "w500ms", "w1s",
                                                                            "w60s"]


# ---------------------------------------------------------------------- the control model
CELLS = [NrCell(pci=1, identity=1600, prbs=51, fc=3.5e9), NrCell(pci=2, identity=1601, prbs=51, fc=3.55e9),
         NrCell(pci=3, identity=1616, prbs=51, fc=3.55e9)]


def drive(sends, levels=(-80.0, -88.0, -95.0), duration=2.0, users=1, tail=None, **more):
    """Phones that stand still: every row of ``levels`` holds for all."""
    frames = int(duration * 100)
    rsrp = np.tile(np.asarray(levels, float), (frames, 1))
    if tail is not None:                                              # other levels from a time on
        rsrp[int(tail[0] * 100):] = tail[1]
    tap = Tap(sends)
    r = DriveTest(CELLS, apps=[Ping(user=u, start=0.3) for u in range(users)], n_users=users, duration=duration,
                  traces=[RadioTrace(rsrp) for _ in range(users)], ric=tap, load=0.0, **more).run()
    return tap, r


def way(tap, u=0):
    """The cells of a phone, by the handovers that worked."""
    return [(h[1], h[2]) for h in tap.driver.links[u].network.handovers if h[3] is not None]


def test_orders_survive_the_trip():
    for kind, v in (("handover", dict(phone=5, target=1601)),
                    ("shares", dict(cell=1600, direction="UL", shares={S1: RrmPolicyRatio(10, 90, 5), S2: None})),
                    ("power", dict(cell=1600, on=False)), ("offset", dict(cell=1600, neighbour=1616, offset=-6)),
                    ("answer", dict(target=None)), ("answer", dict(target=1616))):
        h, m = control_order(kind, **v)
        a = control_asn1()
        (name, body), = a.decode("Control-Message", m).items()
        assert name == kind and a.decode("Control-Header", h)["style"] in range(1, 6)
        assert a.encode("Control-Message", {name: body}) == m
    with pytest.raises(ValueError, match="no such order"):
        control_order("coffee")


def test_phones_and_what_they_hear():
    trigger = control_asn1().encode("Event-Trigger", {"periodic": 500})
    tap, _ = drive([(0.0, *subscribe(0, 2, trigger, ("report", control_asn1().encode("Action-Definition",
                                                                                     {"phones": None}), {})))])
    f = tap.named("E2setupRequest")[0][1]["RANfunctionsAdded"][1]["ranFunctionDefinition"]
    assert [(c.pci, c.prbs, c.on, c.node) for c in read_function(f, 100)] == [(1, 51, True, 100), (2, 51, True, 100)]
    rows = [(t, read_phones(m["RICindicationHeader"], m["RICindicationMessage"]))
            for t, m in tap.named("RICindication")]
    assert [round(t, 2) for t, _ in rows] == [0.5, 1.0, 1.5, 2.0]
    t, last = rows[-1]
    assert last[0].cell == 1600 and last[0].time == pytest.approx(t) and last[0].slices == [Slice(1)]
    assert set(last[0].levels) == {1600, 1601, 1616}
    for cell, level in zip((1600, 1601, 1616), (-80, -88, -95)):
        assert abs(last[0].levels[cell][0] - level) < 4 and last[0].levels[cell][1] <= 0.5


def test_handover_orders():
    tap, _ = drive([(0.8, *order(0, "handover", phone=0, target=1601)),
                    (0.9, *order(1, "handover", phone=0, target=1601)),
                    (1.0, *order(2, "handover", phone=7, target=1601)), (1.1, *order(3, "handover", phone=0, target=5)),
                    (1.2, *order(4, "handover", phone=0, target=1616)),
                    (1.5, *order(5, "handover", phone=0, target=1600))], levels=(-80.0, -88.0, -88.0))
    assert way(tap) == [(1, 2), (2, 3)]
    done = tap.named("RICcontrolAcknowledge")
    assert [m["RICrequestID"]["ricInstanceID"] for _, m in done] == [0, 4]
    assert 0.8 < done[0][0] < 0.95 and done[1][0] > 1.2
    # already there, no such phone, no such cell, and in the end it is at another base station
    assert {m["RICrequestID"]["ricInstanceID"]: cause(m) for _, m in tap.named("RICcontrolFailure")} == {
        1: "control-failed-to-execute", 2: "control-failed-to-execute", 3: "control-message-invalid",
        5: "control-failed-to-execute"}


def test_shares_and_the_state_of_cells():
    ask = "RICqueryRequest", {**head(9, 2), "RICqueryHeader": control_asn1().encode("Query-Header", {"style": 1}),
                              "RICqueryDefinition": control_asn1().encode("Query-Definition", {"cells": [
                                  {"nR-CGI": {"pLMNIdentity": bytes.fromhex("00f110"),
                                              "nRCellIdentity": f"{i:036b}"}} for i in (1600, 1601)]})}
    rows = {S1: RrmPolicyRatio(20, 80, 10), S2: RrmPolicyRatio(30, 100)}
    tap, _ = drive([(0.8, *order(0, "shares", cell=1600, direction="DL", shares=rows)),
                    (0.8, *order(1, "shares", cell=1600, direction="DL", shares={S1: RrmPolicyRatio(80, 90)})),
                    (0.8, *order(2, "offset", cell=1600, neighbour=1616, offset=4)),
                    (0.8, *order(3, "offset", cell=1600, neighbour=1616, offset=7)),
                    (0.9, *ask), (1.0, *order(4, "shares", cell=1600, direction="DL", shares={S1: None})), (1.1, *ask)])
    a, b = (read_states(m["RICqueryOutcome"]) for _, m in tap.named("RICqueryResponse"))
    assert a[1600] == dict(on=True, phones=1, DL=rows, UL={}, offsets={1616: 4})
    assert a[1601] == dict(on=True, phones=0, DL={}, UL={}, offsets={})
    assert b[1600]["DL"] == {S2: rows[S2]}
    bad = {m["RICrequestID"]["ricInstanceID"]: cause(m) for _, m in tap.named("RICcontrolFailure")}
    assert bad == {1: "control-message-invalid", 3: "control-message-invalid"}      # over 100 %, no such value


def test_a_cell_hands_its_phones_over_before_it_sleeps():
    tap, r = drive([(0.8, *order(0, "power", cell=1600, on=False)), (0.82, *order(1, "handover", phone=0, target=1600)),
                    (1.4, *order(2, "power", cell=1600, on=True))], users=2)
    assert way(tap, 0) == way(tap, 1) == [(1, 2)]
    (t, m), (t2, m2) = tap.named("RICcontrolAcknowledge")
    out = control_asn1().decode("Control-Outcome", m["RICcontrolOutcome"])
    assert 0.8 < t < 1.1 and out["moved"] == 2 and t2 == pytest.approx(1.4)
    assert not any(tap.node.radio.asleep)
    assert all(link.network.state == "connected" for link in tap.driver.links)


def test_a_cell_without_neighbours_stays_on():
    tap, _ = drive([(0.8, *order(0, "power", cell=1600, on=False))], levels=(-80.0, -130.0, -130.0), duration=3.5)
    (t, m), = tap.named("RICcontrolFailure")
    assert t == pytest.approx(2.8, abs=0.06) and cause(m) == "control-failed-to-execute"
    assert not tap.node.radio.asleep[0] and not tap.driver.cells[0].closed and way(tap) == []


def test_a_cell_that_is_needed_again_stays_on():
    tap, _ = drive([(0.8, *order(0, "power", cell=1600, on=False)), (1.2, *order(1, "power", cell=1600, on=True))],
                   levels=(-80.0, -130.0, -130.0))
    assert [m["RICrequestID"]["ricInstanceID"] for _, m in tap.named("RICcontrolAcknowledge")] == [1]
    (t, m), = tap.named("RICcontrolFailure")
    assert 1.2 <= t < 1.26 and m["RICrequestID"]["ricInstanceID"] == 0
    assert not tap.node.radio.asleep[0] and not tap.driver.cells[0].closed and tap.driver.reporting == {}


HANDOVER = control_asn1().encode("Event-Trigger", {"handover": None})
INSERT = control_asn1().encode("Action-Definition", {"target": None})


def asked(then, wait="w50ms"):
    return subscribe(0, 2, HANDOVER, ("insert", INSERT, {"ricSubsequentAction": {
        "ricSubsequentActionType": then, "ricTimeToWait": wait}}))


SAME = [NrCell(pci=i + 1, identity=1600 + i, prbs=51) for i in range(3)]


def cross(sends, then=None, answer=None, wait="w50ms"):
    """A phone that loses 20 dB of its first cell, so that two others on the
    same carrier are better; ``answer``: (delay, target) for every
    question."""
    x = np.tile([-80.0, -87.0, -88.5], (200, 1))
    x[100:, 0] = -100.0
    tap = Tap(([(0.0, *asked(then, wait))] if then else []) + list(sends))
    if answer:
        got = tap.got

        class Answering(list):
            def append(self, row):
                got.append(row)
                t, m = row
                if m.name == "RICindication":
                    n, v = order(50 + len(got), "answer", m["RICcallProcessID"], target=answer[1])
                    tap.driver.at(t + answer[0], lambda: tap.node.receive(e2ap_encode(n, v)))

        class Tap2(Tap):
            def connect(self, radio):
                self.got = Answering()
                super().connect(radio)
                self.all = got

        tap = Tap2(tap.sends)
    DriveTest(SAME, apps=[Ping(start=0.3)], duration=2.0, traces=[RadioTrace(x)], ric=tap, load=0.0,
              control=ControlConfig(ttt=0.1), seed=3).run()
    if answer:
        tap.got = tap.all
    return tap


def test_questions_about_handovers():
    free = cross([])
    assert way(free)[0] == (1, 2)                                     # left alone it takes the strongest
    tap = cross([], "continue", (0.01, 1602))
    t, m = tap.named("RICindication")[0]
    phone, cell, near = read_question(m["RICindicationMessage"])
    assert (phone, cell) == (0, 1600) and m["RICindicationType"] == "insert" and near[0][0] == 1601
    assert way(tap)[0] == (1, 3)
    ack = tap.named("RICcontrolAcknowledge")[0]
    assert ack[1]["RICcallProcessID"] == m["RICcallProcessID"] and t < ack[0] < t + 0.2


def test_questions_without_an_answer():
    tap = cross([], "continue")
    first = tap.named("RICindication")[0][0]
    h = next(h for h in tap.driver.links[0].network.handovers)
    assert (h[1], h[2]) == (1, 2)                                     # it waits, then the target prepares itself
    assert h[0] == pytest.approx(first + 0.05 + ControlConfig().preparation, abs=0.01)
    tap = cross([], "wait")
    assert way(tap) == [] and len(tap.named("RICindication")) > 1                   # it asks again and again


def test_answers_that_come_too_late_or_make_no_sense():
    late = cross([], "wait", (0.08, 1602))
    assert way(late) == [] and {cause(m) for _, m in late.named("RICcontrolFailure")} == {"control-timer-expired"}
    stay = cross([], "continue", (0.01, None))
    assert way(stay) == [] and stay.named("RICcontrolAcknowledge")
    wrong = cross([], "continue", (0.01, 1616))
    assert {cause(m) for _, m in wrong.named("RICcontrolFailure")} == {"control-message-invalid"}
    n, v = order(0, "answer", b"\0\0\0\7", target=1602)
    lost = cross([(0.5, n, v)])
    assert cause(lost.named("RICcontrolFailure")[0][1]) == "ric-call-process-id-invalid"


@pytest.mark.parametrize("rules, first", [
    ([Preference("prefer", [1602])], (1, 3)), ([Preference("avoid", [1601])], (1, 3)),
    ([Preference("forbid", [1601])], (1, 3)), ([Preference("shall", [1602])], (1, 3)),
    ([Preference("forbid", [1601, 1602])], None), ([Preference("shall", [9999])], None),
    ([Preference("forbid", [1601], phones=[4])], (1, 2)), ([Preference("forbid", [1601], phones=[4, 0])], (1, 3)),
    ([Preference("forbid", [1601], slice=Slice(2))], (1, 2)), ([Preference("forbid", [1601], slice=1)], (1, 3)),
    ([Preference("prefer", [1602]), Preference("avoid", [1602])], (1, 2))])
def test_rules_for_handovers(rules, first):
    assert all(Preference.read(control_asn1().decode("Action-Definition", p.encode())["preference"]) == p
               for p in rules)
    tap = cross([(0.0, *subscribe(0, 2, HANDOVER, *(("policy", p.encode(), {}) for p in rules)))])
    assert (way(tap) or [None])[0] == first


def test_one_controller_decides():
    tap = cross([(0.1, *asked("wait")), (0.1, *asked("wait"))])
    tap2 = cross([(0.1, "RICsubscriptionRequest", {**asked("wait")[1], **head(1, 2)})], "wait")
    assert cause(tap.named("RICsubscriptionFailure")[0][1]) == "duplicate-ric-request-id"
    assert cause(tap2.named("RICsubscriptionFailure")[0][1]) == "function-resource-limit"


def test_a_bench_has_nothing_to_hand_over():
    tap = Tap([(0.0, *asked("wait")), (0.0, *order(1, "power", cell=0x10, on=False)),
               (0.0, *order(2, "handover", phone=0, target=0x10)), (0.1, *order(3, "shares", cell=0x10, direction="DL",
                                                                              shares={S1: RrmPolicyRatio(0, 10)}))])
    r = ProtocolBench(apps=[Download(qos=(9, S1))], duration=0.5, ric=tap).run()
    assert [cause(m) for _, m in tap.named("RICsubscriptionFailure")] == ["action-not-supported"]
    assert [cause(m) for _, m in tap.named("RICcontrolFailure")] == ["control-failed-to-execute"] * 2
    assert len(tap.named("RICcontrolAcknowledge")) == 1
    use = tap.node.radio.meter
    assert use.value("RRU.PrbDl", 0.2, 0.5, 0) <= 11 and r.driver.stacks


def test_phone_numbers_are_those_of_the_core_network():
    assert phone_id(3)["gNB-UEID"]["amf-UE-NGAP-ID"] == 3
