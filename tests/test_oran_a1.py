"""A1 policies: ETSI TS 103 988 V9.0.0."""
import json

import pytest

from propagon.oran import (Policy, energy_policy, load_policy, policy_problems, policy_types, slice_policy,
                           steering_policy)
from propagon.stack import NrCell, Slice

CELLS = [NrCell(pci=i, identity=100 + i, plmn="24835") for i in range(3)]
LOAD = "ORAN_LoadBalancing_1.0.2"


def test_all_policy_types_of_the_standard_are_there():
    types = policy_types()
    assert set(types) == {
        "ORAN_QoSTarget_4.0.1", "ORAN_QoETarget_4.0.1", "ORAN_TrafficSteeringPreference_4.0.1",
        "ORAN_QoSandTSP_4.0.1", "ORAN_QoEandTSP_4.0.1", "ORAN_UELevelTarget_3.0.1", "ORAN_SliceSLATarget_3.0.0",
        "ORAN_LoadBalancing_1.0.2", "ORAN_EnergySaving_2.0.0"}
    for name, schema in types.items():
        assert schema["$id"].endswith("/a1td/" + name.lower())
        assert "UeId" in schema["$defs"]["https://schemas.o-ran.org/jsonschemas/a1td/common_1.0.0"]["$defs"]


def test_examples_of_the_standard():
    """Annex A.4.1, A.2.2 and A.7."""
    cell = {"mcc": "248", "mnc": "35"}
    steer = {"scope": {"ueId": {"guRanUeId": {"globalGnbId": {
        "plmnId": cell, "gnbId": {"gnbIdLength": 25, "gnbIdValue": 6028163}}, "ranUeId": "0000000000000855"}}},
        "tspResources": [{"cellIdList": [{"plmnId": cell, "cId": {"ncI": n}} for n in (39, 40)],
                          "preference": "PREFER"}]}
    p = Policy("ORAN_TrafficSteeringPreference_4.0.1", steer)
    assert p.phone is None and p.slice is None and p.cells is None
    quality = {"scope": {"sliceId": {"sst": 11, "sd": "456DEF", "plmnId": cell}, "qosId": {"5qI": 67},
                         "cellId": {"plmnId": cell, "cId": {"ncI": 24}}},
               "qosObjectives": {"gfbr": 1000, "mfbr": 500, "pdb": 120}}
    p = Policy("ORAN_QoSTarget_4.0.1", quality, "mine")
    assert (p.id, p.slice, p.cells) == ("mine", Slice(11, 0x456DEF), [24])
    p.set_status(2.0, False, "SCOPE_NOT_APPLICABLE")
    assert p.status == {"enforceStatus": "NOT_ENFORCED", "enforceReason": "SCOPE_NOT_APPLICABLE"}


def test_written_policies():
    p = slice_policy(Slice(1, 5), guaranteed_dl=20e6, max_dl_delay=0.02, priority=2, cells=CELLS[:1])
    assert p.body["sliceSlaObjectives"] == {"guaDlThptPerSlice": 20000, "maxDlPacketDelayPerUe": 20,
                                            "dlSlicePriority": 2}
    assert p.body["sliceSlaResources"]["cellIdList"] == [{"plmnId": {"mcc": "248", "mnc": "35"},
                                                          "cId": {"ncI": 100}}]
    assert p.slice == Slice(1, 5)
    p = steering_policy(phone=7, prefer=CELLS[:2], forbid=[102])
    assert p.phone == 7 and [r["preference"] for r in p.body["tspResources"]] == ["PREFER", "FORBID"]
    p = load_policy(CELLS[0], 0.6, CELLS[1:])
    assert p.cells == [100] and p.body["lbObjectives"] == {"targetPrbUsg": 60, "prbUsgType": 1}
    p = energy_policy(CELLS, saving=0.2, never_off=CELLS[:1], max_dl=0.3)
    assert p.cells == [100, 101, 102] and p.body["esObjectives"] == {"esPercentage": 20}
    assert p.body["esResources"][0]["prbTotalDl"] == 30
    assert energy_policy(CELLS, max_ul=0.5).body["esResources"][0]["prbTotalUl"] == 50
    again = Policy.from_json(p.type, p.to_json(), p.id)
    assert again == p and json.loads(p.to_json(2)) == p.body


@pytest.mark.parametrize("body, wrong", [
    ({}, "scope is missing"),
    ({"scope": {}}, "cellId is missing"),
    ({"scope": {"cellId": {"plmnId": {"mcc": "1", "mnc": "01"}, "cId": {"ncI": 1}}}}, "does not look like"),
    ({"scope": {"cellId": {"plmnId": {"mcc": "001", "mnc": "01"}, "cId": {"ncI": 2 ** 36}}}}, "above 68719476735"),
    ({"scope": {"cellId": {"plmnId": {"mcc": "001", "mnc": "01"}, "cId": {}}}}, "is missing"),
    ({"lbObjectives": {"targetPrbUsg": "60", "prbUsgType": 1}}, "is not of type number"),
    ({"more": 1}, "policy.more does not belong there")])
def test_wrong_policies_are_refused(body, wrong):
    assert any(wrong in x for x in policy_problems(LOAD, body))
    with pytest.raises(ValueError, match=wrong):
        Policy(LOAD, body)


def test_unknown_types_and_empty_statements():
    assert "no such policy type" in policy_problems("ORAN_Coffee_1.0.0", {})[0]
    with pytest.raises(ValueError, match="empty"):
        slice_policy(1)
    with pytest.raises(ValueError, match="missing"):
        energy_policy(CELLS)
    with pytest.raises(ValueError, match="missing"):
        steering_policy(prefer=CELLS)                                 # for whom?


def test_the_status_keeps_its_history():
    p = load_policy(CELLS[0], 0.6, CELLS[1:])
    assert not p.enforced and p.history == []
    for t, ok in ((1.0, False), (2.0, False), (3.0, True), (4.0, True), (5.0, False)):
        p.set_status(t, ok)
    assert [t for t, _ in p.history] == [1.0, 3.0, 5.0] and not p.enforced
    assert p.history[1][1] == {"enforceStatus": "ENFORCED"}
    with pytest.raises(ValueError):
        p.set_status(6.0, False, "NO_IDEA")
