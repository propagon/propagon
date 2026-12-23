"""The aligned packed encoding, the ASN.1 compiler and the messages of the
O-RAN E2 interface."""
import math

import pytest

from propagon.oran.messages import (E2apMessage, e2ap_asn1, e2ap_decode, e2ap_describe, e2ap_encode, e2sm_asn1,
                                    e2sm_decode, e2sm_encode)
from propagon.stack import Asn1, compile_asn1
from propagon.stack.asn1 import _read_real, _real


def codecs(text):
    table = compile_asn1(text)
    return Asn1(table, aligned=True), Asn1(table)


# ITU-T X.691 (02/2021) Annex A.1; a SET is encoded like a SEQUENCE in the order of its tags
RECORD = """
PersonnelRecord ::= SEQUENCE { name Name, number EmployeeNumber, title [0] VisibleString, dateOfHire [1] Date,
    nameOfSpouse [2] Name, children [3] IMPLICIT SEQUENCE OF ChildInformation DEFAULT {} }
ChildInformation ::= SEQUENCE { name Name, dateOfBirth [0] Date }
Name ::= [APPLICATION 1] IMPLICIT SEQUENCE { givenName VisibleString, initial VisibleString, familyName VisibleString }
EmployeeNumber ::= [APPLICATION 2] IMPLICIT INTEGER
Date ::= [APPLICATION 3] IMPLICIT VisibleString -- YYYYMMDD
"""


def person(given, initial, family):
    return dict(givenName=given, initial=initial, familyName=family)


def test_x691_personnel_record():
    value = dict(name=person("John", "P", "Smith"), title="Director", number=51, dateOfHire="19710917",
                 nameOfSpouse=person("Mary", "T", "Smith"),
                 children=[dict(name=person("Ralph", "T", "Smith"), dateOfBirth="19571111"),
                           dict(name=person("Susan", "B", "Jones"), dateOfBirth="19590717")])
    aligned, unaligned = codecs(RECORD)
    a = bytes.fromhex("80044A6F 686E0150 05536D69 74680133 08446972 6563746F 72083139 37313039 3137044D 61727901"
                      "5405536D 69746802 0552616C 70680154 05536D69 74680831 39353731 31313105 53757361 6E014205"
                      "4A6F6E65 73083139 35393037 3137")
    u = bytes.fromhex("824ADFA3 700D005A 7B74F4D0 02661113 4F2CB8FA 6FE410C5 CB762C1C B16E0937 0F2F2035 0169EDD3"
                      "D340102D 2C3B3868 01A80B4F 6E9E9A02 18B96ADD 8B162C41 69F5E787 700C2059 5BF765E6 10C5CB57"
                      "2C1BB16E")
    assert aligned.encode("PersonnelRecord", value) == a and len(a) == 94
    assert unaligned.encode("PersonnelRecord", value) == u and len(u) == 84
    assert aligned.decode("PersonnelRecord", a) == value == unaligned.decode("PersonnelRecord", u)


def test_x691_extension_groups():
    # Annex A.4; three digits of a NumericString are twelve bits
    aligned, unaligned = codecs("""
    Ax ::= SEQUENCE { a INTEGER (250..253), b BOOLEAN,
        c CHOICE { d INTEGER, ..., [[ e BOOLEAN, f IA5String ]], ... },
        ..., [[ g BIT STRING (SIZE(12)), h BOOLEAN OPTIONAL ]],
        ..., i OCTET STRING OPTIONAL, j PrintableString OPTIONAL }
    """)
    value = dict(a=253, b=True, c=dict(e=True), g="001000110100", h=True)
    for codec, data in ((aligned, "9E000180 010291A4"), (unaligned, "9E000600 040A4690")):
        assert codec.encode("Ax", value) == bytes.fromhex(data)
        assert codec.decode("Ax", bytes.fromhex(data)) == value


@pytest.mark.parametrize("bounds, value, data", [
    ("0..254", 1, "01"), ("0..255", 1, "01"), ("0..256", 1, "0001"), ("0..65535", 258, "0102"),
    ("0..65536", 258, "400102"), ("0..4294967295", 1, "0001"), ("0..4294967295", 4294967295, "C0FFFFFFFF"),
    ("5..5", 5, "00"), ("-1..1", 1, "80"), ("0..1099511627775", 1 << 32, "800100000000")])
def test_aligned_whole_numbers(bounds, value, data):
    # X.691 Clause 11.5.7: a bit field, one octet, two octets, or a length and as few octets as possible
    codec, _ = codecs(f"N ::= INTEGER ({bounds})")
    assert codec.encode("N", value).hex().upper() == data
    assert codec.decode("N", bytes.fromhex(data)) == value


def test_aligned_strings():
    codec, _ = codecs("""S ::= SEQUENCE { flag BOOLEAN, two OCTET STRING (SIZE(2)), three OCTET STRING (SIZE(3)),
        some OCTET STRING, bits BIT STRING (SIZE(18)), text UTF8String }""")
    value = dict(flag=True, two=b"\1\2", three=b"abc", some=b"", bits="1" * 18, text="\u00b5")
    data = codec.encode("S", value)
    # two octets follow at once, longer strings begin with an octet
    assert data.hex() == "808100" + "616263" + "00" + "ffffc0" + "02c2b5"
    assert codec.decode("S", data) == value
    long = bytes(range(256)) * 300                                     # 76,800 octets: 64K, then the rest
    data = codec.encode("S", dict(value, some=long))
    assert codec.decode("S", data)["some"] == long
    assert data[6:7] == b"\xc4" and data[7 + 65536:][:2] == bytes([0x80 | 11264 >> 8, 11264 & 255])


def test_real_numbers():
    # X.690 Clause 8.5 with the restrictions of Clause 11.3
    for x, data in ((0.0, ""), (-0.0, "43"), (math.inf, "40"), (-math.inf, "41"), (math.nan, "42"), (1.0, "800001"),
                    (-0.5, "c0ff01"), (0.15625, "80fb05"), (1e300, None), (5e-324, "81fbce01"), (0.1, None)):
        coded = _real(x)
        assert data is None or coded.hex() == data
        back = _read_real(coded)
        assert back == x and math.copysign(1, back) == math.copysign(1, x) or x != x and back != back
    assert _read_real(bytes([0x03]) + b"1.5E1") == 15.0                 # a decimal number (ISO 6093 NR3)


# ------------------------------------------------------------------- the compiler
ELEMENTS = """
A-Constants DEFINITIONS AUTOMATIC TAGS ::= BEGIN
id-speed INTEGER ::= 7
id-name INTEGER ::= 300
maxItems INTEGER ::= 3
END
A-Containers DEFINITIONS AUTOMATIC TAGS ::= BEGIN
IMPORTS maxItems FROM A-Constants;
Criticality ::= ENUMERATED { reject, ignore, notify }
A-IES ::= CLASS { &id INTEGER (0..65535) UNIQUE, &criticality Criticality, &Value, &presence Presence }
    WITH SYNTAX { ID &id CRITICALITY &criticality TYPE &Value PRESENCE &presence }
Presence ::= ENUMERATED { optional, conditional, mandatory }
ProtocolIE-Container {A-IES : IEsSetParam} ::= SEQUENCE (SIZE (0..65535)) OF ProtocolIE-Field {{IEsSetParam}}
ProtocolIE-Field {A-IES : IEsSetParam} ::= SEQUENCE {
    id A-IES.&id ({IEsSetParam}), criticality A-IES.&criticality ({IEsSetParam}{@id}),
    value A-IES.&Value ({IEsSetParam}{@id}) }
Move ::= SEQUENCE { elements ProtocolIE-Container {{MoveIEs}}, ... }
MoveIEs A-IES ::= { { ID id-speed CRITICALITY reject TYPE Speed PRESENCE mandatory } |
    { ID id-name CRITICALITY ignore TYPE Names PRESENCE optional }, ... }
Speed ::= INTEGER (0..500, ...)
Names ::= SEQUENCE (SIZE (1..maxItems)) OF PrintableString (SIZE (1..20, ...))
END
"""


def test_containers_of_elements():
    codec, _ = codecs(ELEMENTS)
    value = dict(elements=dict(speed=120, name=["car", "bus"]))
    data = codec.encode("Move", value)
    # extension bit, 2 elements, id 7, reject, 3 octets of speed, id 300, ignore, the names
    assert data.hex() == "00" "0002" "0007" "00" "03" "000078" "012c" "40" "08" "42636172" "08627573"
    assert codec.decode("Move", data) == value
    with pytest.raises(ValueError, match="speed"):
        codec.encode("Move", dict(elements=dict(name=["car"])))
    with pytest.raises(ValueError, match="colour"):
        codec.encode("Move", dict(elements=dict(speed=1, colour=3)))


def test_unknown_elements_survive():
    old, _ = codecs(ELEMENTS)
    new, _ = codecs(ELEMENTS.replace("id-name INTEGER ::= 300", "id-name INTEGER ::= 301"))
    data = new.encode("Move", dict(elements=dict(speed=3, name=["car"])))
    got = old.decode("Move", data)["elements"]
    assert got["speed"] == 3 and got["unknown301"]["criticality"] == "ignore"
    assert old.encode("Move", dict(elements=got)) == data


def test_elements_that_have_to_be_there():
    lax, _ = codecs(ELEMENTS.replace("Speed PRESENCE mandatory", "Speed PRESENCE optional"))
    data = lax.encode("Move", dict(elements=dict(name=["car"])))
    with pytest.raises(ValueError, match="speed"):
        codecs(ELEMENTS)[0].decode("Move", data)


def test_compiler_names_what_is_missing():
    with pytest.raises(ValueError, match="Wheel"):
        compile_asn1("Car ::= SEQUENCE { wheels SEQUENCE OF Wheel }")


# ---------------------------------------------------------------------------- E2
def test_e2ap_message():
    # TS 104 039: procedure code 9, criticality reject, elements 29 and 5
    request = E2apMessage("RICsubscriptionDeleteRequest",
                          {"RICrequestID": dict(ricRequestorID=1, ricInstanceID=0), "RANfunctionID": 2})
    data = request.encode()
    assert data.hex() == "0009001200000200" + "1d0005000001000000" + "0500020002"
    back = e2ap_decode(data)
    assert back == request and back["RANfunctionID"] == 2 and back.get("Cause") is None
    assert (back.kind, back.procedure) == ("initiatingMessage", "RICsubscriptionDelete")
    assert "RICrequestID (id 29, reject, mandatory)" in e2ap_describe("RICsubscriptionDeleteRequest", 3)
    with pytest.raises(ValueError, match="RANfunctionID"):
        e2ap_encode("RICsubscriptionDeleteRequest", {"RICrequestID": dict(ricRequestorID=1, ricInstanceID=0)})
    with pytest.raises(ValueError, match="no message"):
        e2ap_encode("RICsubscribe", {})
    with pytest.raises(ValueError, match="kind"):
        e2ap_decode(b"\x80\0\1\0")                                  # of a later version


def test_e2ap_tables_are_complete():
    # TS 104 039 Table 8.1-1 and 8.1-2: class 1 procedures with their answers, class 2 without
    kinds = {k: {r[0] for r in e2ap_asn1().types[k][3]} for k in
             ("InitiatingMessage", "SuccessfulOutcome", "UnsuccessfulOutcome")}
    assert len(kinds["InitiatingMessage"]) == 16
    assert kinds["InitiatingMessage"] - kinds["SuccessfulOutcome"] == {
        "RICindication", "RICserviceQuery", "ErrorIndication", "RICsubscriptionDeleteRequired"}
    assert kinds["SuccessfulOutcome"] - kinds["UnsuccessfulOutcome"] == {"Reset"}
    assert e2ap_asn1().aligned and e2sm_asn1().aligned


def test_kpm_values():
    cell = {"nR-CGI": {"pLMNIdentity": b"\x00\xf1\x10", "nRCellIdentity": f"{0x123:036b}"}}
    label = [{"measLabel": {"noLabel": "true"}},
             {"measLabel": {"sliceID": {"sST": b"\1", "sD": b"\0\0\7"}, "fiveQI": 9}}]
    action = {"ric-Style-Type": 1, "actionDefinition-formats": {"actionDefinition-Format1": {
        "measInfoList": [{"measType": {"measName": "RRU.PrbDl"}, "labelInfoList": label}], "granulPeriod": 100,
        "cellGlobalID": cell}}}
    data = e2sm_encode("E2SM-KPM-ActionDefinition", action)
    assert e2sm_decode("E2SM-KPM-ActionDefinition", data) == action
    report = {"indicationMessage-formats": {"indicationMessage-Format1": {
        "measData": [{"measRecord": [{"integer": 41}, {"real": 12.5}, {"noValue": None}]}], "granulPeriod": 100}}}
    data = e2sm_encode("E2SM-KPM-IndicationMessage", report)
    assert e2sm_decode("E2SM-KPM-IndicationMessage", data) == report
