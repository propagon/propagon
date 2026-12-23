"""Decode the simulated traffic on the O-RAN E2 interface with Wireshark and
compare it with what Propagon meant to send.

    python3 tools/check_e2_wireshark.py [result.json]

Needs ``tshark`` 4.0 or newer; the numbers in the docs are from 4.6.4.

Two base stations with two cells each serve four phones that move. Several
controllers steer them and ask for measurements in all six styles; one of them
also asks for things that do not exist, so that every kind of message that
Propagon sends is in the capture. The names and values of all elements of E2AP
and of the KPM service model are compared one by one, and the checksum of
every SCTP packet.

What Wireshark cannot know: the control model is Propagon's own, so its
elements are compared as bytes only (``tools/check_e2_codec.py`` has two other
decoders for them). Wireshark has version 3 of the KPM model and Propagon has
version 6 of ETSI TS 104 300. Additions behind an extension marker are left
out where Wireshark skips them; of the longer time stamps it reads the first
half; and the conditions of report style 3 have another structure since then,
so the comparison ends there. Wireshark stops when it finds nothing where the
messages of the NG setup belong in an E2 setup, which is at the end; version
4.2 also stops at real numbers whose mantissa fits into one byte, such as 0
and 1 (an assertion of its own).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from propagon.oran import (Condition, EnergySaver, KpmAction, KpmJobs, KpmModel, Label, LoadBalancer,  # noqa: E402
                           Preference, Ric, SliceAssurance, TrafficSteering, XApp, slice_policy, steering_policy,
                           write_e2_pcap)
from propagon.oran.messages import e2ap_asn1, e2sm_asn1  # noqa: E402
from propagon.stack import Download, DriveTest, Meter, NrCell, Ping, RadioTrace, Slice  # noqa: E402

KPM = {"ranFunctionDefinition": "RANfunction-Description", "ricEventTriggerDefinition": "EventTriggerDefinition",
       "ricActionDefinition": "ActionDefinition", "RICindicationHeader": "IndicationHeader",
       "RICindicationMessage": "IndicationMessage"}
CHANGED = "matchingCond"                                              # another structure since version 3
WIDE, FAST = Slice(1), Slice(1, 0x00ABCD)


class Curious(XApp):
    """Asks for everything, and for some things that nobody has."""
    priority = -1

    def on_node(self, node):
        names = ["DRB.UEThpDl", "RRU.PrbUsedDl", "RRC.ConnMean"]
        for c in node.cells:
            self.measure(names, 0.5, c.pci)
            self.measure({"DRB.UEThpDl": [Label(), Label(slice=WIDE), Label(five_qi=9), Label(slice=1)],
                          "CARR.PDSCHMCSDist": [Label(bins=(1, 1, m)) for m in (1, 10, 20)],
                          "DRB.PdcpSduVolumeDL": Label(total=True)}, 0.5, c.pci, granularity=0.1)
            self.measure(names[:2], 0.5, c.pci, phones=0)
            self.measure(names[:2], 0.5, c.pci, phones=[0, 1, 2])
            self.measure(names[:2], 0.5, c.pci, where=[Condition("rsrp", ">", -100), Condition("slice", "=", WIDE)])
            self.measure("RRU.PrbDl", 0.5, c.pci, only={"RRU.PrbDl": [(">", 5, True), ("=", 0)]})
            self.measure(names[:2], 1.0, c.pci, where={
                "DRB.UEThpDl": [Condition("5qi", "=", 9)], "RRU.PrbUsedDl": [Condition("gbr", or_next=True),
                                                                             Condition("rsrp", ">", -90)]})
        self.measure("L1M.DL-SS-RSRP.SSB", 1.0, node=node.id)
        cell = node.cells[0]
        jobs = KpmJobs({1: KpmAction(names, 0.5, cell.identity), 7: KpmAction(names[0], 0.5, cell.identity, phones=1)})
        self.ric.subscribe_kpm(self, node.id, jobs, 0.5)
        self.prefer(node.id, Preference("avoid", [cell.pci], slice=FAST))
        self.after(1.0, lambda: self.ask_cells(node.id, lambda state: None))
        self.after(1.5, lambda: self.wrong(node.id))
        self.after(2.0, lambda: self.set_offset(cell.pci, next(c for c in self.cells if c != cell.pci), 3))

    def wrong(self, node: int):
        """Requests that have to be refused."""
        ask, head = self.ric._send, lambda n, function: {
            "RICrequestID": dict(ricRequestorID=99, ricInstanceID=n), "RANfunctionID": function}
        details = {"ricEventTriggerDefinition": b"\0", "ricAction-ToBeSetup-List": [
            {"ricActionID": 0, "ricActionType": "report", "ricActionDefinition": b"\0"}]}
        ask(node, "RICsubscriptionRequest", {**head(1, 77), "RICsubscriptionDetails": details})
        ask(node, "RICsubscriptionDeleteRequest", head(2, 1))
        ask(node, "RICcontrolRequest", {**head(3, 1), "RICcontrolHeader": b"\1\2", "RICcontrolMessage": b"\3"})
        ask(node, "RICqueryRequest", {**head(4, 1), "RICqueryHeader": b"\1", "RICqueryDefinition": b"\2"})
        ask(node, "E2nodeConfigurationUpdate", {"TransactionID": 3})  # only base stations may send this

    def on_lost(self, node):
        """Nothing: :class:`Ric` drops the subscriptions."""


def scenario() -> Ric:
    """The base stations, phones and controllers of the capture."""
    cells = [NrCell(pci=10 + k, identity=(0x500 + k // 2) << 4 | k % 2, prbs=51, fc=(3.5e9, 3.6e9)[k % 2])
             for k in range(4)]
    s, t = 12.0, np.arange(1200) / 1200
    level = [np.stack([-75 - 40 * x, -83 - 40 * x, -115 + 40 * x, -122 + 40 * x], 1)
             for x in (t, 0.2 * t, 1 - t, 0.8 + 0.1 * t)]
    apps = [Download(user=0, start=0.5, qos=(9, WIDE)), Download(user=1, start=1.0, qos=(9, FAST)),
            Download(user=2, start=1.5, size=4e6, qos=(9, WIDE)), Ping(user=3, start=0.5)]
    policies = [slice_policy(FAST, guaranteed_dl=20e6), steering_policy(phone=3, prefer=cells[2:3])]
    ric = Ric([TrafficSteering(), SliceAssurance({WIDE: 10e6}), LoadBalancer(patience=2.0), EnergySaver(patience=3.0),
               Curious()], policies)
    test = DriveTest(cells, apps=apps, n_users=4, duration=s, traces=[RadioTrace(x) for x in level], load=0.0,
                     ric=ric, meter=Meter(watts=200.0), actions=[
                         (6.0, lambda _: ric._send(0x500, "ResetRequest", {"TransactionID": 9, "Cause": {
                             "misc": "om-intervention"}})),
                         (8.0, lambda _: ric.disconnect(0x501)), (9.0, lambda _: ric.reconnect(0x501))])
    test.run()
    return ric


# ----------------------------------------------------------------- what Propagon sent
def leaves(codec, t, v, name=None, inside=None):
    """[name, value, later] of every value of an ASN.1 type in the order of
    the message: choices by the name of the alternative, lists by their
    length, strings in hexadecimal digits; ``later``: names of the extension
    additions that it belongs to. Default values are not sent. Contents of a
    service model go to the list ``inside``."""
    def go(t, v, name=None):
        return leaves(codec, t, v, name, inside)

    label = name
    while isinstance(t, str):
        label, t = t, codec.types[t]
    kind, name = t[0], name or (label if t[0] in "ioteurpbl" else None)
    if kind in "sc":
        if kind == "c":
            (alternative,), root = v, {m[0] for m in t[1]}
            yield [name, alternative, () if alternative in root else (alternative,)]
        for m in t[1]:
            if m[0] in v and not (m[2:3] == [2] and v[m[0]] == m[3]):
                yield from go(m[1], v[m[0]], m[0])
        for group in t[2] if len(t) > 2 else ():
            for m in group[1] if group[0] == "[[" else [group]:
                if m[0] in v:
                    for leaf in go(m[1], v[m[0]], m[0]):
                        yield [*leaf[:2], (m[0], *leaf[2])]
    elif kind == "x":
        rows = t[3]
        if len(rows) == 1 and not (isinstance(v, dict) and list(v) == [rows[0][0]]):
            v = {rows[0][0]: v}
        (k, x), = v.items()
        _, key, criticality, of, _ = next(r for r in rows if r[0] == k)
        yield from ([None, key, ()], ["criticality", criticality, ()])
        yield from go(of, x)
    elif kind == "f":
        yield [name, len(v), ()]
        for r in t[3][3]:
            if r[0] in v:
                yield from go(t[3], {r[0]: v[r[0]]})
    elif kind == "l":
        yield [name, len(v), ()]
        for x in v:
            yield from go(t[3], x)
    elif kind == "o" and not isinstance(v, bytes):                    # contains another message
        yield [name, None, ()]
        yield from go(t[3], v)
    elif kind == "t":
        n = (len(v) + 7) // 8
        yield [name, int(v.ljust(8 * n, "0"), 2).to_bytes(n, "big").hex(), ()]
    elif kind != "n":
        yield [name, v.hex() if isinstance(v, bytes) else v, ()]
        if kind == "o" and inside is not None and name in KPM:
            inside.append((f"E2SM-KPM-{KPM[name]}", v))


def content(ric, record) -> tuple[list, list]:
    """(the values of E2AP, the values of every KPM element) of a message."""
    codec, inside, sm = e2ap_asn1(), [], e2sm_asn1()
    v, m = codec.decode("E2AP-PDU", record.data), record.message
    outer = list(leaves(codec, "E2AP-PDU", v, None, inside))
    if m.name == "E2setupRequest":
        inside = [x for x, f in zip(inside, m["RANfunctionsAdded"]) if f["ranFunctionOID"] == KpmModel.oid]
    elif m.get("RANfunctionID") != 1 or m.get("RICrequestID", {}).get("ricRequestorID") == 99:
        inside = []                                                   # the other model, or a request without a sense
    return outer, [list(leaves(sm, name, sm.decode(name, data))) for name, data in inside]


# ----------------------------------------------------------------- what Wireshark reads
NOT_SENT = re.compile(r"setup-frame|unmapped-ran|not-known|not-recognised|no-match|version|timestamp-string|"
                      r"dissector")


def is_model(f) -> bool:
    return "E2SM_KPM_" in f.get("name") and f.get("name").endswith("_element")


def read(tree):
    """(name, text, value) of every field, but not of a KPM element inside
    of an E2AP message."""
    for f in tree:
        name = f.get("name")
        if name.startswith(("e2ap.", "kpm-v2.")) and not name.endswith("_element") and not NOT_SENT.search(name):
            yield name.split(".", 1)[1], f.get("showname").split(": ", 1)[-1], f.get("show")
        if not is_model(f):
            yield from read(f)


def same(mine, theirs) -> bool:
    (name, v, _), (other, text, show) = mine, theirs
    if name is not None and name.replace("-", "_") != re.sub(r"_\d\d$", "", other):
        return False
    if v is None:
        return True
    if name == "colletStartTime":                                     # NTP format, Wireshark knows the seconds only
        return v.startswith(show.replace(":", ""))
    if isinstance(v, float):
        return abs(float(show) - v) <= 1e-6 * max(1, abs(v))
    if v == "":
        return show == "" or text == "<MISSING>"
    return show == str(v) or show.replace(":", "") == v or re.sub(r" \(-?\d+\)$", "", text) == v


def short(v) -> bool:
    """A real number with a mantissa of one byte at most."""
    if not isinstance(v, float):
        return False
    n = abs(v.as_integer_ratio()[0])
    return n // max(n & -n, 1) < 256


def compare(mine: list, theirs: list, res: Counter) -> tuple | None:
    """Count what is the same; gives the first difference."""
    k = 0
    for i, leaf in enumerate(mine):
        if k < len(theirs) and same(leaf, theirs[k]):
            k += 1
            res["values_compared"] += 1
        elif leaf[2]:                                                 # an extension that this Wireshark does not have
            res["values_added_later"] += 1
        elif k == len(theirs) and (leaf[1] == "" or short(leaf[1])):
            res["values_after_a_stop"] += len(mine) - i
            return None
        else:
            return leaf, theirs[k] if k < len(theirs) else None
        if leaf[0] == CHANGED:
            res["values_with_another_structure"] += len(mine) - i - 1
            return None
    return None if k == len(theirs) else (None, theirs[k])


def main(out=None) -> int:
    ric, res, wrong, names = scenario(), Counter(), [], Counter()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "e2.pcap"
        n = write_e2_pcap(path, ric)
        x = subprocess.run(["tshark", "-r", str(path), "-o", "sctp.checksum:crc-32c", "-T", "pdml"],
                           capture_output=True, text=True)
        if x.returncode:
            raise SystemExit(x.stderr)
    packets = list(ET.fromstring(x.stdout))
    assert n == len(packets) == len(ric.log)
    for i, (p, r) in enumerate(zip(packets, ric.log)):
        names[r.name] += 1
        res["checksums_right"] += any(f.get("name") == "sctp.checksum.status" and f.get("show") == "1"
                                      for f in p.iter("field"))
        res["malformed_for_wireshark"] += any(f.get("name") == "_ws.malformed" for f in p.iter())
        there = next((x for x in p.iter("proto") if x.get("name") == "e2ap"), None)
        outer, inner = content(ric, r)
        theirs = [] if there is None else list(read(there))
        found = [] if there is None else [f for f in there.iter("field") if is_model(f)]
        rows = [("E2AP", outer, theirs)] + [("KPM", a, list(read(b))) for a, b in zip(inner, found)]
        res["kpm_elements"] += len(inner)
        if len(inner) != len(found):
            wrong.append((i + 1, r.name, f"{len(inner)} elements of KPM, Wireshark has {len(found)}"))
        for part, a, b in rows:
            bad = compare(a, b, res)
            if bad:
                wrong.append((i + 1, r.name, part, *bad))
    version = subprocess.run(["tshark", "-v"], capture_output=True, text=True).stdout.split("\n")[0]
    res = dict(wireshark=re.search(r"\d+\.\d+\.\d+", version)[0], messages=n, bytes=sum(len(r.data) for r in ric.log),
               **res, by_name=dict(names.most_common()), differences=len(wrong))
    print(json.dumps(res, indent=1))
    for w in wrong[:10]:
        print(*w)
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return int(bool(wrong) or res["checksums_right"] != n)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
