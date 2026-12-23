"""Decode what travels when a phone changes from one edge server to another
with Wireshark and compare it with what Propagon meant to send.

    python3 tools/check_edge_wireshark.py [result.json]

Needs ``tshark`` 4.4 or newer (older ones do not know the numbers of the
"EAS rediscovery indication"); the numbers in the docs are from 4.6.4.

First 2,000 messages of the core network with random addresses and their
answers. Then a phone drives from one site to the next with a web page, a
video, a download, a call and tasks for a server, and the servers follow in
both ways. All IP packets at the phone and at the servers are compared: after
a move the packets at the servers carry the address of the new site, with
checksums that Wireshark finds right.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_wireshark import IP_FIELDS, ip_values, number, tshark  # noqa: E402

from propagon.stack import (Call, Download, DriveTest, EdgeNetwork, EdgeSite, NrCell, Offload, Ping, RadioTrace,  # noqa: E402
                            Video, WebPage, change_answer, change_command, ip_text, read_packet, rrc_message,
                            write_ip_pcap, write_rrc_pcap)
from propagon.stack.payloads import dns_read  # noqa: E402
from propagon.stack.pcap import _address, _exported, _write  # noqa: E402

RANGE = "gsm_a.gm.sm.pco.eas_rediscovery_support_ind_with_impacted_eas_ipv4_range."
NAS = ["nas-5gs.msg_auth_code", "nas-5gs.seq_no", "nas-5gs.security_header_type", "nas-5gs.mm.message_type",
       "nas-5gs.mm.pld_cont_type", "nas-5gs.pdu_session_id", "nas-5gs.proc_trans_id", "nas-5gs.sm.message_type",
       "nas-eps.esm.elem_id", "gsm_a.gm.sm.pco_pid", "gsm_a.gm.sm.pco.length", RANGE + "low", RANGE + "high"]
SUMS = ["_ws.malformed", "ip.checksum.status", "tcp.checksum.status", "udp.checksum.status", "icmp.checksum.status"]


def nas_values(data: bytes, down: bool, session: int, count: int, addresses) -> dict:
    """The fields of a message of the core network or of its answer."""
    units = [0x3B] * len(addresses) or [0x3A]                         # TS 24.008 Clause 10.5.6.3
    return {NAS[0]: [int.from_bytes(data[2:6], "big")], NAS[1]: [count % 256], NAS[2]: [1, 0],
            NAS[3]: [0x68 if down else 0x67], NAS[4]: [1], NAS[5]: [session, session], NAS[6]: [0],
            NAS[7]: [0xCB if down else 0xCC], NAS[8]: [0x7B] if down else [], NAS[9]: units if down else [],
            NAS[10]: ([8] * len(addresses) or [0]) if down else [], NAS[11]: [ip_text(a) for a in addresses],
            NAS[12]: [ip_text(a) for a in addresses]}


def compare(rows, wanted, fields, text) -> tuple[int, list]:
    count, wrong = 0, []
    for i, (row, want) in enumerate(zip(rows, wanted, strict=True)):
        for f, got in zip(fields, row + [""] * (len(fields) - len(row))):
            got = [x if f in text else number(x) for x in got.split(",")] if got else []
            count += len(want[f])
            if got != want[f]:
                wrong.append(dict(frame=i + 1, field=f, wireshark=got, propagon=want[f]))
    return count, wrong


def messages(tmp: Path, n: int, seed: int = 1) -> dict:
    rng, rows, wanted = np.random.default_rng(seed), [], []
    for i in range(n):
        down, key = i % 2 == 0, rng.bytes(32)
        session, count = int(rng.integers(1, 16)), int(rng.integers(0, 600))
        servers = [int(a) for a in rng.integers(1 << 24, 0xDF000000, rng.integers(0, 7))] if down else []
        nas = change_command(servers, session, key, count) if down else change_answer(session, key, count)
        name = "dlInformationTransfer" if down else "ulInformationTransfer"
        way = "DL" if down else "UL"
        data = rrc_message(f"{way}-DCCH", name, {"dedicatedNAS-Message": nas}, i % 4 if down else None)
        rows.append((0.001 * i, _exported(f"{way.lower()}.dcch", _address(0), _address(1), data)))
        wanted.append(nas_values(nas, down, session, count, servers))
    cap = tmp / "nas.pcap"
    _write(cap, rows, 252)
    count, wrong = compare(tshark(cap, [], NAS), wanted, NAS, NAS[11:])
    return dict(random_messages=n, random_values=count, random_mismatches=wrong[:5])


def drive(follow: str):
    """From the first site to the second one and back."""
    t = np.arange(900) / 100
    f = np.interp(t, [0, 1.5, 3.0, 5.5, 7.0], [0, 0, 1, 1, 0])
    trace = RadioTrace(np.stack([-75 - 25 * f, -100 + 25 * f], 1))
    cells = [NrCell(pci=11 * (i + 1), identity=0x110 * (i + 1), fc=3.5e9, scs_khz=30, prbs=106) for i in range(2)]
    net = EdgeNetwork([EdgeSite("west", (0,)), EdgeSite("east", (1,))], follow=follow)
    apps = [WebPage(start=0.5, pages=100, reading=0.2, main=30_000, objects=[2_000, 40_000]),
            Video(start=0.6, segment=1.0, ahead=3.0), Download(start=0.7, size=8e6), Ping(start=0.5),
            Call(start=0.8), Offload(start=0.9, size=9_000), Offload(start=0.9, size=9_000, transport="udp")]
    return DriveTest(cells, duration=9.0, traces=[trace], load=0.0, apps=apps, internet=net, seed=1,
                     stack=dict(capture=True)).run()


def packets(tmp: Path, r) -> dict:
    drv = r.driver
    opt = ["-o", "ip.check_checksum:TRUE", "-o", "tcp.check_checksum:TRUE", "-o", "udp.check_checksum:TRUE", "-o",
           "tcp.relative_sequence_numbers:FALSE", "-d", "udp.port==5004,rtp", "-d", "udp.port==5008,rtp"]
    text = ("ip.src", "ip.dst", "dns.a", "dns.qry.name")
    names = {a.phone.address: a for a in r.apps.values()}
    out = dict(packets=0, values=0, mismatches=[], malformed=0, wrong_checksums=0, kinds={}, addresses={})
    for place in ("phone", "server"):
        cap = tmp / f"{place}.pcap"
        write_ip_pcap(cap, drv, place)
        sent, wanted = [p for _, at, p in drv.gateway.log if at == place], []
        for p in sent:
            v = ip_values(p, names)
            if v["dns.qry.name"]:
                name, address = dns_read(read_packet(p).payload)[1:]
                v.update({"dns.qry.name": [name], "dns.a": [] if address is None else [ip_text(address)]})
            wanted.append(v)
        rows = tshark(cap, opt, IP_FIELDS + SUMS)
        rows = [x + [""] * (len(IP_FIELDS + SUMS) - len(x)) for x in rows]
        count, wrong = compare([x[:len(IP_FIELDS)] for x in rows], wanted, IP_FIELDS, text)
        out["packets"] += len(sent)
        out["values"] += count
        out["mismatches"] += wrong[:5]
        out["malformed"] += sum(bool(x[len(IP_FIELDS)]) for x in rows)
        out["wrong_checksums"] += sum("0" in x[len(IP_FIELDS) + 1:] for x in rows)
        out["addresses"][place] = dict(Counter(w["ip.dst"][0] for w in wanted if w["ip.dst"][0].startswith("198.19")))
        out["kinds"][place] = dict(Counter({6: "TCP", 17: "UDP", 1: "ICMP"}[p[9]] for p in sent))
    out["changes"] = {n: [(c.source, c.target, round(1e3 * c.interruption, 1)) for c in a.changes]
                      for n, a in r.apps.items()}
    news = [s for s in r.messages() if s.name in ("dlInformationTransfer", "ulInformationTransfer")]
    cap = tmp / "rrc.pcap"
    write_rrc_pcap(cap, drv)
    seen = [x for x in tshark(cap, [], NAS) if "0xcb" in x or "0xcc" in x]
    out.update(news=len(news), news_in_wireshark=len(seen))
    return out


def main(out: str | None = None) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        res = messages(Path(tmp), 2000)
        for follow in ("rediscover", "replace"):
            res[follow] = packets(Path(tmp), drive(follow))
    print(json.dumps(res, indent=1))
    if out:
        Path(out).write_text(json.dumps(res))
    bad = [res["random_mismatches"]] + [x for f in ("rediscover", "replace") for x in (
        res[f]["mismatches"], res[f]["malformed"], res[f]["wrong_checksums"],
        not math.isclose(res[f]["news"], res[f]["news_in_wireshark"]))]
    return int(any(bad))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
