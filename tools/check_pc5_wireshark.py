"""Decode the traffic between two devices with a direct link with Wireshark
and compare it with what Propagon meant to send.

    python3 tools/check_pc5_wireshark.py [result.json]

Needs ``tshark`` 4.0 or newer; the numbers in the docs are from 4.6.4.

Two devices open a connection, load a web page and a file from each other,
hold a call, lose the link behind a wall and connect again. Every value of
every PC5-RRC message is compared, then those of 1,000 messages with random
bearers, and the headers of all IP packets at both devices. Wireshark does not
know the MAC and PDCP headers of direct links; ``tests/test_stack_peer.py``
checks them against the figures of the specifications.
"""
from __future__ import annotations

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_wireshark import IP_FIELDS, ip_values, leaves, number, parts, read, same, tree, tshark  # noqa: E402

from propagon.stack import Call, Download, Ping, WebPage, rrc_asn1, write_ip_pcap, write_rrc_pcap  # noqa: E402
from propagon.stack.bearers import RadioBearer  # noqa: E402
from propagon.stack.pc5 import bearer_message  # noqa: E402
from propagon.stack.pcap import _address, _exported, _write  # noqa: E402
from propagon.stack.pdcp import PdcpConfig  # noqa: E402
from propagon.stack.rlc import RlcConfig  # noqa: E402
from propagon.stack.rrc import rrc_message  # noqa: E402
from propagon.stack.sidelink import Sidelink  # noqa: E402
from propagon.stack.v2x import DeviceChannel  # noqa: E402


def run():
    channel = DeviceChannel([0, 40.0], k_db=10.0, seed=1)
    channel.block(0, 1, 1.2, 1.5, 80.0)
    page = WebPage(user=0, peer=1, main=30_000, objects=[2_000, 40_000, 700])
    return Sidelink(channel, apps=[page, Download(user=1, peer=0, size=2e6), Call(user=0, peer=1),
                                   Ping(user=1, peer=0, qos=7)], capture=True, seed=1).run(4.0)


def random_messages(n: int, seed: int = 1) -> list:
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        ids = rng.permutation(np.arange(1, 17))[:rng.integers(1, 9)]
        flows, rows = iter(rng.permutation(np.arange(1, 64)).tolist()), []
        for j, k in enumerate(ids.tolist()):
            am = bool(rng.random() < 0.5)
            rows.append(RadioBearer(
                "DRB", k, 4 + j, RlcConfig("AM" if am else "UM", int(rng.choice([12, 18] if am else [6, 12]))),
                PdcpConfig(int(rng.choice([12, 18])), out_of_order=bool(rng.random() < 0.3)),
                flows=tuple(next(flows) for _ in range(rng.integers(1, 5))), sdap=bool(rng.random() < 0.8)))
        out.append(bearer_message(rows, i % 4, int(rng.integers(3, 161)) if rng.random() < 0.5 else None,
                                  bool(rng.random() < 0.7)))
        kind = "rrcReconfigurationCompleteSidelink", "rrcReconfigurationFailureSidelink"
        out.append(rrc_message("SCCH", kind[i % 2], {}, i % 4))
    return out


def compare(messages, packets) -> tuple[int, list]:
    count, wrong = 0, []
    for i, (m, p) in enumerate(zip(messages, packets, strict=True)):
        mine = list(leaves("SCCH-Message", rrc_asn1().decode("SCCH-Message", m)))
        theirs = list(read(parts(p, "nr-rrc")[0]))
        count += len(mine)
        bad = [(a, b) for a, b in zip(mine, theirs) if not same(a, b)]
        if bad or len(mine) != len(theirs):
            wrong.append(dict(message=i, values=[len(mine), len(theirs)], first=bad[:1]))
    return count, wrong


def main(out: str | None = None) -> int:
    r, res = run(), {}
    link = [x for x in r.links if x.signals]
    with tempfile.TemporaryDirectory() as tmp:
        cap, more = Path(tmp) / "rrc.pcap", Path(tmp) / "random.pcap"
        n = write_rrc_pcap(cap, r)
        sent = [m for _, _, _, m in sorted((s for x in link for s in x.signals), key=lambda s: s[0])]
        values, wrong = compare(sent, tree(cap))
        res.update(messages=n, by_name=dict(Counter(s[2] for x in link for s in x.signals)), values=values,
                   mismatches=wrong, events=[e for x in link for e in x.log])
        extra = random_messages(1000)
        _write(more, ((0.0, _exported("scch", _address(0), _address(1), m)) for m in extra), 252)
        values, wrong = compare(extra, tree(more))
        res.update(random_messages=len(extra), random_values=values, random_mismatches=wrong[:5])
        names = {a.phone.address: a for a in r.apps.values() if a.kind == "web"}
        opt = ["-o", "tcp.relative_sequence_numbers:FALSE", "-d", "udp.port==5004,rtp"]
        packets, compared, bad = 0, 0, []
        for place in ("phone", "server"):
            cap = Path(tmp) / f"{place}.pcap"
            write_ip_pcap(cap, r, place)
            mine = [p for _, at, p in r.gateway.log if at == place]
            packets += len(mine)
            for row, packet in zip(tshark(cap, opt, IP_FIELDS), mine, strict=True):
                want = ip_values(packet, names)
                for f, text in zip(IP_FIELDS, row + [""] * (len(IP_FIELDS) - len(row))):
                    got = [x if f in ("ip.src", "ip.dst", "dns.a", "dns.qry.name") else number(x)
                           for x in text.split(",")] if text else []
                    compared += len(want[f])
                    if got != want[f]:
                        bad.append(dict(place=place, field=f, wireshark=got, propagon=want[f]))
        res.update(ip_packets=packets, ip_values=compared, ip_mismatches=bad[:5],
                   ip_kinds=dict(Counter({6: "TCP", 17: "UDP", 1: "ICMP"}[p[9]] for *_, p in r.gateway.log)))
    print(json.dumps(res, indent=1, default=str))
    if out:
        Path(out).write_text(json.dumps(res, default=str))
    return int(bool(res["mismatches"] or res["random_mismatches"] or res["ip_mismatches"]))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
