"""Decode simulated traffic with Wireshark and compare it with what Propagon
meant to send.

    python3 tools/check_wireshark.py [result.json]

Needs ``tshark`` 4.0 or newer with libgcrypt.

Layer 2: three users exchange voice, video, files and sensor data. The first
capture has heavy losses, so it holds every kind of PDU: segments,
retransmissions of segments, status reports with NACK ranges and byte
offsets, and the buffer status report formats that arise; its header fields
are compared one by one. The second one has no losses, and Wireshark has to
reassemble every IP packet from its segments (it mixes up retransmitted
segments of several packets that share one transport block, so the lossy
capture is decoded without reassembly).

Connections: two phones are paged, send data, sleep, move between two cells
and lose one of them. Every value of every RRC message, and of the broadcast
of five different cells, is compared with Wireshark's reading of the same
bytes. In the radio blocks of the same run Wireshark computes the integrity
code of every message with the keys of the run, once with all data in the
clear and once ciphered; there it also has to decipher the messages and the
IP packets.

Applications: a web page, a download, a call, a game and a ping share a cell
and a lossy path to their servers. The headers and options of every IP packet
at the phones and at the servers are compared, the checksums verified, and
Wireshark puts the TLS records together from the TCP segments.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from propagon.stack import (Call, ControlConfig, Download, DriveTest, DrxConfig, Game, Internet, NrCell,  # noqa: E402
                            Ping, ProtocolBench, QueueConfig, RadioTrace, TcpConfig, WebPage, bearer_for, decode_bsr,
                            decode_mac_pdu, ip_text, read_packet, rrc_asn1, wireshark_options, write_ip_pcap,
                            write_pcap, write_rrc_pcap)
from propagon.stack.asn1 import _flat  # noqa: E402
from propagon.stack.mac import LCID  # noqa: E402
from propagon.stack.payloads import tls_records  # noqa: E402
from propagon.stack.rlc import decode_header, decode_status  # noqa: E402
from propagon.system.traffic import FTPModel3, Packets, PeriodicTraffic  # noqa: E402

FIELDS = ["mac-nr.dlsch.lcid", "mac-nr.ulsch.lcid", "mac-nr.subheader.sdu-length", "mac-nr.control.bsr.short.lcg",
          *[f"mac-nr.control.bsr.long.lcg{g}" for g in range(7, -1, -1)],
          *[f"mac-nr.control.bsr.bs-lcg{g}" for g in range(8)], "mac-nr.control.bsr.trunc-bs",
          "rlc-nr.um.si", "rlc-nr.um.sn", "rlc-nr.um.so", "rlc-nr.am.p", "rlc-nr.am.si", "rlc-nr.am.sn", "rlc-nr.am.so",
          "rlc-nr.am.ack-sn", "rlc-nr.am.nack-sn", "rlc-nr.am.so-start", "rlc-nr.am.so-end", "rlc-nr.am.nack-range"]


def scenario(bler, duration=1.5, users=3):
    """The bench run whose PDUs are compared."""
    def bearer(qi, **rlc):
        b = bearer_for(qi, **rlc)
        return replace(b, pdcp=replace(b.pdcp, sn_bits=18))           # one PDCP SN length: a Wireshark limit

    flows = dict(voice=bearer(1), video=bearer(2, sn_bits=6), file=bearer(9), upload=bearer(8, sn_bits=12),
                 sensor=bearer(3))
    pk = Packets.concat([
        PeriodicTraffic(20, 60, 100, "DL").arrivals(users, duration, seed=1).named("voice"),
        PeriodicTraffic(33, 4000, 150, "DL").arrivals(users, duration, seed=2).named("video"),
        FTPModel3(6, 3e4).arrivals(users, duration, seed=3).named("file"),
        FTPModel3(6, 2e4).arrivals(users, duration, seed=4).named("upload", "UL"),
        PeriodicTraffic(10, 90, 50, "UL").arrivals(users, duration, seed=5).named("sensor")])
    return ProtocolBench(pk, flows, users, duration, dl_bits=700, ul_bits=1400, bler=bler, retx_gain=1.0,
                         harq_max_tx=2, stack=dict(record=True, sdap=False)).run()


def expected(pdu: bytes, uplink: bool, bearers) -> dict:
    """The fields of one MAC PDU, by Wireshark field name."""
    out = {f: [] for f in FIELDS}
    sdus, ces, pad = decode_mac_pdu(pdu, uplink)
    lcid = out["mac-nr.ulsch.lcid" if uplink else "mac-nr.dlsch.lcid"]
    size = out["mac-nr.subheader.sdu-length"]
    for k, s in sdus:
        lcid.append(k)
        size.append(len(s))
        c = bearers[k - 4].rlc
        if c.mode == "AM" and not s[0] & 0x80:
            ack, nacks = decode_status(s, c.sn_bits)
            out["rlc-nr.am.ack-sn"].append(ack)
            for n in nacks:
                out["rlc-nr.am.nack-sn"].append(n.sn)
                if n.start is not None:
                    out["rlc-nr.am.so-start"].append(n.start)
                    out["rlc-nr.am.so-end"].append(n.end)
                if n.n > 1:
                    out["rlc-nr.am.nack-range"].append(n.n)
            continue
        h, m = decode_header(s, c.mode, c.sn_bits), "rlc-nr." + c.mode.lower()
        out[m + ".si"].append(h["si"])
        if h["sn"] is not None:
            out[m + ".sn"].append(h["sn"])
        if h["si"] & 2:
            out[m + ".so"].append(h["so"])
        if c.mode == "AM":
            out["rlc-nr.am.p"].append(h["poll"])
    for k, body in ces:
        lcid.append(k)
        if k in (LCID.SHORT_BSR, LCID.SHORT_TRUNCATED_BSR):
            out["mac-nr.control.bsr.short.lcg"].append(body[0] >> 5)
            out[f"mac-nr.control.bsr.bs-lcg{body[0] >> 5}"].append(body[0] & 31)
        else:
            size.append(len(body))
            for g in range(8):
                out[f"mac-nr.control.bsr.long.lcg{g}"].append(body[0] >> g & 1)
            if k == LCID.LONG_BSR:
                for g, v in zip([g for g in range(8) if body[0] >> g & 1], body[1:]):
                    out[f"mac-nr.control.bsr.bs-lcg{g}"].append(v)
            else:
                out["mac-nr.control.bsr.trunc-bs"] += list(body[1:])
    if pad:
        lcid.append(LCID.PADDING)
    return out


def number(x: str) -> int:
    return {"True": 1, "False": 0}.get(x) if x in ("True", "False") else int(x, 0)


def tshark(path, options, fields, *extra):
    cmd = ["tshark", "-r", str(path), *options, *extra, "-T", "fields", "-E", "occurrence=a", "-E", "aggregator=,"]
    r = subprocess.run(cmd + [a for f in fields for a in ("-e", f)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr)
    return [line.split("\t") for line in r.stdout.rstrip("\n").split("\n")]


# ------------------------------------------------------------------ connections
def leaves(t, v, name=None):
    """(name, value) of every value of an ASN.1 type in the order of the
    message: choices by the name of the alternative, lists by their length,
    strings in hexadecimal digits. Default values are not sent."""
    codec = rrc_asn1()
    while isinstance(t, str):
        t = codec.types[t]
    kind = t[0]
    if kind in "sc":
        if kind == "c":
            yield name, *v
        for m in t[1] + (_flat(t[2]) if len(t) > 2 else []):
            if m[0] in v and not (m[2:3] == [2] and v[m[0]] == m[3]):
                yield from leaves(m[1], v[m[0]], m[0])
    elif kind == "l":
        yield name, len(v)
        for x in v:
            yield from leaves(t[3], x)
    elif kind == "o" and not isinstance(v, bytes):                    # contains another message
        yield name, None
        yield from leaves(t[3], v)
    elif kind == "t":
        n = (len(v) + 7) // 8
        yield name, int(v.ljust(8 * n, "0"), 2).to_bytes(n, "big").hex()
    elif kind != "n":
        yield name, v.hex() if isinstance(v, bytes) else v


def read(tree):
    """The same from Wireshark's XML: (name, text, value) of every field."""
    for f in tree:
        name = f.get("name")
        if name.startswith("nr-rrc.") and not name.endswith("_element"):
            yield name.split(".")[-1], f.get("showname").split(": ", 1)[-1], f.get("show")
        yield from read(f)


def same(mine, theirs) -> bool:
    (name, v), (other, text, show) = mine, theirs
    if name is not None and name.replace("-", "_") != re.sub(r"_\d\d$", "", other):
        return False
    if v is None:
        return True
    if isinstance(v, bool) or isinstance(v, int):
        return show == str(v)
    return show.replace(":", "") == v or re.sub(r" \(-?\d+\)$", "", text) == v


def drive(nea: int) -> SimpleNamespace:
    """Two phones between two cells for 20 s: one walks to the second cell
    and back, the other one loses its cell twice."""
    duration, rng = 20.0, np.random.default_rng(1)
    t = np.arange(round(100 * duration)) / 100
    way = 20 * np.clip(np.minimum((t - 3) / 3, (12 - t) / 3), 0, 1)   # dB, over 3 s
    level = [np.stack([-85 - way, -105 + way], 1), np.stack([0 * t - 95, np.where((t > 3) & (t < 8), -80, -140)], 1)]
    traffic = []
    for a, b, d in ((0.2, 13.0, "DL"), (0.5, 13.0, "UL"), (15.0, 16.0, "DL"), (15.3, 16.0, "UL")):       # sleep between
        n = round(8 * (b - a))
        traffic.append(Packets(rng.integers(2, size=n), np.sort(rng.uniform(a, b, n)), np.full(n, 2400.0),
                               np.full(n, math.inf), np.zeros(n, int), [d.lower()], d))
    cells = [NrCell(pci=10, identity=0x100), NrCell(pci=20, identity=0x200)]
    control = ControlConfig(inactivity=0.8, nea=nea, ciphering=nea > 0, drx=DrxConfig(short_cycle=0.020))
    return DriveTest(cells, Packets.concat(traffic), {"dl": 9, "ul": 9}, 2, duration, control=control, seed=4,
                     traces=[RadioTrace(x) for x in level], stack=dict(record=True, sdap=False)).run()


BROADCAST = [NrCell(), NrCell(pci=500, fc=2.14e9, prbs=106, scs_khz=15, pattern="FDD", plmn="26202", area=77),
             NrCell(pci=7, fc=28e9, prbs=66, scs_khz=120, beams=64), NrCell(pci=1007, barring=(0.5, 8.0)),
             NrCell(pci=3, pattern="DDDSUUDDDD", special=(6, 4, 4))]


def tree(path, *options):
    """The packets of a capture as Wireshark reads them."""
    x = subprocess.run(["tshark", "-2", "-r", str(path), *options, "-T", "pdml"], capture_output=True, text=True)
    if x.returncode:
        raise SystemExit(x.stderr)
    return list(ET.fromstring(x.stdout))


def parts(tree, name):
    """The parts of one protocol in a packet."""
    return [x for x in tree.iter("proto") if x.get("name") == name and x.get("hide") != "yes"]


def connections(tmp) -> dict:
    """Values of the RRC messages, integrity codes and ciphering."""
    cap, codec, res = tmp / "connections.pcap", rrc_asn1(), {}
    for nea in (0, 2):
        run = drive(nea)
        drv, signals, compared, wrong, names = run.driver, run.driver.signals(), 0, [], Counter()
        cells = [SimpleNamespace(mib=c.mib(37 * k), sib1=c.sib1()) for k, c in enumerate(BROADCAST)]
        n = write_rrc_pcap(cap, SimpleNamespace(cells=cells, signals=drv.signals))
        packets = tree(cap)
        sent = [x for c in cells for x in (("BCCH-BCH", c.mib), ("BCCH-DL-SCH", c.sib1))]
        sent += [(f"{s.direction}-{s.channel}".replace("DL-PCCH", "PCCH")
                  + "1" * (s.name == "rrcResumeRequest1"), s.data) for s in signals]
        assert n == len(packets) == len(sent)
        alone = []                                                    # what Wireshark reads in every message
        for i, (p, (channel, data)) in enumerate(zip(packets, sent)):
            mine = list(leaves(channel + "-Message", codec.decode(channel + "-Message", data)))
            theirs = list(read(parts(p, "nr-rrc")[0]))
            alone.append(theirs)
            names[channel] += 1
            compared += len(mine)
            bad = [(a, b) for a, b in zip(mine, theirs) if not same(a, b)]
            if bad or len(mine) != len(theirs):
                wrong.append(dict(frame=i + 1, channel=channel, values=[len(mine), len(theirs)], first=bad[:1]))
        # the same messages and the user data in the radio blocks; without ciphering all of them can be read, with
        # ciphering those under the first number of every phone, whose security handshake Wireshark has seen
        first, end = {}, [math.inf] * drv.n_users
        for ue, (u, _) in enumerate(drv.ue_keys, 1):
            if first.setdefault(u, ue) != ue and nea:
                end[u] = min(end[u], min(e[0] for e in drv.log if e[8] == ue))
        write_pcap(cap, drv)
        codes, unsafe, found, ids, malformed = 0, 0, [], set(), 0
        for p, e in zip(tree(cap, *wireshark_options(drv)), drv.log):
            found += [list(read(x)) for x in parts(p, "nr-rrc")]
            ids |= {int(f.get("show"), 0) for x in parts(p, "ip")[1:] for f in x.iter("field")
                    if f.get("name") == "ip.id"}
            pdcp = [{y.get("name"): y.get("show") for y in x.iter("field")} for x in parts(p, "pdcp-nr")]
            planes = [f["pdcp-nr.plane"] for f in pdcp]
            for f in pdcp:
                if f["pdcp-nr.plane"] == "1" and e[0] < end[e[2]]:
                    codes += 1
                    unsafe += "pdcp-nr.maci-wrong" in f
            # behind a message in the same block Wireshark takes the end of the user data for an integrity code
            malformed += len(set(planes)) < 2 and any(f.get("name") == "_ws.malformed" for f in p.iter())
        there = [k for k, s in enumerate(signals) if s.received is not None and s.received < end[s.user]]
        done = np.flatnonzero(drv.ip_done < np.array(end)[drv.pk.ue[drv.of_ip]])
        res[f"nea{nea}"] = dict(
            messages=n, by_channel=dict(names), by_name=dict(Counter(s.name for s in signals)),
            handovers=sum(m.kind == "handover" for m in run.moves()), values_compared=compared, mismatches=wrong,
            mac_pdus=len(drv.log), numbers=len(drv.ue_keys), messages_received=len(there),
            read_in_the_radio_blocks=sum(alone[len(sent) - len(signals) + k] in found for k in there),
            integrity_codes=codes, wrong_integrity_codes=unsafe,
            sent_before_security=sum(s.name == "rrcSetupComplete" for s in signals),
            ip_packets_delivered=len(done), ip_packets_seen_by_wireshark=len(set(done.tolist()) & ids),
            malformed_frames=malformed)
    return res


# ----------------------------------------------------------------- applications
IP_FIELDS = ["ip.src", "ip.dst", "ip.len", "ip.dsfield.ecn", "ip.proto", "tcp.srcport", "tcp.dstport", "tcp.seq_raw",
             "tcp.ack_raw", "tcp.flags", "tcp.window_size_value", "tcp.len", "tcp.options.mss_val",
             "tcp.options.wscale.shift", "tcp.options.timestamp.tsval", "tcp.options.timestamp.tsecr",
             "tcp.options.sack_le", "tcp.options.sack_re", "udp.srcport", "udp.dstport", "udp.length", "rtp.p_type",
             "rtp.marker", "rtp.seq", "rtp.timestamp", "rtp.ssrc", "icmp.type", "icmp.ident", "icmp.seq",
             "dns.qry.name", "dns.a"]
MORE = ["_ws.malformed", "ip.checksum.status", "tcp.checksum.status", "udp.checksum.status", "icmp.checksum.status",
        "tls.record.content_type", "tls.record.opaque_type", "tls.record.length",
        "tls.handshake.extensions_server_name"]


def ip_values(packet: bytes, names: dict) -> dict:
    """The fields of an IP packet, by Wireshark field name."""
    p, out = read_packet(packet), {f: [] for f in IP_FIELDS}
    out.update({"ip.src": [ip_text(p.src)], "ip.dst": [ip_text(p.dst)], "ip.len": [len(packet)],
                "ip.dsfield.ecn": [p.ecn], "ip.proto": [p.protocol]})
    if p.protocol == 6:
        out.update({"tcp.srcport": [p.sport], "tcp.dstport": [p.dport], "tcp.seq_raw": [p.seq], "tcp.ack_raw": [p.ack],
                    "tcp.flags": [p.flags], "tcp.window_size_value": [p.window], "tcp.len": [len(p.payload)],
                    "tcp.options.sack_le": [a for a, _ in p.sack], "tcp.options.sack_re": [b for _, b in p.sack]})
        for f, v in (("mss_val", p.mss), ("wscale.shift", p.scale), ("timestamp.tsval", p.stamps and p.stamps[0]),
                     ("timestamp.tsecr", p.stamps and p.stamps[1])):
            out["tcp.options." + f] = [] if v is None else [v]
    elif p.protocol == 17:
        out.update({"udp.srcport": [p.sport], "udp.dstport": [p.dport], "udp.length": [8 + len(p.payload)]})
        x = p.payload
        if 53 in (p.sport, p.dport):
            app = names[p.src if p.dport == 53 else p.dst]
            out["dns.qry.name"] = [app.host]
            out["dns.a"] = [ip_text(app.server.address)] if p.sport == 53 else []
        else:
            out.update({"rtp.p_type": [x[1] & 127], "rtp.marker": [x[1] >> 7], "rtp.seq": [x[2] << 8 | x[3]],
                        "rtp.timestamp": [int.from_bytes(x[4:8], "big")],
                        "rtp.ssrc": [int.from_bytes(x[8:12], "big")]})
    else:
        out.update({"icmp.type": [p.sport >> 8], "icmp.ident": [p.dport], "icmp.seq": [p.seq]})
    return out


def applications(tmp) -> dict:
    """The IP packets of the apps, at both ends."""
    q = bearer_for(9, queue=QueueConfig(limit=150_000))
    page = WebPage(qos=q, main=30_000, objects=[2_000, 40_000, 700, 12_000])
    apps = [page, Download(user=1, size=4e6, qos=q, tcp=TcpConfig("cubic", ecn=True)), Call(user=2, length=2.0),
            Ping(user=2, count=8), Game(user=3, rate=4e6, length=1.0)]
    drv = ProtocolBench(apps=apps, n_users=4, duration=4.0, dl_bits=1500, stack=dict(capture=True),
                        internet=Internet(loss=0.004, jitter=0.0005, rate=12e6, queue=100_000, mark=0.01)).run().driver
    names = {a.phone.address: a for a in drv.gateway.apps.values() if a.kind == "web"}
    opt = ["-o", "ip.check_checksum:TRUE", "-o", "tcp.check_checksum:TRUE", "-o", "udp.check_checksum:TRUE", "-o",
           "tcp.relative_sequence_numbers:FALSE", "-d", "udp.port==5004,rtp", "-d", "udp.port==5006,rtp"]
    res = dict(packets=0, values_compared=0, sack_blocks=0, marked=0, mismatches=[], malformed_frames=0,
               wrong_checksums=0)
    web, load = drv.gateway.apps["web"], drv.gateway.apps["download"]
    for place in ("phone", "server"):
        cap = tmp / f"{place}.pcap"
        n = write_ip_pcap(cap, drv, place)
        rows = tshark(cap, opt, IP_FIELDS + MORE)
        sent = [p for _, at, p in drv.gateway.log if at == place]
        assert len(rows) == n == len(sent)
        res["packets"] += n
        records = {(way, kind): [] for way in ("DL", "UL") for kind in (20, 22, 23)}
        for i, (row, packet) in enumerate(zip(rows, sent)):
            row = row + [""] * (len(IP_FIELDS + MORE) - len(row))
            more, values = dict(zip(MORE, row[len(IP_FIELDS):])), ip_values(packet, names)
            res["sack_blocks"] += len(values["tcp.options.sack_le"])
            res["marked"] += values["ip.dsfield.ecn"] == [3]
            for f, text in zip(IP_FIELDS, row):
                got = [x if f in ("ip.src", "ip.dst", "dns.a", "dns.qry.name") else number(x)
                       for x in text.split(",")] if text else []
                want = values[f]
                res["values_compared"] += len(want)
                if got != want:
                    res["mismatches"].append(dict(place=place, frame=i + 1, field=f, wireshark=got, propagon=want))
            res["malformed_frames"] += bool(more["_ws.malformed"])
            res["wrong_checksums"] += "0" in [more[k] for k in MORE if k.endswith("status")]
            way = "DL" if packet[12] == 198 else "UL"
            kinds = [x for f in ("content_type", "opaque_type") for x in more["tls.record." + f].split(",") if x]
            for kind, size in zip(kinds, more["tls.record.length"].split(",")):       # clear ones first, then encrypted
                records[way, int(kind)].append(int(size))
            if more["tls.handshake.extensions_server_name"] not in ("", web.host):
                res["mismatches"].append(dict(place=place, frame=i + 1, field="server name"))
        # what the browser and the server have written into the TLS session
        down = [3000] + [x["size"] for x in web.rows]
        want = {("UL", 22): [512], ("DL", 22): [122], ("UL", 20): [1], ("DL", 20): [],
                ("UL", 23): [x for n in [36] + [page.request] * len(web.rows) for x in list(tls_records(n))[1::2]],
                ("DL", 23): [x for n in down for x in list(tls_records(n))[1::2]]}
        res[f"tls_records_{place}"] = sum(map(len, want.values()))
        if records != want:
            res["mismatches"].append(dict(place=place, field="tls", wireshark=records, propagon=want))
    s = [a.sender.stats if a is load else a.server.tcp[next(iter(a.server.tcp))].stats for a in (load, web)]
    res.update(retransmissions=sum(x["retransmissions"] for x in s), dropped_by_the_queue=load.counts["DL"]["dropped"],
               kinds=dict(Counter({6: "TCP", 17: "UDP", 1: "ICMP"}[p[9]] for *_, p in drv.gateway.log)))
    return res


def main(out=None):
    drv, clean = scenario(0.35).driver, scenario(0.0).driver
    with tempfile.TemporaryDirectory() as tmp:
        cap = Path(tmp) / "stack.pcap"
        n = write_pcap(cap, drv)
        opt = [x.replace("reassemble_um_frames:TRUE", "reassemble_um_frames:FALSE") for x in wireshark_options(drv)]
        opt += ["-o", "rlc-nr.reassemble_am_frames:FALSE"]
        rows = tshark(cap, opt, FIELDS)
        malformed = sum(bool(r[0]) for r in tshark(cap, opt, ["_ws.malformed", "frame.number"]))
        write_pcap(cap, clean)
        ids = tshark(cap, wireshark_options(clean), ["ip.id", "_ws.malformed", "ip.checksum.status"],
                     "-o", "ip.check_checksum:TRUE")
    assert len(rows) == n == len(drv.log), (len(rows), n, len(drv.log))
    compared, wrong, kinds = Counter(), [], Counter()
    for i, (row, e) in enumerate(zip(rows, drv.log)):
        want = expected(e[5], e[1] == "UL", drv.bearers)
        for f, text in zip(FIELDS, row):
            got = [number(x) for x in text.split(",")] if text else []
            compared[f] += len(want[f])
            if got != want[f]:
                wrong.append(dict(frame=i + 1, field=f, wireshark=got, propagon=want[f]))
        for k in decode_mac_pdu(e[5], e[1] == "UL")[1]:
            kinds[k[0]] += 1
            decode_bsr(*k)
    seen, bad_sum = set(), 0
    for row in ids:
        seen |= {int(x, 0) for x in row[0].split(",")[1:]}
        malformed += bool(row[1])
        bad_sum += "0" in row[2].split(",")[1:]
    complete = set(np.flatnonzero(np.isfinite(clean.ip_done)).tolist())
    t = drv.totals()
    res = dict(mac_pdus=n, values_compared=int(sum(compared.values())), fields=dict(compared), mismatches=len(wrong),
               malformed_frames=malformed, wrong_ip_checksums=bad_sum, ip_packets_delivered=len(complete),
               ip_packets_seen_by_wireshark=len(complete & seen), bsr={str(k): v for k, v in sorted(kinds.items())},
               rlc_retransmissions=t["rlc_dl"]["retx_pdus"] + t["rlc_ul"]["retx_pdus"],
               status_pdus=t["rlc_dl"]["status_tx"] + t["rlc_ul"]["status_tx"],
               tshark=subprocess.run(["tshark", "--version"], capture_output=True, text=True).stdout.split("\n")[0])
    with tempfile.TemporaryDirectory() as tmp:
        res["connections"] = connections(Path(tmp))
        res["applications"] = a = applications(Path(tmp))
    print(json.dumps(res, indent=1))
    for w in wrong[:10]:
        print(w)
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    bad = [c for c in res["connections"].values() if c["mismatches"] or c["malformed_frames"]
           or c["messages_received"] != c["read_in_the_radio_blocks"]
           or c["wrong_integrity_codes"] != c["sent_before_security"]
           or c["ip_packets_delivered"] != c["ip_packets_seen_by_wireshark"]]
    return int(bool(wrong or malformed or bad_sum or complete - seen or bad or a["mismatches"] or a["wrong_checksums"]
                    or a["malformed_frames"]))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
