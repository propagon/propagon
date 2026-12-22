"""Decode simulated MAC PDUs with Wireshark and compare every header field
with the value Propagon meant to send.

    python3 tools/check_wireshark.py [result.json]

Needs ``tshark`` 4.0 or newer. Three users exchange voice, video, files and
sensor data. The first capture has heavy losses, so it holds every kind of
PDU: segments, retransmissions of segments, status reports with NACK ranges
and byte offsets, and the buffer status report formats that arise; its header
fields are compared one by one. The second one has no losses, and Wireshark
has to reassemble every IP packet from its segments (it mixes up
retransmitted segments of several packets that share one transport block, so
the lossy capture is decoded without reassembly).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from propagon.stack import ProtocolBench, bearer_for, decode_bsr, decode_mac_pdu, wireshark_options, write_pcap  # noqa: E402
from propagon.stack.mac import LCID  # noqa: E402
from propagon.stack.rlc import decode_header, decode_status  # noqa: E402
from propagon.system.traffic import FTPModel3, Packets, PeriodicTraffic  # noqa: E402

FIELDS = ["mac-nr.dlsch.lcid", "mac-nr.ulsch.lcid", "mac-nr.subheader.sdu-length", "mac-nr.control.bsr.short.lcg",
          *[f"mac-nr.control.bsr.long.lcg{g}" for g in range(7, -1, -1)],
          *[f"mac-nr.control.bsr.bs-lcg{g}" for g in range(8)], "mac-nr.control.bsr.trunc-bs",
          "rlc-nr.um.si", "rlc-nr.um.sn", "rlc-nr.um.so", "rlc-nr.am.p", "rlc-nr.am.si", "rlc-nr.am.sn", "rlc-nr.am.so",
          "rlc-nr.am.ack-sn", "rlc-nr.am.nack-sn", "rlc-nr.am.so-start", "rlc-nr.am.so-end", "rlc-nr.am.nack-range"]


def flow(model, users, t, name, direction, seed):
    p = model.arrivals(users, t, seed=seed)
    p.names, p.direction, p.flow_dir = [name], direction, [direction]
    return p


def scenario(bler, duration=1.5, users=3):
    """The bench run whose PDUs are compared."""
    def bearer(qi, **rlc):
        b = bearer_for(qi, **rlc)
        return replace(b, pdcp=replace(b.pdcp, sn_bits=18))           # one PDCP SN length: a Wireshark limit

    flows = dict(voice=bearer(1), video=bearer(2, sn_bits=6), file=bearer(9), upload=bearer(8, sn_bits=12),
                 sensor=bearer(3))
    pk = Packets.concat([
        flow(PeriodicTraffic(20, 60, 100, "DL"), users, duration, "voice", "DL", 1),
        flow(PeriodicTraffic(33, 4000, 150, "DL"), users, duration, "video", "DL", 2),
        flow(FTPModel3(6, 3e4), users, duration, "file", "DL", 3),
        flow(FTPModel3(6, 2e4), users, duration, "upload", "UL", 4),
        flow(PeriodicTraffic(10, 90, 50, "UL"), users, duration, "sensor", "UL", 5)])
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
    print(json.dumps(res, indent=1))
    for w in wrong[:10]:
        print(w)
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return int(bool(wrong or malformed or bad_sum or complete - seen))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
