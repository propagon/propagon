"""Decode the simulated traffic between two base stations with Wireshark and
compare it with what Propagon meant to send.

    python3 tools/check_xn_wireshark.py [result.json]

Needs ``tshark`` 4.0 or newer; the numbers in the docs are from 4.6.4.

A phone uses two base stations and sends every packet both ways, while the
link between them loses packets and the radio link to the second one fails for
a while. All values of the GTP-U headers and of the NR user plane frames in
them are compared, and the data that they carry. 3,000 random frames follow, in
which every element appears that both sides know. Wireshark has version 16 of
TS 38.425 and Propagon version 19: PDUs delivered out of sequence, the answer
to a poll, congestion and bit rates are not in the comparison.

In a second run the network adds, changes and releases the second base
station while the phone moves, and its radio link fails once. Every value of
every RRC message is compared, also of the messages inside other messages.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_wireshark import leaves, parts, read, same, tree  # noqa: E402

from propagon.stack import (Assistance, BearerPath, ControlConfig, DeliveryStatus, Download, DriveTest,  # noqa: E402
                            DualConnectivity, Internet, NrCell, Ping, ProtocolBench, RadioTrace, RlfTimers, Upload,
                            UserData, XnLink, gtp_packet, read_gtp, rrc_asn1, udp_packet, write_rrc_pcap,
                            write_xn_pcap)
from propagon.stack.pcap import _write  # noqa: E402

FIELDS = {"gtp.teid": "", "gtp.tpdu_data": "", **{"nrup." + k: "" for k in (
    "pdu_type dl_disc_blks dl_flush report_polling report_delivered user_data_existence_flag request_out_of_seq_report"
    " ass_inf_rep_poll_flag retransmission_flag seq_num dl_disc_nr_pdcp_pdu_sn dl_disc_num_blks"
    " dl_disc_nr_pdcp_pdu_sn_start disc_blk_sz dl_report_nr_pdcp_pdu_sn high_tx_nr_pdcp_sn_ind"
    " high_delivered_nr_pdcp_sn_ind final_frame_ind lost_pkt_rpt data_rate_ind high_retx_nr_pdcp_sn_ind"
    " high_delivered_retx_nr_pdcp_sn_ind cause_rpt desrd_buff_sz_data_radio_bearer desrd_data_rate"
    " num_lost_nru_seq_num start_num_lost_nru_seq_num end_num_lost_nru_seq_num high_success_delivered_nr_pdcp_sn"
    " high_tx_nr_pdcp_sn cause_val high_success_delivered_retx_nr_pdcp_sn high_retx_nr_pdcp_sn pdcp_duplication_ind"
    " assistance_information_ind ul_delay_ind dl_delay_ind pdcp_duplication_activation_suggestion"
    " num_assistance_info_fields assistance_info_type num_octets_radio_qa_info radio_qa_info ul_delay_du_result"
    " dl_delay_du_result").split()}}


def expected(packet: bytes) -> dict:
    """Field -> the values that Wireshark should show for a packet."""
    tunnel, data, f = read_gtp(packet)
    out = {"gtp.teid": [tunnel], "gtp.tpdu_data": [data.hex()] if data else []}

    def add(name, *values):
        out["nrup." + name] = [v for v in values if v is not None]
    if isinstance(f, UserData):
        add("pdu_type", 0)
        for name, v in dict(dl_disc_blks=f.discard, dl_flush=f.flush is not None, report_polling=f.poll,
                            report_delivered=f.report_at is not None, user_data_existence_flag=f.more,
                            request_out_of_seq_report=f.beyond, ass_inf_rep_poll_flag=f.assist,
                            retransmission_flag=f.again).items():
            add(name, int(bool(v)))
        add("seq_num", f.number)
        add("dl_disc_nr_pdcp_pdu_sn", f.flush)
        add("dl_disc_num_blks", len(f.discard) or None)
        add("dl_disc_nr_pdcp_pdu_sn_start", *(a for a, _ in f.discard))
        add("disc_blk_sz", *(n for _, n in f.discard))
        add("dl_report_nr_pdcp_pdu_sn", f.report_at)
    elif isinstance(f, DeliveryStatus):
        add("pdu_type", 1)
        for name, v in dict(high_tx_nr_pdcp_sn_ind=f.sent, high_delivered_nr_pdcp_sn_ind=f.delivered,
                            final_frame_ind=f.final or None, lost_pkt_rpt=f.lost or None, data_rate_ind=f.rate,
                            high_retx_nr_pdcp_sn_ind=f.sent_again, high_delivered_retx_nr_pdcp_sn_ind=f.delivered_again,
                            cause_rpt=f.cause).items():
            add(name, int(v is not None))
        add("desrd_buff_sz_data_radio_bearer", f.buffer)
        add("desrd_data_rate", f.rate)
        add("num_lost_nru_seq_num", len(f.lost) or None)
        add("start_num_lost_nru_seq_num", *(a for a, _ in f.lost))
        add("end_num_lost_nru_seq_num", *(b for _, b in f.lost))
        add("high_success_delivered_nr_pdcp_sn", f.delivered)
        add("high_tx_nr_pdcp_sn", f.sent)
        add("cause_val", f.cause)
        add("high_success_delivered_retx_nr_pdcp_sn", f.delivered_again)
        add("high_retx_nr_pdcp_sn", f.sent_again)
    elif isinstance(f, Assistance):
        add("pdu_type", 2)
        for name, v in dict(pdcp_duplication_ind=f.duplicate, assistance_information_ind=f.quality or None,
                            ul_delay_ind=f.ul_delay, dl_delay_ind=f.dl_delay).items():
            add(name, int(v is not None))
        add("pdcp_duplication_activation_suggestion", int(bool(f.duplicate)))
        add("num_assistance_info_fields", len(f.quality) or None)
        add("assistance_info_type", *(k for k, _ in f.quality))
        add("num_octets_radio_qa_info", *(len(v) for _, v in f.quality))
        add("radio_qa_info", *(v.hex() for _, v in f.quality))
        add("ul_delay_du_result", None if f.ul_delay is None else round(1e3 * f.ul_delay))
        add("dl_delay_du_result", None if f.dl_delay is None else round(1e3 * f.dl_delay))
    return out


def random_packets(n: int, seed: int = 1) -> list:
    """Packets with random frames of the three types."""
    rng = np.random.default_rng(seed)

    def maybe(f):
        return f() if rng.random() < 0.5 else None

    def u(bits):
        return int(rng.integers(1 << bits))

    def flag():
        return bool(rng.random() < 0.5)

    def rows(a, b):
        return [(u(a), u(b)) for _ in range(int(rng.integers(0, 5)))]
    out = []
    for i in range(n):
        if i % 3 == 0:
            f = UserData(u(24), flag(), maybe(lambda: u(18)), maybe(lambda: u(18)), rows(18, 8), flag(), flag(), flag(),
                         flag())
        elif i % 3 == 1:
            f = DeliveryStatus(u(32), maybe(lambda: u(32)), maybe(lambda: u(18)), maybe(lambda: u(18)), rows(24, 24),
                               [], maybe(lambda: u(3)), maybe(lambda: u(18)), maybe(lambda: u(18)), final=flag())
        else:
            f = Assistance(maybe(flag), [(u(4), rng.bytes(int(rng.integers(1, 6)))) for _ in range(u(2))],
                           maybe(lambda: u(20) / 1e3), maybe(lambda: u(20) / 1e3))
        out.append(gtp_packet(u(32), rng.bytes(int(rng.integers(0, 100))), f))
    return out


def on_the_way() -> DualConnectivity:
    """A phone gets the first of two millimetre-wave cells, moves to the
    second one, loses it at once, goes back, loses the first one slowly, and
    gets it again."""
    t = np.arange(600) / 100
    a = np.interp(t, [0, 1.2, 1.4, 3.6, 3.9, 5.0, 5.1], [-84, -84, -90, -90, -118, -118, -85])
    b = np.interp(t, [0, 1.2, 1.3, 2.6, 2.61], [-140, -140, -78, -78, -150])
    cells = [NrCell(pci=p, identity=0x100 * p, fc=28e9, scs_khz=120, prbs=66) for p in (11, 22)]
    return DualConnectivity(
        ProtocolBench(duration=6.0, apps=[Ping()], internet=Internet(100), seed=1),
        DriveTest(cells, duration=6.0, traces=[RadioTrace(np.stack([a, b], 1))], load=0.0, seed=2,
                  control=ControlConfig(rlf=RlfTimers(t310=0.2), patience=1.0)))


def all_leaves(channel: str, data: bytes):
    """The values of a message and of those inside it that the codec leaves
    as octets."""
    name = channel + "-Message"
    for k, v in leaves(name, rrc_asn1().decode(name, data)):
        if k == "ul-DCCH-MessageNR":
            yield k, None
            yield from all_leaves("UL-DCCH", bytes.fromhex(v))
        else:
            yield k, v


def control(folder: Path) -> dict:
    """The RRC messages of a second base station that comes and goes."""
    r = on_the_way().run()
    cap, compared, wrong = folder / "control.pcap", 0, []
    n = write_rrc_pcap(cap, r.second.driver)
    packets = tree(cap)
    signals = r.messages()
    for s, p in zip(signals, packets[n - len(signals):], strict=True):
        mine, theirs = list(all_leaves(f"{s.direction}-{s.channel}", s.data)), list(read(parts(p, "nr-rrc")[0]))
        bad = [(a, b) for a, b in zip(mine, theirs) if not same(a, b)]
        compared += len(mine)
        if bad or len(mine) != len(theirs):
            wrong.append(dict(message=s.name, sent=s.sent, values=[len(mine), len(theirs)], first=bad[:1]))
    return dict(messages=len(signals), by_name=dict(Counter(s.name for s in signals)), values_compared=compared,
                mismatches=wrong, moves=[(m.kind, m.source, m.target) for m in r.moves()], failures=r.failures())


def number(x: str):
    try:
        return {"True": 1, "False": 0}[x] if x in ("True", "False") else int(x, 0)
    except ValueError:
        return x


def main(out: str | None = None) -> int:
    radio = dict(duration=1.5, dl_bits=1500.0, ul_bits=800.0)
    pair = DualConnectivity(
        ProtocolBench(apps=[Download(), Upload()], internet=Internet(100), seed=1, **radio),
        ProtocolBench(seed=2, **radio), BearerPath("duplicate"), XnLink(loss=0.01, capture=True),
        [(0.6, lambda p: p.outage(0)), (0.8, lambda p: p.outage(0, False)), (1.1, lambda p: p.duplicate(0, on=False))])
    result = pair.run()
    with tempfile.TemporaryDirectory() as tmp:
        cap, more = Path(tmp) / "xn.pcap", Path(tmp) / "random.pcap"
        n = write_xn_pcap(cap, result)
        frames = [udp_packet(0x0A010001, 2152, 0x0A010002, 2152, p) for p in random_packets(3000)]
        _write(more, ((0.0, p) for p in frames), 101)
        packets, rows = [p for _, p in pair.log] + frames, []
        for file in (cap, more):
            cmd = ["tshark", "-r", str(file), "-o", "gtp.dissect_tpdu_as:None", "-T", "fields", "-E", "occurrence=a",
                   "-E", "aggregator=,", "-e", "_ws.malformed", "-e", "udp.checksum.status", "-o",
                   "udp.check_checksum:TRUE"]
            r = subprocess.run(cmd + [a for f in FIELDS for a in ("-e", f)], capture_output=True, text=True, check=True)
            rows += [line.split("\t") for line in r.stdout.rstrip("\n").split("\n")]
        messages = control(Path(tmp))
    compared, wrong, malformed, sums, kinds = Counter(), [], 0, 0, Counter()
    for i, (row, p) in enumerate(zip(rows, packets, strict=True)):
        want = expected(p[28:])
        malformed += bool(row[0])
        sums += row[1] not in ("1", "")
        kinds[str(want.get("nrup.pdu_type", ["no frame"])[0])] += 1
        for f, text in zip(FIELDS, row[2:]):
            got = [text] if f == "gtp.tpdu_data" and text else [number(x) for x in text.split(",")] if text else []
            if f == "nrup.radio_qa_info" and text:
                got = text.split(",")
            if f in want or got:
                compared[f] += max(len(want.get(f, [])), 1)
                if got != want.get(f, []):
                    wrong.append(dict(packet=i + 1, field=f, wireshark=got[:4], propagon=want.get(f, [])[:4]))
    res = dict(packets_simulated=n, random_frames=len(frames), frames_by_type=dict(kinds),
               values_compared=sum(compared.values()), mismatches=len(wrong), malformed_frames=malformed,
               wrong_udp_checksums=sums, xn=result.xn(), control=messages,
               tshark=subprocess.run(["tshark", "--version"], capture_output=True, text=True).stdout.split("\n")[0])
    print(json.dumps(res, indent=1))
    for w in wrong[:10]:
        print(w)
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return int(bool(wrong or malformed or sums or messages["mismatches"]))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
