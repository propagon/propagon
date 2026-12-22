"""Phones with two base stations: which way a packet takes (TS 38.323), the
flow of data between the base stations (TS 38.425), what two ways are worth,
and what happens when one of them fails."""
import math
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from propagon.stack import (LCID, BearerPath, Download, DualConnectivity, Internet, PdcpConfig, PdcpEntity,
                            ProtocolBench, Splitter, XnLink, decode_mac_pdu, read_gtp, write_xn_pcap)
from propagon.stack.nru import DeliveryStatus, UserData
from propagon.system.traffic import Packets


class Waits:
    """An RLC entity in which ``n`` bytes wait for their first transmission."""

    def __init__(self, n=0):
        self.n = n

    def fresh(self):
        return self.n


def splitter(n_packets=0, size=100, **path):
    p = PdcpEntity(PdcpConfig(), acknowledged=True)
    s = Splitter(p, BearerPath(**dict(dict(threshold=0.0), **path)))
    s.rlc = [Waits(), Waits()]
    for i in range(n_packets):
        p.submit(bytes([i]) * size, 0.0)
    return p, s


# --------------------------------------------------------------- which way, TS 38.323
def test_split_threshold():
    p, s = splitter(10, threshold=1000.0)
    a, b = s.ports
    assert p.data_volume() == a.data_volume() == b.data_volume() == 1000
    assert b.next_pdu(0.0) is not None                                # 1000 bytes: either way
    assert a.data_volume() == 900 and b.data_volume() == 0            # now below the threshold: the primary way only
    assert not b.waiting() and b.next_pdu(0.0) is None and b.room() == 0
    s.rlc[0].n = 60
    assert b.data_volume() == 0
    s.rlc[1].n = 40                                                   # data in both RLC entities count, too
    assert b.data_volume() == 900 and b.next_pdu(0.0) is not None
    assert a.next_pdu(0.0) is not None and s.stats["pdus"] == [1, 2]
    # the other way round, and a threshold of infinity: only the primary way
    p, s = splitter(10, primary="secondary", threshold=math.inf)
    assert s.ports[0].next_pdu(0.0) is None and s.ports[1].next_pdu(0.0) is not None


def test_control_pdus_take_the_primary_way():
    for mode in ("split", "duplicate"):
        p, s = splitter(1, mode=mode, primary="secondary")
        p.send_status_report()
        a, b = s.ports
        n = p.data_volume()
        assert b.data_volume() == n and a.data_volume() == (100 if mode == "duplicate" else n)
        if mode == "duplicate":
            assert a.next_pdu(0.0)[0] & 0x80                          # data, although the report is the first
        assert not b.next_pdu(0.0)[0] & 0x80                          # the report
        assert not p.control


def test_duplication():
    p, s = splitter(5, mode="duplicate")
    a, b = s.ports
    first = [a.next_pdu(0.0) for _ in range(3)]
    assert b.data_volume() == sum(map(len, first)) + 200 and a.data_volume() == 200
    assert b.next_pdu(0.0) == first[0]                                # the same bytes, encrypted once
    p.acknowledge(first[1])                                           # the phone has it: the copy is not needed
    assert b.next_pdu(0.0) == first[2] and s.stats["copies"] == 3
    # the second way can be ahead of the first
    x = b.next_pdu(0.0)
    assert a.next_pdu(0.0) == x
    a.next_pdu(0.0)
    s.set_duplication(False)                                          # the copies of the way that is not primary go
    assert not b.copies and b.data_volume() == 0 and s.stats["pdus"] == [5, 3]
    # and a copy that comes too late is not sent
    p = PdcpEntity(PdcpConfig(discard_timer=0.05), acknowledged=False)
    s = Splitter(p, BearerPath("duplicate"))
    p.submit(b"x" * 10, 0.0)
    p.submit(b"y" * 10, 0.04)
    assert s.ports[0].next_pdu(0.045) and s.ports[0].next_pdu(0.045)
    assert s.ports[1].next_pdu(0.06)[-1:] != b"" and s.stats["pdus"] == [2, 1] and s.ports[1].next_pdu(0.06) is None


def test_recovery_when_a_way_fails():
    p, s = splitter(6)
    a, b = s.ports
    sent = {0: [], 1: []}
    for way in (0, 1, 1, 0, 1):
        sent[way].append(s.ports[way].next_pdu(0.0))
    p.acknowledge(sent[1][1])
    s.close(1)
    assert s.stats["recovered"] == 2 and s.main == 0
    # ascending COUNT, before the packet that nobody has sent yet (Clause 5.5)
    assert [a.next_pdu(0.0) for _ in range(2)] == [sent[1][0], sent[1][2]]
    assert a.next_pdu(0.0) is not None and a.next_pdu(0.0) is None and b.next_pdu(0.0) is None
    s.reopen(1)
    p.submit(b"z" * 10, 0.0)
    assert b.next_pdu(0.0) is not None
    # when the primary way fails, the other one takes its place, below the threshold as well
    p, s = splitter(1, primary="secondary", threshold=math.inf)
    s.close(1)
    assert s.main == 0 and s.ports[0].next_pdu(0.0) is not None


# ------------------------------------------------------------------- two radios
RADIO = dict(pattern="FDD", scs_khz=30, rbgs=17, dl_bits=1500.0, ul_bits=1500.0)


def regular(n, every, size, direction="DL", name="x"):
    """``n`` packets of ``size`` bytes, one ``every`` so many seconds."""
    return Packets(np.zeros(n, int), 1e-4 + every * np.arange(n), np.full(n, 8.0 * size), np.full(n, np.inf),
                   np.zeros(n, int), [name], direction)


def pair(path, traffic, five_qi=8, duration=1.0, xn=None, actions=(), second=None, seed=1, **radio):
    radio = dict(RADIO, **radio)
    a = ProtocolBench(traffic=traffic, flows={"x": five_qi}, duration=duration, seed=seed, **radio)
    b = ProtocolBench(duration=duration, seed=seed + 100, **dict(radio, **(second or {})))
    return DualConnectivity(a, b, path=path, xn=xn or XnLink(), actions=list(actions))


def test_with_one_way_nothing_changes():
    traffic = regular(300, 0.003, 700)
    alone = ProtocolBench(traffic=traffic, flows={"x": 8}, duration=1.0, seed=1, bler=0.2, **RADIO).run()
    r = pair(BearerPath("master"), traffic, bler=0.2).run()
    np.testing.assert_array_equal(r.driver.ip_done, alone.driver.ip_done)
    assert r.use == alone.use and r.flows() == alone.flows()
    assert r.second.use == {"DL": 0.0, "UL": 0.0} and r.xn()["to secondary"]["packets"] == 0
    # bearers without a path of their own stay at the master node
    r = pair({2: BearerPath("secondary")}, traffic, bler=0.2).run()
    np.testing.assert_array_equal(r.driver.ip_done, alone.driver.ip_done)


@pytest.mark.parametrize("direction", ["DL", "UL"])
def test_the_link_between_the_base_stations_adds_its_delay(direction):
    traffic = regular(200, 0.005, 200, direction)
    late = {}
    for delay in (0.0, 0.004, 0.010):
        r = pair(BearerPath("secondary"), traffic, duration=1.1, xn=XnLink(delay), bler=0.0).run()
        late[delay] = r.flows()["x"]["mean_ms"]
        assert r.flows()["x"]["delivered"] == 1.0
    # multiples of a slot (0.5 ms)
    assert late[0.004] - late[0.0] == pytest.approx(4.0) and late[0.010] - late[0.0] == pytest.approx(10.0)


@pytest.mark.parametrize("direction", ["DL", "UL"])
def test_the_speeds_of_both_radios_add_up(direction):
    size = 1400
    traffic = regular(16_000, 1.5 / 16_000, size, direction)          # more than both radios can take

    def rate(mode, delay=0.005):
        r = pair(BearerPath(mode), traffic, 9, 1.5, XnLink(delay), second=dict(dl_bits=2500.0, ul_bits=2500.0)).run()
        t = r.driver.ip_done
        return 8e-6 * size * np.count_nonzero((t > 0.5) & (t < 1.5)), r
    one, two = rate("master")[0], rate("secondary")[0]
    assert two / one == pytest.approx(2500 / 1500, rel=0.03)
    for delay in (0.0, 0.005, 0.030):
        both, r = rate("split", delay)
        assert both == pytest.approx(one + two, rel=0.03)
        d = "DL" if direction == "DL" else "UL"
        assert r.use[d] > 0.97 and r.second.use[d] > 0.9
        w = r.ways()[direction]
        assert w["secondary"] / w["master"] == pytest.approx(2500 / 1500, rel=0.12)


@pytest.mark.parametrize("mode", ["split", "duplicate", "secondary"])
@pytest.mark.parametrize("direction", ["DL", "UL"])
def test_every_packet_arrives_once_and_in_order(mode, direction):
    rate = 2 if mode == "split" else 1                                # one radio takes 41 Mbit/s
    traffic = regular(5000 * rate, 0.0002 / rate, 850, direction)
    r = pair(BearerPath(mode), traffic, duration=1.6, xn=XnLink(0.003, jitter=0.002, loss=0.01), bler=0.3,
             harq_max_tx=3).run()
    done = r.driver.ip_done
    received = r.driver.stacks[0].pdcp["UL" if direction == "DL" else "DL"][4].stats
    assert r.xn()["to secondary"]["lost"] + r.xn()["to master"]["lost"] > 0
    if direction == "DL":                                             # what is lost between the nodes is sent again
        assert np.isfinite(done).all() and received["lost"] == 0
    else:                                                             # what the phone has given to the second one, not
        share = {"split": 0.5, "duplicate": 0.1, "secondary": 1.0}[mode]
        assert 0 < received["lost"] < 0.015 * share * done.size
    assert (np.diff(done[np.isfinite(done)]) >= 0).all()
    if mode == "duplicate":
        assert received["rx_duplicates"] > 100


def test_two_ways_against_errors():
    """Without HARQ and RLC retransmissions a packet is lost when both ways
    lose it: 1 - p^2 instead of 1 - p."""
    n, p = 3000, 0.1
    share = {}
    for mode in ("master", "duplicate"):
        r = pair(BearerPath(mode), regular(n, 0.001, 100), 82, n * 0.001 + 0.1, XnLink(0.001), bler=p, harq_max_tx=1,
                 stack=dict(grant="configured")).run()
        share[mode] = r.flows()["x"]["delivered"]
    assert share["master"] == pytest.approx(1 - p, abs=3 * math.sqrt(p * (1 - p) / n))
    assert share["duplicate"] == pytest.approx(1 - p * p, abs=3 * math.sqrt(p * p / n))


def test_the_network_switches_duplication_with_a_control_element():
    """TS 38.321 Clause 6.1.3.11: bit i is the i-th bearer that can be
    duplicated, in the order of the logical channels."""
    traffic = Packets.concat([regular(500, 0.002, 200, d, name) for d in ("DL", "UL") for name in "xy"])
    seen = []

    def look(p):
        seen.append([p.splits[0]["UL"][k].duplicate for k in (4, 5)] + [p.splits[0]["DL"][k].duplicate for k in (4, 5)])
    a = ProtocolBench(traffic=traffic, flows={"x": 8, "y": 2}, duration=1.1, seed=1, bler=0.0,
                      stack=dict(record=[0]), **RADIO)
    b = ProtocolBench(duration=1.1, seed=2, bler=0.0, **RADIO)
    p = DualConnectivity(a, b, BearerPath("split", threshold=math.inf), actions=[
        (0.3, lambda p: p.duplicate(0, 8)), (0.3001, look), (0.31, look),
        (0.6, lambda p: p.duplicate(0)), (0.61, look), (0.8, lambda p: p.duplicate(0, on=False)), (0.81, look)])
    r = p.run()
    # the downlink at once, the uplink when the control element has arrived
    five = [b.qos.value for b in r.driver.bearers]
    k = five.index(8)
    only = [i == k for i in range(2)]
    assert seen == [[False, False] + only, only + only, [True] * 4, [False] * 4]
    elements = [body for x in r.driver.log if x[1] == "DL" for lcid, body in decode_mac_pdu(x[5])[1]
                if lcid == LCID.DUPLICATION]
    assert elements == [bytes([1 << k]), b"\x03", b"\x00"]
    s = r.driver.stacks[0].pdcp
    for d in ("DL", "UL"):                                            # about 250 of 500 packets went both ways
        assert 230 < s[d][4 + k].stats["rx_duplicates"] < 270
        assert 80 < s[d][5 - k].stats["rx_duplicates"] < 120
    assert r.flows()["x"]["delivered"] == r.flows()["y"]["delivered"] == 1.0


@pytest.mark.parametrize("direction", ["DL", "UL"])
@pytest.mark.parametrize("path", [dict(threshold=0.0), dict(primary="secondary", threshold=math.inf),
                                  dict(mode="duplicate")])
def test_when_the_second_radio_link_fails(direction, path):
    size = 1300 if path.get("threshold") == 0.0 else 700              # 52 or 28 Mbit/s, one radio takes 46
    traffic = regular(5000, 0.0002, size, direction)
    p = pair(BearerPath(**path), traffic, duration=1.4, bler=0.1, second=dict(stack=dict(record=[0])),
             actions=[(0.4, lambda p: p.outage(0)), (0.7, lambda p: p.outage(0, False))])
    r = p.run()
    t = r.driver.ip_done
    assert np.isfinite(t).all() and (np.diff(t) >= 0).all()           # nothing is lost
    split = p.splits[0][direction][4]
    assert path.get("mode") == "duplicate" or split.stats["recovered"] > 0
    # no block was decoded by the second base station in the meantime, and it is used again afterwards
    when = np.array([x[0] for x in p.second.log if x[1] == direction])
    assert not ((when > 0.402) & (when < 0.7)).any() and (when > 0.71).sum() > 100
    late = t - 1e-4 - 0.0002 * np.arange(5000)
    # one radio has to carry nearly everything for a while
    assert late[2000:3500].max() < 0.1 and late[-500:].max() < 0.03


def test_the_flow_between_the_nodes():
    """The secondary node asks for as much as its radio takes until the next
    data can come: its radio never waits, and little waits for its radio."""
    size, n = 1400, 12_000
    seen = []
    p = pair(BearerPath("secondary"), regular(n, 1.2 / n, size), 9, 1.2, XnLink(0.010, capture=True), bler=0.1,
             actions=[(t, lambda p: seen.append((p.feeds[0][4].bytes - p.relays[0][4].flying, p.relays[0][4].queued)))
                      for t in np.arange(0.4, 1.2, 0.01)])
    r = p.run()
    flying, queued = np.array(seen).T
    t = r.driver.ip_done
    rate = size * np.count_nonzero((t > 0.4) & (t < 1.2)) / 0.8       # bytes per second
    assert r.second.use["DL"] > 0.95 and queued.min() > 0
    assert flying.mean() == pytest.approx(rate * p.xn.loop, rel=0.15)
    assert queued.max() < rate * 0.030
    # reports come at most every 5 ms, every packet has the next number
    frames = [(t, read_gtp(x[28:])) for t, x in p.log]
    reports = [t for t, (_, _, f) in frames if isinstance(f, DeliveryStatus)]
    numbers = [f.number for _, (_, _, f) in frames if isinstance(f, UserData)]
    assert np.diff(reports).min() > 0.00499 and numbers == list(range(len(numbers)))
    ends = Counter(tunnel for _, (tunnel, _, _) in frames)
    assert len(ends) == 2                                             # a tunnel per direction


def test_light_traffic_takes_the_faster_way():
    """When the master node can send at once, the secondary node, which is
    30 ms away, only makes packets late."""
    light, heavy = regular(400, 0.002, 500), regular(9000, 0.8 / 9000, 1200)
    share = {}
    for name, traffic in (("light", light), ("heavy", heavy)):
        r = pair(BearerPath(), traffic, 9, 1.0, XnLink(0.030)).run()
        w = r.ways()["DL"]
        share[name] = w["secondary"] / (w["master"] + w["secondary"])
        if name == "light":
            assert r.flows()["x"]["p95_ms"] < 10
    assert share["light"] == 0.0 and share["heavy"] > 0.4


def test_a_download_over_two_base_stations():
    def run(dual):
        radio = dict(duration=1.5, dl_bits=1500.0, ul_bits=800.0)
        a = ProtocolBench(apps=[Download()], internet=Internet(100), seed=1, **radio)
        r = DualConnectivity(a, ProtocolBench(seed=2, **radio)).run() if dual else a.run()
        return r.summary(), r
    s, r = run(True)
    alone, _ = run(False)
    assert s["apps"]["download"]["goodput_mbps"] > 1.5 * alone["apps"]["download"]["goodput_mbps"]
    assert s["ways"]["DL"]["secondary"] > 1e6 and s["xn"]["tunnels"]["reports"] > 100
    assert set(s["second_use"]) == {"DL", "UL"} and r.ways(0) == s["ways"]
    assert run(True)[0] == s                                          # the same again gives the same result


def test_the_study_of_3gpp():
    """R2-133603, Figure 2: a file of 8 Mbyte over one and two links of 10
    Mbit/s with 30 % block errors (all points: the tool)."""
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    from check_dual_connectivity import bit_rate
    assert bit_rate(8, None) == pytest.approx(7.1, rel=0.06)
    assert bit_rate(8, 160) == pytest.approx(13.2, rel=0.03)


def test_what_does_not_fit():
    with pytest.raises(ValueError, match="mode is"):
        BearerPath("both")
    with pytest.raises(ValueError, match="primary is"):
        BearerPath(primary="first")
    a = ProtocolBench(duration=0.1)
    with pytest.raises(ValueError, match="same number of users"):
        DualConnectivity(a, ProtocolBench(duration=0.1, n_users=2))
    with pytest.raises(ValueError, match="belong to the first"):
        DualConnectivity(a, ProtocolBench(duration=0.1, apps=[Download()]))
    r = DualConnectivity(a, ProtocolBench(duration=0.1)).run()
    with pytest.raises(ValueError, match="capture"):
        write_xn_pcap("/dev/null", r)


@pytest.mark.skipif(shutil.which("tshark") is None, reason="needs tshark")
def test_wireshark_reads_the_same_frames():
    tool = Path(__file__).parents[1] / "tools" / "check_xn_wireshark.py"
    assert subprocess.run([sys.executable, str(tool)], capture_output=True, timeout=100).returncode == 0
