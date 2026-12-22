"""Apps from one device to another over a direct link: formats, set-up,
repeats, the choice of the modulation, both directions at once, and links that
break."""
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from propagon.link.adaptation import cqi_thresholds, mcs_thresholds
from propagon.stack import Call, Download, Internet, Ping, ProtocolBench, Upload, WebPage
from propagon.stack.bearers import bearer_for
from propagon.stack.pc5 import ResourcePool, TxSettings, decode_sl_pdu, read_bearer_message
from propagon.stack.pcap import write_ip_pcap, write_rrc_pcap
from propagon.stack.peer import CSI_REPORT, PeerConfig, _priority
from propagon.stack.rrc import read_message
from propagon.stack.sidelink import Messages, Sidelink, _Grant
from propagon.stack.tables import five_qi, pqi
from propagon.stack.v2x import DeviceChannel, HighwayChannel, SidelinkRadio

PLAIN = SidelinkRadio(antennas=(1, 1), receiver="mrc", emissions=None, loss_db=(0.0, 0.0))


def steady(loss_db: float) -> DeviceChannel:
    """Two devices with a fixed loss and no fading."""
    return DeviceChannel([0, 40.0], loss=np.full((2, 2), float(loss_db)), k_db=60.0)


def pair(apps, duration: float, channel=None, **how):
    r = Sidelink(channel or DeviceChannel([0, 40.0], k_db=10.0), apps=apps, **how).run(duration)
    return r, r.links[0]


# --------------------------------------------------------------------- the formats
def test_a_packet_byte_by_byte():
    """The bytes of an IP packet on the way (TS 38.321 6.1.6, 38.322 6.2.2,
    38.323 6.2.2.4 and .5, 37.324 6.2.2.4)."""
    sim = Sidelink(steady(80), apps=[Call(user=1, peer=0), Ping(user=1, peer=0)], capture=True)
    link = sim.links[0]
    link.pdus = []
    r = sim.run(0.1)
    sent = [p for _, at, p in r.gateway.log if at == "phone" and p[12:16] == bytes([10, 45, 0, 1])]
    voice, echo = next(p for p in sent if p[9] == 17), next(p for p in sent if p[9] == 1)
    found = {}
    for _, device, pdu in link.pdus:
        assert pdu[0] >> 4 == 0                                       # version of the format
        # the subheader has the 16 upper bits of the source and the 8 upper bits of the destination
        assert int.from_bytes(pdu[1:3], "big") == link.identity(device, 1) >> 8 and pdu[3] == 0
        i = 4
        while i < len(pdu) and pdu[i] & 0x3F != 63:                   # R | F | LCID, length
            lcid, long = pdu[i] & 0x3F, pdu[i] >> 6 & 1
            if lcid == CSI_REPORT:
                i += 2
                continue
            n = int.from_bytes(pdu[i + 1:i + 2 + long], "big")
            i += 2 + long
            if device == 1:
                found.setdefault(lcid, pdu[i:i + n])
            i += n
        assert i == len(pdu) or not any(pdu[i + 1:])                  # padding
    # the call: RLC UM with a whole SDU | PDCP data, SN 0 of 12 bits | no key (16 bits) | SDAP data, flow 1
    assert found[4] == bytes([0x00, 0x80, 0x00, 0x00, 0x00, 0x81]) + voice
    # the ping: RLC AM data with SN 0 of 18 bits | PDCP SN 0 of 18 bits | no key | SDAP data, flow 2
    assert found[5][0] & 0xBF == 0x80 and found[5][1:3] == bytes(2)   # the poll bit may be set
    assert found[5][3:] == bytes([0x80, 0, 0, 0, 0, 0x82]) + echo


def test_signalling_bearer_and_captures(tmp_path):
    """SL-SRB3: LCID 3, RLC AM and PDCP with 12-bit numbers, no MAC-I without
    keys (TS 38.331 Clause 9.1.1.4)."""
    sim = Sidelink(steady(80), apps=[Ping(user=0, peer=1)], capture=True)
    link = sim.links[0]
    link.pdus = []
    r = sim.run(0.1)
    (t0, u0, first, a), (t1, u1, second, b) = link.signals
    assert (u0, first, u1, second) == (0, "rrcReconfigurationSidelink", 1, "rrcReconfigurationCompleteSidelink")
    pdu = next(p for _, u, p in link.pdus if u == 0)
    _, _, sdus, ces, _ = decode_sl_pdu(pdu)
    assert sdus == [(3, bytes([0xC0, 0, 0, 0, 0, 0]) + a)] and not ces        # D/C, poll | SN | R, SN | key
    pdu = next(p for _, u, p in link.pdus if u == 1 and any(s[1].endswith(b) for s in decode_sl_pdu(p)[2]))
    assert (3, bytes([0xC0, 0, 0, 0, 0, 0]) + b) in decode_sl_pdu(pdu)[2]
    assert read_message("SCCH", a)[2] == read_message("SCCH", b)[2]            # the same transaction
    # captures: exported PDUs, and IP packets at both ends
    assert write_rrc_pcap(tmp_path / "rrc.pcap", r) == 2
    raw = (tmp_path / "rrc.pcap").read_bytes()
    assert raw.count(b"nr-rrc.scch") == 2 and raw.endswith(b) and a in raw
    assert bytes([10, 0, 0, 1]) in raw and bytes([10, 0, 0, 2]) in raw
    n = write_ip_pcap(tmp_path / "phone.pcap", r)
    assert n == len([1 for _, at, _ in r.gateway.log if at == "phone"]) > 0
    assert write_ip_pcap(tmp_path / "peer.pcap", r, "server") > 0


def test_bearers_in_the_message():
    """The second device sets up what the message of the first one says."""
    r, link = pair([Download(user=0, peer=1, size=1e5), Call(user=1, peer=0), Ping(user=0, peer=1, qos=1)], 0.3)
    rows, latency, _ = read_bearer_message(link.signals[0][3])
    assert latency == link.config.report_within
    assert [(b.identity, b.lcid, b.rlc.mode, b.flows) for b in rows] == [
        (b.identity, b.lcid, b.rlc.mode, b.flows) for b in link.bearers] and len(rows) == 2
    for a, b in zip(rows, link.bearers):
        assert (a.rlc.sn_bits, a.pdcp.sn_bits, a.sdap) == (b.rlc.sn_bits, b.pdcp.sn_bits, True)
    # apps with the same QoS share a bearer, also when they begin at different ends
    assert [b.priority for b in link.bearers] == [_priority(bearer_for(9).qos), _priority(bearer_for(1).qos)]
    assert all(a.counts[d]["arrived"] > 0 for a in r.apps.values() for d in ("UL", "DL"))


def test_priorities():
    """PQI levels are those of the sidelink, 5QI levels are spread over 2 to
    8."""
    assert [_priority(pqi(v)) for v in (21, 23, 55, 90)] == [pqi(v).priority for v in (21, 23, 55, 90)]
    ours = {v: _priority(five_qi(v)) for v in (69, 5, 1, 2, 4, 6, 8, 9)}
    assert ours == {69: 2, 5: 2, 1: 3, 2: 5, 4: 6, 6: 7, 8: 7, 9: 8} or min(ours.values()) >= 2
    levels = sorted(ours, key=lambda v: five_qi(v).priority)
    assert [ours[v] for v in levels] == sorted(ours.values())         # never the other way round


# -------------------------------------------------------------------------- set-up
def test_set_up():
    """The first packet opens the connection. Data of the first device goes
    out only after the answer (TS 38.331 Clause 5.8.9.1a.2.2)."""
    sim = Sidelink(steady(80), apps=[Ping(user=0, peer=1, start=0.05)])
    link = sim.links[0]
    link.pdus = []
    sim.run(0.2)
    assert [(u, e) for _, u, e in link.log] == [(0, "opens"), (1, "connected"), (0, "connected")]
    assert link.log[0][0] == pytest.approx(0.05, abs=1e-3)
    t = {(u, e): x for x, u, e in link.log}
    first_data = {u: min(x for x, v, p in link.pdus if v == u and any(c > 3 for c, _ in decode_sl_pdu(p)[2]))
                  for u in (0, 1)}
    assert first_data[0] > t[0, "connected"] and first_data[1] > t[1, "connected"]
    # two messages in at most a window each, and the time that the second device needs for its settings
    slot, cfg = sim.pool.slot_s, link.config
    least = cfg.rrc_delay + 2 * slot + 2 * link.rx_delay
    assert least < link.setup < cfg.rrc_delay + 2 * (cfg.window + 3) * slot + 4 * link.rx_delay
    assert link.summary()["setup_ms"] == pytest.approx(1e3 * link.setup)


def test_nobody_answers():
    """Too far away: after missing answers the connection counts as lost, and
    the device tries again after a while."""
    r, link = pair([Ping(user=0, peer=1)], 3.0, steady(200), peers=PeerConfig(again=0.5))
    assert link.state in ("lost", "connecting") and math.isnan(link.setup)
    tries = [t for t, _, e in link.log if e == "opens"]
    lost = [(t, e) for t, _, e in link.log if e.startswith("lost")]
    assert len(tries) > 2 and all(e == "lost: no answers" for _, e in lost)
    assert np.allclose(np.array(tries[1:]) - np.array([t for t, _ in lost])[:len(tries) - 1], 0.5, atol=1e-3)
    # noise sounds like an answer in 1 % of the cases, and the count of missing answers begins again
    s = link.stats[0]
    assert s["unanswered"] >= link.config.lost_after * len(lost)
    assert s["confirmed"] + s["refused"] < 0.06 * s["unanswered"]
    assert r.apps["ping"].summary()["answered"] == 0 and not link.stats[1]["blocks"]


def test_time_limit_of_the_set_up():
    """T400 ends a set-up without an answer, here because the other device
    needs too long."""
    r, link = pair([Ping(user=0, peer=1)], 0.5, steady(80), peers=PeerConfig(t400=0.1, rrc_delay=0.3, again=None))
    assert [e for _, u, e in link.log if u == 0] == ["opens", "lost: no answer to the set-up"]
    assert link.log[1][0] - link.log[0][0] == pytest.approx(0.1, abs=1e-3)
    assert link.state == "lost" and len([e for _, u, e in link.log if e == "opens"]) == 1


# ------------------------------------------------------------------------- the data
def test_a_download_between_devices():
    """Everything arrives in order, close to the speed that the rules allow:
    three quarters of the slots with the largest block."""
    size = 3_000_000
    r, link = pair([Download(user=0, peer=1, size=size)], 1.5, steady(80))
    app = r.apps["download"]
    s = app.summary()
    assert s["finished"] and s["retransmissions"] == 0
    best = 8 * r.sim._bytes(28, 5) / r.sim.pool.slot_s * link.config.share / 1e6
    top = 8 * r.sim._bytes(link.settings.mcs[1], 5) / r.sim.pool.slot_s * link.config.share / 1e6
    assert 0.8 * top < s["goodput_mbps"] < top <= best
    st = link.stats[1]                                                # device 1 has the file
    assert st["bytes"] > size and st["lost"] == 0 and st["confirmed"] == st["blocks"]
    assert link.summary()[1]["attempts"] < 1.1
    # the trace has the first transmission of every block
    assert len(link.trace[1]) == st["blocks"] and sum(x[3] for x in link.trace[1]) == st["bytes"]


def test_both_directions_at_once():
    """Two downloads in opposite directions share the time fairly, and the
    devices seldom send in the same slot."""
    r, link = pair([Download(user=0, peer=1, size=1e8), Upload(user=0, peer=1, size=1e8)], 2.0, steady(80), log=True)
    slots = {u: {x.slot for x in r.log if x.device == u} for u in (0, 1)}
    both = len(slots[0] & slots[1])
    assert both < 0.05 * len(slots[0] | slots[1])
    a, b = (len(slots[u]) for u in (0, 1))
    assert 0.7 < a / b < 1.4 and a + b > 0.8 * r.sim.slot            # little time is left unused
    # one that knows nothing of the other's plans loses much more
    how = dict(pool=ResourcePool(psfch_period=1), log=True)
    r2, link2 = pair([Download(user=0, peer=1, size=1e8), Upload(user=0, peer=1, size=1e8)], 1.0, steady(80), **how)
    slots = [{x.slot for x in r2.log if x.device == u} for u in (0, 1)]
    assert len(slots[0] & slots[1]) > 0.2 * len(slots[0] | slots[1])
    assert not any(x.sci1.period_ms for x in r2.log)


def test_one_of_two_leaves_a_slot_in_which_both_send():
    """Two devices whose repeating slots are the same never hear each other
    there. One of them has to look for other slots."""
    sim = Sidelink(steady(80), apps=[Download(user=0, peer=1, size=1e8), Upload(user=0, peer=1, size=1e8)], log=True)

    def force():                                                      # the peer takes the phone's slots
        theirs, mine = ([g for g in sim._grants[u] if g.step] for u in (0, 1))
        assert theirs and mine
        for g in mine:
            sim._release(g)
        for old, g in zip(mine, theirs):
            sim._numbers += 1
            new = _Grant(sim._numbers, old.flow, [(s + g.step, x) for s, x in g.resources], g.length,
                         g.last + g.step, g.priority, g.step, g.period_ms, 50, 500)
            sim._grants[1].append(new)
            sim._book(new)

    sim.clock.at(0.3, force)
    r = sim.run(0.5)
    slots = [{x.slot for x in r.log if x.device == u and x.time > 0.3} for u in (0, 1)]
    both = sorted(slots[0] & slots[1])
    assert 1 <= len(both) < 25                                        # of 400
    assert both[-1] - both[0] < 60 and len(slots[0] | slots[1]) > 360
    assert r.links[0].state == "connected" and not any(s["lost"] for s in r.links[0].stats.values())


def test_repeats_of_a_block():
    """A block is repeated with the same process and NDI until its receiver
    confirms it, and never more often than allowed; at most 16 at a time."""
    channel = DeviceChannel([0, 1500.0], velocity=[[0, 0], [0, 20.0]], step=1e9)
    r, link = pair([Download(user=0, peer=1, size=1e8)], 1.5, channel, log=True)
    last, tries = {}, []
    for x in r.log:
        key = x.device, x.sci2.process
        if x.attempt == 0:
            if key in last:
                tries.append(last[key][1] + 1)
                assert last[key][0] != x.sci2.ndi                     # new data: the indicator changes
        else:
            assert last[key] == (x.sci2.ndi, x.attempt - 1)
        last[key] = x.sci2.ndi, x.attempt
    assert max(tries) <= link.config.attempts and np.mean(np.array(tries) > 1) > 0.05
    assert max(x.sci2.process for x in r.log) <= 15
    s = link.stats[1]
    assert s["refused"] > 30 and r.apps["download"].summary()["retransmissions"] == 0
    # repeats use other redundancy versions after a complaint
    assert {x.sci2.rv for x in r.log if x.attempt == 1} >= {2}


def test_errors_follow_the_target():
    """The outer loop keeps the share of failed first attempts near the
    target, whatever the channel."""
    for target in (0.05, 0.2):
        channel = DeviceChannel([0, 1500.0], velocity=[[0, 0], [0, 10.0]], step=1e9)
        r, link = pair([Download(user=0, peer=1, size=1e8)], 2.0, channel, peers=PeerConfig(target=target), log=True)
        first = [x for x in r.log if x.device == 1 and x.attempt == 0 and x.slot > 1000]
        busy = {x.slot for x in r.log if x.device == 0}
        failed = np.mean([not x.got[0] for x in first if x.slot not in busy])
        assert abs(failed - target) < 0.35 * target


def test_modulation_follows_the_channel():
    """Without fading the SNR is known: the MCS lies where the quality report
    and the thresholds put it."""
    pool, seen = ResourcePool(psfch_period=1, periods_ms=(0, 2, 5, 10, 20, 50, 100)), []
    for loss in (100, 110, 120):
        r, link = pair([Download(user=0, peer=1, size=1e8)], 0.8, steady(loss), radio=PLAIN)
        snr = 23 + 2 * PLAIN.gain_dbi - loss - (-174 + 10 * math.log10(pool.n_prb * 360e3) + PLAIN.noise_figure_db)
        used = np.array([m for t, m, n, _ in link.trace[1] if t > 0.4 and n == 5])
        steps, limits = cqi_thresholds("table1"), mcs_thresholds("qam64", 0.1)
        cqi, most = max(i for i, x in enumerate(steps) if x <= snr), link.settings.mcs[1]
        # the report is a step below the SNR, the outer loop moves back by at most 6 dB
        low = max(i for i, x in limits.items() if x <= steps[cqi])
        high = max(i for i, x in limits.items() if x <= snr + 1.0)
        assert min(low, most) <= np.median(used) <= min(high, most)
        seen.append(np.median(used))
    assert seen[0] > seen[1] > seen[2]


def test_quality_reports():
    """Questions are a bit in the second control stage, answers a control
    element of one octet that comes in time."""
    sim = Sidelink(steady(100), apps=[Download(user=0, peer=1, size=1e8)], log=True, radio=PLAIN,
                   peers=PeerConfig(report_within=10, report_every=0.04))
    link = sim.links[0]
    link.pdus = []
    r = sim.run(0.8)
    asked = [x for x in r.log if x.device == 1 and x.sci2.csi_request]
    reports = [(t, ce) for t, u, p in link.pdus if u == 0 for ce in decode_sl_pdu(p)[3]]
    assert len(asked) > 10 and min(np.diff([x.slot for x in asked])) >= 11
    assert all(k == CSI_REPORT and len(v) == 1 and v[0] & 0x87 == 0 for _, (k, v) in reports)   # rank 1, reserved bits
    slot, brought = sim.pool.slot_s, {x.slot: x for x in r.log if x.device == 0}
    for t, _ in reports:
        k = round((t - link.rx_delay) / slot) - 1                     # the slot that brought it
        if brought[k].attempt == 0:
            assert k - max(x.slot for x in asked if x.slot < k) <= 10
    assert len(reports) > 0.5 * len(asked)                            # the others would have come too late
    snr = 23 + 6 - 100 - (-174 + 10 * math.log10(50 * 360e3) + PLAIN.noise_figure_db)
    cqi = max(i for i, x in enumerate(cqi_thresholds("table1")) if x <= snr)
    assert np.median([v[0] >> 3 for _, (_, v) in reports]) == pytest.approx(cqi, abs=1)


def test_urgent_packets_go_first():
    """A ping in a bearer of its own passes the queue of a download."""
    def median(qos):
        r, _ = pair([Download(user=0, peer=1, size=1e8), Ping(user=0, peer=1, qos=qos, interval=0.05, start=0.3)], 1.3)
        return r.apps["ping"].summary()["median_ms"]
    own, shared = median(1), median(9)
    assert own < 12 and shared > 3 * own


# -------------------------------------------------------------------- broken links
def test_a_wall_between_the_devices():
    """A wall ends the connection after 32 missing answers; the devices set it
    up again, with new identities, and the download goes on."""
    channel = DeviceChannel([0, 40.0], k_db=10.0)
    channel.block(0, 1, 0.5, 0.9, 80.0)
    sim = Sidelink(channel, apps=[Download(user=0, peer=1, size=1e8)], log=True, peers=PeerConfig(again=0.3))
    link = sim.links[0]
    link.pdus = []
    r = sim.run(2.0)
    lost = [(t, u, e) for t, u, e in link.log if e.startswith("lost")]
    assert lost and all(e == "lost: no answers" for *_, e in lost) and 0.5 < lost[0][0] < 0.56
    arrived = np.array([t for t, _, _ in link.pdus])
    assert not ((arrived > 0.502) & (arrived < 0.9)).any() and (arrived < 0.5).sum() > 300
    assert link.state == "connected" and link.summary()["connections"] >= 2
    again = max(t for t, _, e in link.log if e == "connected")
    assert again > 0.9
    # a new connection has a new number, which is part of the identities
    a, b = r.log[0].sci2.destination, r.log[-1].sci2.destination
    assert b >> 12 > a >> 12 and link.ends["UL"].number == link.ends["DL"].number > 1
    rate = r.apps["download"].goodput()
    assert rate > 0
    later = [x.bytes for x in r.log if x.time > again + 0.2 and x.device == 1 and x.attempt == 0]
    assert sum(later) * 8 / (2.0 - again - 0.2) > 15e6                # as fast as before


def test_short_wall():
    """A few lost slots do not end a connection."""
    channel = DeviceChannel([0, 40.0], k_db=10.0)
    channel.block(0, 1, 0.5, 0.505, 80.0)
    r, link = pair([Download(user=0, peer=1, size=1e8)], 0.8, channel)
    assert link.state == "connected" and link.summary()["connections"] == 1
    assert link.stats[1]["unanswered"] > 5 and r.apps["download"].summary()["retransmissions"] == 0


# --------------------------------------------------------------- with others, and errors
def test_a_shared_connection():
    """The second device can pass packets on to the Internet."""
    def ping(internet):
        r, _ = pair([Ping(user=0, peer=1, start=0.1, internet=internet)], 1.0, steady(80))
        return r.apps["ping"].summary()["min_ms"]
    near, far = ping(None), ping(Internet(1000.0))
    assert near < 8 and far - near == pytest.approx(2e3 * Internet(1000.0).delay, abs=4.0)


def test_two_pairs_and_cars():
    """Links next to each other, and next to messages for everybody."""
    channel = DeviceChannel([0, 40.0, 60.0, 90.0], k_db=10.0)
    r = Sidelink(channel, Messages(size=300, period=0.1, spread=0.1), apps=[
        WebPage(user=0, peer=1), WebPage(name="second", user=2, peer=3)],
        pool=ResourcePool(psfch_period=1, periods_ms=(0, 2, 5, 10, 20, 50, 100))).run(1.5)
    assert len(r.links) == 2 and all(x.state == "connected" for x in r.links)
    assert all(a.summary()["pages"] >= 1 for a in r.apps.values()) and list(r.apps) == ["web", "second"]
    assert r.ratio() > 0.95 and len(r.born) > 20


def test_the_narrowest_channel():
    """One sub-channel of 10 resource blocks: with the lowest MCS a block has
    7 bytes, less than the headers, so the devices begin with a higher one."""
    pool = ResourcePool(scs_khz=30, subchannels=1, subchannel_prb=10, psfch_period=1)
    assert pool.block_bytes(0, 1) == 7
    r, link = pair([Ping(user=0, peer=1, interval=0.02)], 0.3, pool=pool)
    assert link.state == "connected" and link.setup < 0.03
    assert link.trace[0][0][3] >= 24 and link.trace[1][0][3] >= 24     # bytes of the first blocks
    assert np.isfinite(r.apps["ping"].rtt[1:-1]).all()


def test_what_is_refused():
    with pytest.raises(ValueError, match="peer must be another device"):
        Sidelink(steady(80), apps=[Ping(user=0)])
    with pytest.raises(ValueError, match="peer must be another device"):
        Sidelink(steady(80), apps=[Ping(user=0, peer=2)])
    with pytest.raises(ValueError, match="feedback channel"):
        Sidelink(steady(80), apps=[Ping(user=0, peer=1)], pool=ResourcePool())
    with pytest.raises(ValueError, match="direct link"):
        ProtocolBench(apps=[Ping(user=0, peer=0)], duration=0.1).run()
    for wrong in (dict(t400=0.5), dict(lost_after=5), dict(attempts=0), dict(parallel=17), dict(report_within=2)):
        with pytest.raises(ValueError):
            PeerConfig(**wrong)


def test_limits_of_the_settings():
    """MCS and sub-channels stay within the settings, and a device never
    takes more than its share of the slots."""
    how = PeerConfig(share=0.5, settings=TxSettings(mcs=(3, 12), subchannels=(1, 3)))
    r, link = pair([Download(user=0, peer=1, size=1e8)], 1.0, steady(80), peers=how, log=True)
    mine = [x for x in r.log if x.device == 1]
    assert max(x.sci1.mcs for x in mine) == 12 and {x.sci1.length for x in mine} <= {1, 2, 3}
    slots = np.zeros(r.sim.slot)
    slots[[x.slot for x in mine]] = 1
    assert 0.4 < slots[400:].mean() <= 0.52


def test_cars_on_a_highway():
    """Two cars in the middle of traffic hold a call."""
    channel = HighwayChannel(seed=1)
    d = channel.distance[20].copy()
    d[20] = np.inf
    r = Sidelink(channel, Messages(size=300), apps=[Call(user=20, peer=int(np.argmin(d)))], seed=1).run(1.2)
    link = r.links[0]
    assert link.state == "connected" and link.stats[20]["lost"] <= 2
    assert r.apps["call"].counts["UL"]["arrived"] > 10 and r.prr_at(310) > 0.9


@pytest.mark.skipif(shutil.which("tshark") is None, reason="needs tshark")
def test_wireshark_reads_the_same_messages():
    tool = Path(__file__).parents[1] / "tools" / "check_pc5_wireshark.py"
    assert subprocess.run([sys.executable, str(tool)], capture_output=True, timeout=100).returncode == 0
