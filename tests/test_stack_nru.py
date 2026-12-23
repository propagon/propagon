"""The user plane protocol between base stations (TS 38.425) and its tunnel
(TS 29.281): frames written by hand after the tables of the standards, every
element there and back, and frames that are cut off."""
import numpy as np
import pytest

from propagon.stack import (Assistance, DeliveryStatus, UserData, decode_nru, encode_nru, gtp_packet, read_gtp)


def test_user_data_as_in_figure_5_5_2_1_1():
    # PDU type 0 and report polling; user data existence; NR-U SN; one octet of padding to 4 n - 2
    assert encode_nru(UserData(0x010203, poll=True, more=True)) == bytes.fromhex("01 04 010203 00")
    f = UserData(5, report_at=0x30001, flush=0x20000, discard=[(0x10, 3), (0x2FFFF, 255)], again=True, beyond=True,
                 assist=True, burst=70_000, pause=0.0123)
    # discard blocks, flush | BSSI, TTNBI, out of sequence, report delivered, assistance, retransmission
    want = ("06 7b 000005" "020000" "02 000010 03 02ffff ff" "030001" "011170" "007b" "00")
    assert encode_nru(f) == bytes.fromhex(want)
    assert decode_nru(bytes.fromhex(want)) == f


def test_delivery_status_as_in_figure_5_5_2_2_1():
    # the smallest report: the desired buffer size alone
    assert encode_nru(DeliveryStatus(100_000)) == bytes.fromhex("10 00 000186a0")
    f = DeliveryStatus(1, 2, delivered=3, sent=4, lost=[(5, 6)], beyond=[(7, 8), (9, 10)], cause=1, delivered_again=11,
                       sent_again=12, polled=13, held=0.014, final=True)
    want = ("1f 7f 00000001 00000002" "01 000005 000006" "000003 000004 01 00000b 00000c"
            "02 000007 000008 000009 00000a" "00000d 0000000e" "0000")
    data = encode_nru(f)
    assert data.hex() == want.replace(" ", "")[:len(data.hex())] and len(data) % 4 == 2
    assert decode_nru(data) == f


def test_assistance_information_as_in_figure_5_5_2_3_1():
    assert encode_nru(Assistance(duplicate=True)) == bytes.fromhex("28 01")
    f = Assistance(False, [(1, b"\x0c"), (4, b"\x55")], 0.003, 0.004, 0.25, 1.0, True, 5e6, 6e6)
    want = "2f 7e 02 01 01 0c 04 01 55 00000003 00000004 09c4 2710 00001388 00001770"
    data = encode_nru(f)
    assert data.startswith(bytes.fromhex(want)) and len(data) % 4 == 2
    assert decode_nru(data) == f


def random_frame(rng, kind):
    def u(bits):
        return int(rng.integers(1 << bits))

    def maybe(f):
        return f() if rng.random() < 0.5 else None

    def flag():
        return bool(rng.random() < 0.5)

    def rows(a, b):
        return [(u(a), u(b)) for _ in range(u(2))]
    if kind == 0:
        return UserData(u(24), flag(), maybe(lambda: u(18)), maybe(lambda: u(18)), rows(18, 8), flag(), flag(), flag(),
                        flag(), maybe(lambda: u(24)), maybe(lambda: u(16) / 1e4))
    if kind == 1:
        return DeliveryStatus(u(32), maybe(lambda: u(32)), maybe(lambda: u(18)), maybe(lambda: u(18)), rows(24, 24),
                              rows(18, 18), maybe(lambda: u(8)), maybe(lambda: u(18)), maybe(lambda: u(18)),
                              maybe(lambda: u(24)), maybe(lambda: u(32) / 1e3), flag())
    return Assistance(maybe(flag), [(u(8), rng.bytes(u(3))) for _ in range(u(2))], maybe(lambda: u(32) / 1e3),
                      maybe(lambda: u(32) / 1e3), maybe(lambda: int(rng.integers(10001)) / 1e4),
                      maybe(lambda: int(rng.integers(10001)) / 1e4), maybe(flag), maybe(lambda: 1e3 * u(31)),
                      maybe(lambda: 1e3 * u(31)))


def test_every_element_there_and_back():
    rng = np.random.default_rng(1)
    for i in range(1500):
        f = random_frame(rng, i % 3)
        data = rng.bytes(int(rng.integers(0, 60)))
        tunnel = int(rng.integers(1 << 32))
        assert len(encode_nru(f)) % 4 == 2
        assert read_gtp(gtp_packet(tunnel, data, f)) == (tunnel, data, f)


def test_the_tunnel_header():
    # version 1, GTP, no optional field; G-PDU, length without the first eight octets, TEID
    assert gtp_packet(0x01020304, b"abc") == bytes.fromhex("30 ff 0003 01020304") + b"abc"
    # with an extension: E flag, sequence and N-PDU number unused, type 0x84, its length in units of four octets
    p = gtp_packet(7, b"abc", UserData(1))
    assert p == bytes.fromhex("34 ff 000f 00000007 0000 00 84" "02 00 00 000001 00 00") + b"abc"
    # a sequence number and an extension of another kind (UDP port, 0x40) in front are passed over
    q = bytes.fromhex("36 ff 0013 00000007 1234 00 40" "01 0868 84" "02 00 00 000001 00 00") + b"abc"
    assert read_gtp(q) == read_gtp(p) == (7, b"abc", UserData(1))


def test_what_is_not_a_frame():
    data = encode_nru(DeliveryStatus(1, 2, 3, 4, [(5, 6)], [(7, 8)], 1, 9, 10, 11, 0.012))
    for n in range(2, 38):
        with pytest.raises(ValueError, match="too early"):
            decode_nru(data[:n])
    with pytest.raises(ValueError, match="type 3"):
        decode_nru(bytes([0x30, 0, 0, 0, 0, 0]))
    with pytest.raises(ValueError, match="255 entries"):
        encode_nru(DeliveryStatus(1, lost=[(1, 1)] * 256))
    with pytest.raises(ValueError, match="G-PDU"):
        read_gtp(bytes.fromhex("30 01 0000 00000000"))                 # an echo request
    p = gtp_packet(7, b"", UserData(1))
    with pytest.raises(ValueError, match="cut off"):
        read_gtp(p[:-3])
    # elements of a later release, behind the flags that say so, are passed over
    later = bytes.fromhex("00 80 000005" "01 000009" "00")
    assert decode_nru(later) == UserData(5)
