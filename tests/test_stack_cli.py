"""The command ``propagon emulate``."""
import os
import sys

import pytest

from propagon.config import main
from propagon.stack import PacketFilter, ProtocolBench
from propagon.stack.cli import bench_for, read_filter

linux = pytest.mark.skipif(not (sys.platform == "linux" and os.path.exists("/dev/net/tun") and os.geteuid() == 0),
                           reason="needs Linux with TUN devices")


@pytest.mark.parametrize("text, want", [
    ("1,udp,5004", (1, "udp", (5004, 5004))), ("2,tcp,8000-8010", (2, "tcp", (8000, 8010))),
    ("5,icmp", (5, "icmp", None)), ("7", (7, None, None))])
def test_filters_from_text(text, want):
    f = read_filter(text)
    assert isinstance(f, PacketFilter)
    a = PacketFilter(*want)
    assert f == a


@pytest.mark.parametrize("down, up", [(10.0, 5.0), (80.0, 20.0)])
def test_the_cell_has_the_rate_it_should(down, up):
    b = bench_for(down, up, errors=0.0, seconds=1.0)
    assert isinstance(b, ProtocolBench) and b.duration == 1.0
    slots = {"DL": b.pat.count("D") + b.pat.count("S") * b.special[0] / 14, "UL": b.pat.count("U")}
    for d, bits, want in (("DL", b.dl_bits, down), ("UL", b.ul_bits, up)):
        rate = float(max(bits)) if hasattr(bits, "__len__") else float(bits)
        assert rate * b.rbgs * slots[d] / (len(b.pat) * b.slot_s) == pytest.approx(want * 1e6)
    with pytest.raises(ValueError, match="too low"):
        bench_for(0.001, 5.0)


def _code(*argv):
    try:
        return main(list(argv)) or 0
    except SystemExit as e:
        return e.code or 0


def test_it_wants_exactly_one_program(capsys):
    assert _code("emulate") == 2 and "--proxy" in capsys.readouterr().err
    assert _code("emulate", "--proxy", "1080", "--phone", "true") == 2


@linux
def test_programs_and_capture(tmp_path, capsys):
    pcap, radio = tmp_path / "phone.pcap", tmp_path / "radio.py"
    radio.write_text("from propagon.stack import ProtocolBench\nradio = ProtocolBench(duration=20.0)\n")
    talk = "import socket; s = socket.socket(2, 2); s.settimeout(5); s.sendto(b'hello', ('10.45.0.1', 7)); " \
           "raise SystemExit(0 if s.recv(9) == b'hello' else 1)"
    echo = "import socket; s = socket.socket(2, 2); s.bind(('', 7)); s.sendto(*s.recvfrom(9))"
    code = _code("emulate", "--radio", str(radio), "--server", f'{sys.executable} -c "{echo}"',
                 "--phone", f'{sys.executable} -c "{talk}"', "--pcap", str(pcap))
    err = capsys.readouterr().err
    assert code == 0 and "2 packets in" in err and "to phone 0: 1 of 1 packets" in err
    assert pcap.stat().st_size > 24
    assert _code("emulate", "--phone", "false", "--seconds", "5") == 1
