"""Co-simulation: the parts that go into other simulators, and the command."""
import os
import re
import shutil
import socket
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import numpy as np
import pytest

import propagon
from propagon.config import main
from propagon.cosim import (Client, CoSimulation, StatisticalChannel, wire, write_cpp_client, write_ns3_module,
                            write_omnetpp_project)
from propagon.stack import ProtocolBench
from propagon.stack.ip import udp_packet

HERE = Path(propagon.__file__).parent / "cosim"
CXX = next(filter(None, map(shutil.which, ("c++", "g++", "clang++"))), None)
compiler = pytest.mark.skipif(CXX is None or os.name == "nt", reason="needs a C++ compiler and POSIX sockets")


def build(folder: Path, name: str, code: str | None = None) -> Path:
    client = write_cpp_client(folder)
    if code is not None:
        (client / f"{name}.cc").write_text(textwrap.dedent(code))
    subprocess.run([CXX, "-std=c++17", "-Wall", "-Wextra", "-Wpedantic", "-Werror", f"{name}.cc", "-o", name],
                   cwd=client, check=True)
    return client / name


def example(client: Client, end: float) -> list:
    """What cpp/example.cc does, in Python."""
    out, exchange, number, server, phones = [], 0.0, 0, 0xC6120001, 0x0A2D0002
    todo = [(0.0, "beacon"), (0.001, "send")]

    def send(phone, uplink, now):
        nonlocal exchange, number
        number += 1
        p = (udp_packet(phones + phone, 7, server, 4000, bytes(60), ident=number) if uplink
             else udp_packet(server, 4000, phones + phone, 7, bytes(1000), ident=number))
        client.send(phone, "UL" if uplink else "DL", p, now)
        exchange = client.due(now, exchange)

    now = 0.0
    while now < end:
        todo.sort(key=lambda x: x[0])
        now = min(exchange, todo[0][0], end)
        if now in (exchange, end):
            exchange, events = client.advance(now)
            for e in events:
                out.append(f"{e.time:.9f} {'from' if e.direction == 'UL' else 'to'} phone {e.user}: "
                           f"{1e3 * e.delay:.3f} ms{', lost' if e.what == 'dropped' else ''}")
                if e.direction == "DL" and e.what != "dropped" and now < end:
                    send(e.user, True, now)
            continue
        what = todo.pop(0)[1]
        if what == "send":
            for phone in range(client.n_users):
                send(phone, False, now)
            todo.append((now + 0.005, what))
        else:
            at = (20 + 1.5 * now, 5, 1.5)
            g, delay = client.gains([(0, (0, 0, 10), 1, at)], now)[0]
            n = len(client.rays(0, (0, 0, 10), 1, at, now))
            out.append(f"{now:.9f} beacon: {g:.3f} dB after {1e6 * delay:.3f} us, {n} rays")
            todo.append((now + 0.1, what))
    client.close()
    return out


@compiler
def test_the_example_does_the_same_in_cpp_and_in_python(tmp_path):
    def cosim():
        return CoSimulation(StatisticalChannel("UMi", 3.5e9), ProtocolBench(n_users=2, duration=0.4, bler=0.2, seed=1))
    r = cosim().run([build(tmp_path, "example")])
    assert r.program == "example" and r.time == 0.4
    want = example(Client(exchange=cosim().answer), 0.4)
    assert r.output.splitlines() == want
    assert sum("from phone" in x for x in want) > 130 and sum("beacon" in x for x in want) >= 4


@compiler
def test_the_client_in_cpp(tmp_path):
    """Packets, the memory for channels, the state of the phones, errors."""
    program = build(tmp_path, "program", r"""
        #include "propagon-client.h"
        #include <iomanip>
        #include <iostream>
        using namespace propagon;

        int main()
        {
            Client c("program");
            std::cout << std::setprecision(17) << c.fc << " " << c.step << " " << c.users << " " << c.cells << " "
                      << c.slot << " " << c.flows.at(1) << "\n";
            for (const auto x : udpPacket(0x0A000001, 1000, 0x0A000002, 65535, 333, 65500, 2))
                std::cout << int(x) << " ";
            std::cout << "\n";
            Memory memory(c, [] {
                return std::map<uint32_t, Vec>{{1, {0, 0, 10}}, {2, {30, 0, 1.5}}, {3, {0, 40, 1.5}}};
            });
            // from the second node to the first; then a bit further; then too far
            for (const double x : {30.0, 30.05, 30.2})
            {
                const Link l{2, 1, {x, 0, 1.5}, {0, 0, 10}};
                const auto g = memory.gain(l, 0);
                std::cout << g.db << " " << g.delay << "\n";
                for (const auto& r : memory.rays(l, 0))
                    std::cout << r.a[0][0].real() << " " << r.a[0][0].imag() << " " << r.a[1][0].real() << " "
                              << r.a[1][0].imag() << " " << r.delay << " " << r.dod.x << " " << r.doa.x << " ";
                std::cout << "\n";
            }
            std::cout << memory.gain({3, 1, {0, 40, 1.5}, {0, 0, 10}}, 0).db << " " << memory.gain({2, 2, {}, {}}, 0).db
                      << " " << memory.rays({2, 2, {}, {}}, 0).size() << "\n";
            std::cout << c.state().at(1).cell << "\n";
            try
            {
                c.gains({Link{1, 2, {}, {}}}, 0, 28e9);
            }
            catch (const std::runtime_error& e)
            {
                std::cout << e.what() << "\n";
                return 0;
            }
        }
        """)

    class Known(StatisticalChannel):                                  # one frequency only
        def gains(self, time, fc, links):
            if fc != self.fc:
                raise ValueError("another frequency")
            return super().gains(time, fc, links)

    channel = Known("UMi", 3.5e9, seed=2)
    cosim, asked = CoSimulation(channel, ProtocolBench(n_users=2, duration=0.1), {"data": 9, "voice": 1}), []
    answer = cosim.answer
    cosim.answer = lambda kind, body: (asked.append(kind), answer(kind, body))[1]
    printed = []
    with pytest.raises(ValueError, match="another frequency"):         # Propagon repeats it here
        cosim.run(["sh", "-c", f'"{program}" > "{tmp_path}/out.txt"'])
    printed = (tmp_path / "out.txt").read_text().splitlines()
    assert printed[0].split() == ["3500000000", "0.10000000000000001", "2", "1", "0.00050000000000000001", "voice"]
    assert bytes(map(int, printed[1].split())) == udp_packet(0x0A000001, 1000, 0x0A000002, 65535, bytes(333),
                                                             ident=65500, ecn=2)
    alone = Client(exchange=CoSimulation(StatisticalChannel("UMi", 3.5e9, seed=2)).answer)
    first = None
    for i, x in enumerate((30.0, 30.05, 30.2)):
        g = np.array(printed[2 + 2 * i].split(), float)
        rays = np.array(printed[3 + 2 * i].split(), float).reshape(-1, 7)
        want = alone.rays(1, (0, 0, 10), 2, (x, 0, 1.5))              # the node with the lower number first
        if i != 1:
            assert np.array_equal(g, alone.gains([(1, (0, 0, 10), 2, (x, 0, 1.5))])[0])
            assert np.allclose(rays[:, 0] + 1j * rays[:, 1], want["a"][:, 0, 0], rtol=1e-9, atol=1e-15)
            assert np.allclose(rays[:, 2] + 1j * rays[:, 3], want["a"][:, 1, 0], rtol=1e-9, atol=1e-15)
            assert np.allclose(rays[:, 4:], np.c_[want["delay"], want["dod"][:, 0], want["doa"][:, 0]], rtol=1e-9)
            first = g
        else:
            assert np.array_equal(g, first)                            # not asked again, but the phases turn
            h, ref = (rays[:, 0] + 1j * rays[:, 1]), want["a"][:, 0, 0]
            assert abs(np.vdot(ref, h)) > 0.98 * np.linalg.norm(ref) * np.linalg.norm(h)
            # as the plane waves do
            far = (np.vdot(ref, h) / abs(np.vdot(ref, h))).real
            assert far > 0.95
    assert asked.count(wire.Kind.RAYS) == 2 and asked.count(wire.Kind.GAINS) == 4
    x = printed[8].split()
    assert float(x[0]) == alone.gains([(1, (0, 0, 10), 3, (0, 40, 1.5))])[0, 0] and x[1:] == ["0", "1"]
    assert printed[9] == "-1" and "another frequency" in printed[10]


# -- what is written -------------------------------------------------------------------

def ours(folder: Path):
    files = [f for f in folder.rglob("*") if f.is_file()]
    for f in files:
        if f.name != "LICENSE":
            head = "\n".join(f.read_text().splitlines()[:4])
            assert "JuliaSpace" in head and "SPDX-License-Identifier: MIT" in head, f
    assert (folder / "LICENSE").read_text().startswith("MIT License")
    return {f.relative_to(folder).as_posix() for f in files}


def test_module_for_ns3(tmp_path):
    with pytest.raises(ValueError, match="not the folder of ns-3"):
        write_ns3_module(tmp_path)
    (tmp_path / "contrib").mkdir()
    (tmp_path / "src" / "core").mkdir(parents=True)
    to = write_ns3_module(tmp_path)
    assert to == tmp_path / "contrib" / "propagon"
    files = ours(to)
    built = set(re.findall(r"(?:helper|model)/[\w-]+\.(?:cc|h)", (to / "CMakeLists.txt").read_text()))
    assert built == {f for f in files if f.startswith(("helper/", "model/"))}
    names = set(re.findall(r"propagon-\w+(?=\.cc)", (to / "examples" / "CMakeLists.txt").read_text()))
    names |= set(re.findall(r"NAME (propagon-\w+)", (to / "examples" / "CMakeLists.txt").read_text()))
    assert names == {f[9:-3] for f in files if re.fullmatch(r"examples/.*\.cc", f)}
    assert write_ns3_module(tmp_path) == to                               # once more, after an update


def test_project_for_omnetpp(tmp_path):
    to = write_omnetpp_project(tmp_path)
    files = ours(to)
    assert to == tmp_path / "propagon" and {"Makefile", "run", "src/propagon-client.h"} <= files
    assert os.name == "nt" or os.access(to / "run", os.X_OK)
    code = "".join((to / f).read_text() for f in files if f.endswith(".cc"))
    for f in files:
        if f.endswith(".ned") and f.startswith("src/P"):
            name = Path(f).stem
            assert re.search(rf"^(simple|module) {name}\b", (to / f).read_text(), re.M)
            assert (f"Define_Module({name})" in code) == (f"src/{name}.cc" in files)
        if f.endswith(".ini"):
            net = re.search(r"^network = (\S+)", (to / f).read_text(), re.M).group(1).split(".")[-1]
            assert f"{Path(f).parent.as_posix()}/{net}.ned" in files


def test_all_of_it_is_in_the_package():
    text = (HERE.parents[1] / "pyproject.toml")
    if not text.exists():
        pytest.skip("not a copy of the repository")
    patterns = re.findall(r'"([^"]+)"', re.search(r'"propagon\.cosim" = \[(.*)\]', text.read_text()).group(1))
    packed = {f for p in patterns for f in HERE.glob(p) if f.is_file()}
    assert packed == {f for f in HERE.rglob("*") if f.is_file() and f.suffix not in (".py", ".pyc")}


# -- the command ------------------------------------------------------------------------

def test_the_command_writes(tmp_path, capsys):
    assert main(["cosim"]) == 2 and "ns3" in capsys.readouterr().out
    assert main(["cosim", "ns3", str(tmp_path)]) == 1 and "not the folder of ns-3" in capsys.readouterr().err
    for what, name in (("omnetpp", "Makefile"), ("cpp", "example.cc")):
        assert main(["cosim", what, str(tmp_path / what)]) == 0
        assert (tmp_path / what / "propagon" / name).exists() and "make" in capsys.readouterr().out or what == "cpp"


def test_the_command_runs(tmp_path, capsys):
    setup, program = tmp_path / "setup.py", tmp_path / "other.py"
    setup.write_text("from propagon.cosim import FunctionChannel\nchannel = FunctionChannel(lambda a, b, t, f: -3.5)\n")
    program.write_text("from propagon.cosim import Client\nwith Client(name='other') as c:\n"
                       "    print(c.gains([(0, (0, 0, 0), 1, (1, 0, 0))])[0, 0])\n")
    assert main(["cosim", "run", str(setup), "--", sys.executable, str(program)]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "-3.5" and "other asked Propagon 1 times for path gains" in out.err
    assert main(["cosim", "run", str(setup), "--", sys.executable, "-c", "raise SystemExit(4)"]) == 1
    assert "code 4" in capsys.readouterr().err
    (tmp_path / "empty.py").write_text("x = 1\n")
    assert main(["cosim", "run", str(tmp_path / "empty.py")]) == 1
    assert "neither cosim nor channel nor network" in capsys.readouterr().err


def test_the_command_waits(tmp_path, capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    setup, code = tmp_path / "setup.py", []
    setup.write_text("from propagon.cosim import CoSimulation, FunctionChannel\n"
                     "cosim = CoSimulation(FunctionChannel(lambda a, b, t, f: -1.0))\n")
    t = threading.Thread(target=lambda: code.append(main(["cosim", "run", str(setup), "--port", str(port)])))
    t.start()
    for _ in range(200):
        try:
            c = Client(f"127.0.0.1:{port}")
            break
        except ConnectionRefusedError:
            t.join(0.05)
    assert c.gains([(0, (0, 0, 0), 1, (1, 0, 0))])[0, 0] == -1.0
    c.close()
    t.join(10)
    assert code == [0] and f"PROPAGON_COSIM=127.0.0.1:{port}" in capsys.readouterr().err
