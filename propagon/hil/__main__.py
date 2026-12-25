"""Hardware in the loop from the command line: ``python -m propagon.hil``."""
from __future__ import annotations

import argparse
import sys
import time


def _pair(s):
    a, b = s.lower().split("x")
    return int(a), int(b)


def _emulator(a, seed):
    from .emulator import ChannelEmulator, FadingSource
    if a.channel == "cable":
        return None
    n_tx, n_rx = a.antennas if seed == 1 else a.uplink or (1, a.antennas[0])
    noise = 0.0 if a.snr is None else 10 ** ((a.level - a.snr) / 10)
    return ChannelEmulator(FadingSource(a.channel, a.doppler, n_rx, n_tx, a.delay_spread * 1e-9, rng=seed),
                           a.rate * 1e6, noise_power=noise, workers=a.workers, rng=seed)


def bridge(a):
    """Stand between the gNB and the UE until one of them stops."""
    from .stacks import RfsimBridge, ZmqBridge
    down, up = _emulator(a, 1), _emulator(a, 2)
    if a.radio == "rfsim":
        b = RfsimBridge(down, up, gnb=(a.gnb, 4043), listen=("0.0.0.0" if a.public else "127.0.0.1", a.port),
                        sample_rate=a.rate * 1e6)
        print(f"waiting for the UE at port {a.port}; the gNB is at {a.gnb}:4043")
    else:
        far = a.gnb not in ("127.0.0.1", "localhost")                 # then the gNB has to reach this computer
        b = ZmqBridge(down, up, gnb_tx=f"tcp://{a.gnb}:2000", ue_rx=f"tcp://{'*' if a.public else '127.0.0.1'}:2100",
                      ue_tx="tcp://localhost:2001",
                      gnb_rx=f"tcp://{'*' if a.public or far else '127.0.0.1'}:2101", sample_rate=a.rate * 1e6, timeout=3600)
        print("gNB: tx_port 2000, rx_port 2101; UE: tx_port 2001, rx_port 2100")
    end = time.time() + a.seconds if a.seconds else None
    try:
        with b:
            while not b.wait(5.0 if end is None else max(min(5.0, end - time.time()), 0.0)) and (
                    end is None or time.time() < end):
                s = b.stats
                print(f"down {s['down'].seconds:.2f} s, {s['down'].power_out:.1f} dBFS; "
                      f"up {s['up'].seconds:.2f} s, {s['up'].power_out:.1f} dBFS", flush=True)
    except KeyboardInterrupt:
        pass


def chamber(a):
    """Check the probe signals of a chamber against TS 38.151."""
    from .chamber import Chamber
    results = Chamber(a.model, a.frequency * 1e6, a.probes, rng=a.seed).check(a.snapshots)
    for r in results:
        print(r)
    return 0 if all(r.passed for r in results) else 1


def quality(a):
    """Measure the quality of a recorded test model or reference channel."""
    from .files import load_iq
    from .testmodels import measure
    w = _waveform(a)
    r = load_iq(a.file, sample_rate=w.sample_rate)
    if r.sample_rate and abs(r.sample_rate - w.sample_rate) > 1:
        sys.exit(f"the recording has {r.sample_rate / 1e6:g} MS/s, the waveform {w.sample_rate / 1e6:g}")
    q = measure(r.samples[0], w, loop=True, smoothing=a.smoothing)
    print(q)
    return 0 if q.passed is not False else 1


def radios(a):
    """List the radios that SoapySDR finds."""
    from .radio import find_radios
    try:
        found = find_radios()
    except ImportError as e:
        sys.exit(str(e))
    for d in found:
        print(", ".join(f"{k}={v}" for k, v in d.items()))
    if not found:
        print("no radio found")


def speed(a):
    """How fast this computer emulates channels."""
    from .loop import speed_test
    for (t, r), v in speed_test(a.rate * 1e6, a.antennas, workers=a.workers).items():
        print(f"{t} x {r} antennas at {a.rate:g} MS/s: {v:.2f} times real time" + ("" if v > 1 else ", too slow"))


def _waveform(a):
    from .testmodels import reference_channel, test_model, test_models
    if a.name in test_models():
        kw = {} if a.scs is None else {"scs_khz": a.scs}
        return test_model(a.name, a.bandwidth or 20, duplex=a.duplex, cell_id=a.cell, **kw)
    return reference_channel(a.name, a.bandwidth, duplex=a.duplex, cell_id=a.cell)


def waveform(a):
    """Write a test model or reference channel as a playback file."""
    if a.name == "list":
        from .testmodels import reference_channels, test_models
        print(*test_models(), *reference_channels(), sep="\n")
        return
    w = _waveform(a)
    w.save(a.file)
    print(f"{a.name}: {w.duration * 1e3:g} ms at {w.sample_rate / 1e6:g} MS/s -> {a.file}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m propagon.hil", description=__doc__.split(":")[0] + ".")
    sub = p.add_subparsers(dest="command", required=True)

    def command(f):
        c = sub.add_parser(f.__name__, help=f.__doc__, description=f.__doc__)
        c.set_defaults(run=f)
        return c

    c = command(bridge)
    c.add_argument("radio", choices=("rfsim", "zmq"), help="rfsim: OpenAirInterface; zmq: srsRAN, OpenAirInterface")
    c.add_argument("--channel", default="A", choices=("cable", *"ABCDE"), help="TDL profile of TR 38.901")
    c.add_argument("--delay-spread", type=float, default=100, metavar="NS")
    c.add_argument("--doppler", type=float, default=10, metavar="HZ")
    c.add_argument("--snr", type=float, metavar="DB", help="over the whole sample rate, for a signal at --level")
    c.add_argument("--level", type=float, default=-20, metavar="DBFS", help="power of the signal, see the output")
    c.add_argument("--antennas", type=_pair, default=(1, 1), metavar="TXxRX", help="downlink: of the gNB and the UE")
    c.add_argument("--uplink", type=_pair, metavar="TXxRX", help="of the UE and the gNB; without it 1 and as many as "
                   "the gNB transmits with")
    c.add_argument("--rate", type=float, default=61.44, metavar="MSPS", help="as the stack prints it")
    c.add_argument("--gnb", default="127.0.0.1", metavar="HOST")
    c.add_argument("--port", type=int, default=4044, help="where the UE connects (rfsim)")
    c.add_argument("--public", action="store_true", help="let a UE on another computer connect")
    c.add_argument("--seconds", type=float, help="stop after this time")
    c.add_argument("--workers", type=int, default=1, help="threads")
    c = command(chamber)
    c.add_argument("model", choices=("UMi", "UMa"))
    c.add_argument("frequency", type=float, help="MHz")
    c.add_argument("--probes", type=int, default=16)
    c.add_argument("--snapshots", type=int, default=0, help="measure the fading at so many places")
    c.add_argument("--seed", type=int, default=0)
    c = command(speed)
    c.add_argument("--rate", type=float, default=30.72, metavar="MSPS")
    c.add_argument("--antennas", type=_pair, nargs="+", default=[(1, 1), (2, 2), (4, 4)], metavar="TXxRX")
    c.add_argument("--workers", type=int, default=1, help="threads")
    command(radios)
    for f in (waveform, quality):
        c = command(f)
        c.add_argument("name", help="such as NR-FR1-TM3.1 or G-FR1-A1-5" + ("; list shows all" if f is waveform else ""))
        c.add_argument("file", nargs="?" if f is waveform else None, help="see propagon.hil.files for the formats")
        c.add_argument("--bandwidth", type=float, metavar="MHZ")
        c.add_argument("--scs", type=float, metavar="KHZ")
        c.add_argument("--duplex", default="TDD", choices=("TDD", "FDD"))
        c.add_argument("--cell", type=int, default=1, help="cell ID")
    c.add_argument("--smoothing", type=int, default=19, help="1 when there were echoes on the way")
    a = p.parse_args(argv)
    if a.command == "waveform" and a.name != "list" and not a.file:
        p.error("waveform needs a file")
    return a.run(a) or 0


if __name__ == "__main__":
    sys.exit(main())
