"""Propagon's receivers against the one in OpenAirInterface, on the same signals.

It stands between a gNB and a UE of OpenAirInterface that run with its RF simulator in the test mode of the physical
layer (docs/hil.md shows how to start them) and fades the downlink: one transmit and two receive antennas, TDL-A of
TR 38.901.

    python tools/compare_oai_receivers.py record walk.npz --doppler 10 --snr 8
    python tools/compare_oai_receivers.py compare walk.npz --json docs/hil-receivers.json --name "3 km/h"

``record`` keeps every data slot before and after the channel. ``compare`` decodes them with the receivers of
Propagon. A block was lost in OpenAirInterface when the gNB sent the same bits once more within 80 slots; the bits are
known from the signal before the channel.

    python tools/compare_oai_receivers.py help --doppler 1677 --snr 14 --receiver neural

lets a receiver of Propagon work in front of the UE: what it decodes reaches the UE like over a cable.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from propagon.hil import ChannelEmulator, DataChannel, FadingSource, Listener, NativeReceiver, RfsimBridge
from propagon.link import Carrier, DMRSConfig, SharedChannel, load_receiver

CARRIER = Carrier(n_rb=106, scs_khz=30, nfft=2048)
SLOT = CARRIER.slot_samples(1)
WAIT = 80                                                             # slots within which a repetition comes


def pdsch(index):
    """What the gNB sends in phy-test mode: 50 resource blocks in slots 1 and 11."""
    where = SharedChannel(start_symbol=1, n_symbols=13, n_rb=50, rnti=0x1234, n_id=0,
                          dmrs=DMRSConfig(additional_position=1, cdm_groups_without_data=1))
    return DataChannel(CARRIER, where, index, frequency=3619.2e6, slots=(1, 11))


class Air:
    """The bridge with fading; it sets the noise once it has seen some blocks, then calls ``use(at, x, y)``."""

    def __init__(self, a, use):
        self.channel, self.use, self.a, self.power, self.seen = pdsch(a.mcs), use, a, [], 0
        self.down = ChannelEmulator(FadingSource("A", a.doppler, 2, 1, a.delay_spread * 1e-9, rng=11), CARRIER.sample_rate,
                                    gain_db=a.gain, guard=8, workers=2, rng=1)
        self.bridge = RfsimBridge(self.down, None, gnb=("127.0.0.1", a.gnb), listen=("127.0.0.1", a.port), tap=self.tap)

    def tap(self, way, at, x, y):
        if way != "down" or self.bridge.stats["down"].seconds < 1.0 or x.shape[1] != SLOT:
            return None
        if (at // SLOT) % 20 not in self.channel.slots or not np.mean(np.abs(x) ** 2) > 1e-6:
            return None
        self.seen += 1
        if self.seen <= 20:
            sg = self.channel.grid(at // SLOT)
            self.power.append(np.mean(np.abs(sg.extract(self.channel.demodulate(x, at // SLOT % 20))) ** 2))
            if self.seen == 20:
                self.down.noise_power = np.mean(self.power) * 10 ** ((self.a.gain - self.a.snr) / 10)
        return self.use(at, x, y) if self.seen > 40 else None

    def run(self, done):
        with self.bridge as b:
            end = time.time() + self.a.seconds
            while time.time() < end and not done() and not b.wait(0.2):
                pass


def record(a):
    kept = []
    i16 = lambda z: np.round(np.ascontiguousarray(z).view(np.float32) * 32768).astype(np.int16)  # noqa: E731
    air = Air(a, lambda at, x, y: kept.append((at, i16(x), i16(y))) if len(kept) < a.blocks else None)
    air.run(lambda: len(kept) >= a.blocks)
    if not kept:
        raise SystemExit("no data block came by; do the gNB and the UE run in phy-test mode?")
    np.savez(a.file, at=[k[0] for k in kept], x=[k[1] for k in kept], y=[k[2] for k in kept], mcs=a.mcs,
             doppler=a.doppler, snr=a.snr, gain=a.gain, delay_spread=a.delay_spread)
    print(f"{len(kept)} blocks -> {a.file}")


def _open(file, index):
    global CH, X, Y, SLOTS, NN
    with np.load(file) as z:
        X, Y, SLOTS = z["x"], z["y"], z["at"] // SLOT
    CH, NN = pdsch(index), None


def _float(v):
    return (v.astype(np.float32) / 32768).view(np.complex64)


def _truth(i):
    b = CH.decode(_float(X[i]), SLOTS[i] % 20, max_iter=4)
    return b.ok, b.rv, b.bits.tobytes()


def _ours(job):
    global NN
    i, bits = job
    NN = NN or NativeReceiver(load_receiver(CH.scheme))
    g, out = CH.demodulate(_float(Y[i]), SLOTS[i] % 20), []
    for kw in ({}, {"estimator": "ls"}, {"receiver": NN}):
        b = CH.decode_grid(g, SLOTS[i] % 20, rvs=(0,), **kw)
        out.append(b.ok and b.bits.tobytes() == bits)
    return out


def compare(a):
    with np.load(a.file) as z:
        about = {k: float(z[k]) for k in ("mcs", "doppler", "snr", "gain", "delay_spread")}
        slots = z["at"] // SLOT
    n = len(slots)
    with Pool(a.processes, _open, (a.file, int(about["mcs"]))) as p:
        sent = p.map(_truth, range(n), 4)
        again = {}
        for i, (ok, rv, bits) in enumerate(sent):
            if ok and rv:
                again.setdefault(bits, []).append(slots[i])
        use = [i for i in range(n) if sent[i][0] and sent[i][1] == 0 and slots[i] < slots[-1] - WAIT]
        oai = np.array([any(slots[i] < s <= slots[i] + WAIT for s in again.get(sent[i][2], ())) for i in use])
        ours = ~np.array(p.map(_ours, [(i, sent[i][2]) for i in use], 4))
    lost = {"OpenAirInterface": int(oai.sum()), "Propagon, LMMSE": int(ours[:, 0].sum()),
            "Propagon, least squares": int(ours[:, 1].sum()), "Propagon, trained": int(ours[:, 2].sum())}
    for k, v in lost.items():
        print(f"{k:24s} lost {v:4d} of {len(use)} blocks, {100 * v / len(use):5.1f} %")
    print("lost by OpenAirInterface only:", int((oai & ~ours[:, 0]).sum()), "  by LMMSE only:", int((ours[:, 0] & ~oai).sum()))
    if a.json:
        store(a.json, a.name or Path(a.file).stem, {**about, "note": a.note, "blocks": len(use), "lost": lost})


def help(a):
    receiver = NativeReceiver(load_receiver(pdsch(a.mcs).scheme), threads=2) if a.receiver == "neural" else None
    ear = Listener(pdsch(a.mcs), receiver, help=a.receiver != "none")
    Air(a, ear.hear).run(lambda: ear.first >= a.blocks)
    print(f"{a.receiver} in front of the UE: of {ear.first} blocks Propagon lost {ear.first_errors} at the first attempt, "
          f"the UE {ear.repeated}")
    if a.json:
        store(a.json, a.name or f"help {a.receiver}", {
            "mcs": a.mcs, "doppler": a.doppler, "snr": a.snr, "gain": a.gain, "delay_spread": a.delay_spread, "note": a.note,
            "in_front": a.receiver, "blocks": ear.first, "lost_by_propagon": ear.first_errors, "lost_by_ue": ear.repeated})


def store(file, name, entry):
    file = Path(file)
    d = json.loads(file.read_text()) if file.exists() else {}
    d[name] = {k: v for k, v in entry.items() if v is not None}
    file.write_text(json.dumps(d, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for f in (record, compare, help):
        c = sub.add_parser(f.__name__)
        c.set_defaults(run=f)
        c.add_argument("--json", help="add the result to this file")
        c.add_argument("--name", help="its name there")
        c.add_argument("--note")
        if f is compare:
            c.add_argument("file")
            c.add_argument("--processes", type=int, default=os.cpu_count())
            continue
        if f is record:
            c.add_argument("file")
        else:
            c.add_argument("--receiver", choices=("none", "lmmse", "neural"), default="neural")
        c.add_argument("--doppler", type=float, default=10, help="Hz")
        c.add_argument("--snr", type=float, default=8, help="dB, for one subcarrier and one antenna, on average")
        c.add_argument("--delay-spread", type=float, default=100, help="ns")
        c.add_argument("--gain", type=float, default=-10, help="dB; the UE of OpenAirInterface works best near -10")
        c.add_argument("--mcs", type=int, default=13, help="as given to the gNB with -m")
        c.add_argument("--blocks", type=int, default=500)
        c.add_argument("--seconds", type=float, default=100, help="stop after this time in any case")
        c.add_argument("--gnb", type=int, default=4043, help="port of the gNB")
        c.add_argument("--port", type=int, default=4044, help="port for the UE")
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
