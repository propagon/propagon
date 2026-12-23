"""Repeat simulations of the 3GPP study on V2X (TR 38.885 V16.0.0): cars on a
highway that choose their resources themselves and send to everybody.

    python3 tools/check_sidelink_study.py [result.json]

The study collects one number per company: the average reception ratio of
receivers 300 to 320 m away, on the highway of TR 37.885 with 18 or 20 MHz at
6 GHz. Table B.2.1 describes what each company assumed. Here are the eight
sets of broadcast results in Mode 2 whose assumptions can be set in Propagon;
what the table leaves open (thresholds, sub-channels, emissions) is
Propagon's choice. The TR notes that no system-level calibration was
performed, so the companies differ among themselves, by up to 0.4 for the same
traffic. "MMSE" without a word on interference is read as a receiver that
takes interference for noise; the other reading is run too.

Takes about five minutes on four cores.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from propagon.stack.pc5 import ResourcePool, TxSettings  # noqa: E402
from propagon.stack.sidelink import Messages, Sidelink  # noqa: E402
from propagon.stack.tables import sl_tables  # noqa: E402
from propagon.stack.v2x import HighwayChannel, SidelinkRadio  # noqa: E402

DURATION = 3.5
WIDE = dict(scs_khz=30, subchannels=5, subchannel_prb=10, periods_ms=(0, 50))
NARROW = dict(scs_khz=15, subchannels=10, subchannel_prb=10, periods_ms=(0, 50))
# (source, note, subcarrier spacing): pool, MCS, attempts, antennas of a receiver, receiver, choice of resources
CASES = {
    (5, "7a", 30): (WIDE, (10, 20), 3, (2, 2), "irc", "sensing"),
    (6, "8", 30): (WIDE, (12, 16), 2, (2, 2), "mrc", "sensing"),
    (6, "8", 15): (NARROW, (12, 16), 2, (2, 2), "mrc", "sensing"),
    (7, "9", 15): (NARROW, (13, 14), 1, (2, 2), "mrc", "sensing"),
    (9, "16", 15): (NARROW, (10, 13), 1, (2, 1), "mrc", "sensing"),
    (9, "17", 15): (NARROW, (10, 13), 1, (2, 1), "mrc", "random"),
    (11, "22", 15): (NARROW, (13, 14), 1, (2, 2), "mrc", "sensing"),
    (13, "24", 30): (WIDE, (12, 16), 2, (2, 2), "mrc", "sensing"),
}


def run(job) -> dict:
    key, traffic, receiver = job
    pool, index, attempts, antennas, _, mode = CASES[key]
    if key[:2] == (11, "22") and traffic == "aperiodic":              # note 22: random choice for this traffic
        mode = "random"
    m = (Messages.study("periodic 2", period=0.05, budget=0.05, senders=0.5) if traffic == "periodic"
         else Messages.study("aperiodic 1"))
    r = Sidelink(HighwayChannel(fc=6e9, seed=1), m, ResourcePool(**pool), TxSettings(mcs=index, attempts=attempts),
                 SidelinkRadio(antennas=antennas, receiver=receiver), mode, seed=1).run(DURATION)
    return dict(ratio=r.prr_at(310), busy=float(r.busy.mean()), losses=r.losses(320))


def main(out: str | None = None) -> int:
    study = {(r[2], r[3], r[4]): (r[5], r[6]) for r in sl_tables()["study"] if r[:2] == [2, "broadcast"]}
    jobs = [(k, t, rx) for k, c in CASES.items() for t in ("periodic", "aperiodic")
            for rx in ([c[4]] if c[4] == "irc" else ["mrc", "irc"])]
    with ProcessPoolExecutor() as ex:
        got = dict(zip(jobs, ex.map(run, jobs)))
    res = []
    print("reception ratio at 300 to 320 m\nsource note scs  traffic     study   Propagon  busy   with interference "
          "rejection")
    for (key, traffic, receiver), r in got.items():
        if receiver != CASES[key][4]:
            continue
        ref = study[key][traffic == "aperiodic"]
        other = got.get((key, traffic, "irc"))
        res.append(dict(source=key[0], note=key[1], scs_khz=key[2], traffic=traffic, study=ref,
                        propagon=round(r["ratio"], 4), rejecting=round(other["ratio"], 4), busy=round(r["busy"], 3),
                        losses={k: round(v, 4) for k, v in r["losses"].items()}))
        print(f"{key[0]:6d} {key[1]:>4s} {key[2]:3d}  {traffic:9s} {ref:7.4f} {r['ratio']:9.4f} {r['busy']:7.2f} "
              f"{other['ratio']:9.4f}")
    inside = 0
    for traffic in ("periodic", "aperiodic"):
        all_ = [v[traffic == "aperiodic"] for v in study.values() if v[traffic == "aperiodic"]]
        ours = [r["propagon"] for r in res if r["traffic"] == traffic]
        inside += sum(min(all_) <= x <= 1 for x in ours)
        print(f"{traffic}: the study has {min(all_):.4f} to {max(all_):.4f}, Propagon {min(ours):.4f} to "
              f"{max(ours):.4f}")
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return 0 if inside >= len(res) - 2 else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
