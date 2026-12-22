"""Repeat a study of 3GPP on phones with two base stations: how fast a file
arrives, and how long PDCP should wait for packets that are out of order.

    python3 tools/check_dual_connectivity.py [result.json]

R2-133603 (the same figure as 8.1.1.11-3 of TR 36.842) simulated TCP, PDCP,
RLC and MAC for files of 1 and 8 Mbyte over two radio links with 10 Mbit/s
each and 30 ms between the base stations (100 Mbit/s, no loss). 30 % of the
first transmissions fail and 9 in 10,000 blocks after the last one. PDCP
splits the bearer (architecture 3C there), its reordering timer varies. The
reference values are read from Figure 2 of the document. It says nothing
about TCP; here it is Reno with the first window of RFC 3390, as was usual in
2013.
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from propagon.stack import (BearerPath, Download, DualConnectivity, Internet, ProtocolBench, TcpConfig,  # noqa: E402
                            XnLink)

TIMERS_MS = (68, 81, 119, 139, 160, 220)
# Mbit/s by file size in Mbyte: with one base station, and with two for every reordering timer
REFERENCE = {1: (6.7, (2.3, 2.55, 8.05, 8.25, 8.25, 8.25)), 8: (7.1, (4.4, 5.05, 12.3, 13.1, 13.2, 13.2))}
SEEDS = 2


def bit_rate(megabytes: int, timer_ms: float | None, seed: int = 1) -> float:
    """Mbit/s of one download, from the request to the last byte.
    ``timer_ms``: the reordering timer, or None: only one base station."""
    size, duration = 1_000_000 * megabytes, 2.0 + 1.2 * megabytes
    # HARQ: 0.3 for the first of four transmissions, 9e-4 after the last
    radio = dict(duration=duration, pattern="FDD", scs_khz=15, rbgs=10, dl_bits=1000.0, ul_bits=1000.0, bler=0.3,
                 retx_gain=9 ** (1 / 6), harq_max_tx=4, scheduler="rr")
    first = ProtocolBench(apps=[Download(size=size, tcp=TcpConfig("reno", initial_window=3))], seed=seed,
                          internet=Internet(0, core_delay=0.005), **radio)
    if timer_ms is None:
        r = first.run()
    else:
        r = DualConnectivity(first, ProtocolBench(seed=seed + 50, **radio), BearerPath(t_reordering=1e-3 * timer_ms),
                             XnLink(0.030, rate=100e6)).run()
    done = r.apps["download"].finished
    return math.nan if done is None else 8e-6 * size / done


def main(out: str | None = None) -> int:
    jobs = [(m, t, 1 + s) for m in REFERENCE for t in (None, *TIMERS_MS) for s in range(SEEDS)]
    with ProcessPoolExecutor() as pool:
        got = np.array(list(pool.map(bit_rate, *zip(*jobs)))).reshape(len(REFERENCE), -1, SEEDS).mean(2)
    res, ok = {}, True
    for row, (m, (alone, both)) in zip(got, REFERENCE.items()):
        res[f"{m} MB"] = dict(one_base_station=[round(float(row[0]), 2), alone],
                              two={f"{t} ms": [round(float(x), 2), y] for t, x, y in zip(TIMERS_MS, row[1:], both)})
        ok &= abs(row[0] / alone - 1) < 0.06
    print(json.dumps(res, indent=1))                                  # every pair: Propagon, 3GPP
    ok &= abs(got[1][-1] / 13.2 - 1) < 0.03                           # the large file with a timer that is long enough
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return int(not ok)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
