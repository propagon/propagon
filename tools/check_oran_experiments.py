"""Repeat two published experiments with O-RAN controllers on test beds.

    python3 tools/check_oran_experiments.py [result.json]

1. "Dynamic SLA control" on the Colosseum channel emulator with
   OpenAirInterface (arXiv 2309.07508, Fig. 4 and 5). Three phones download
   over TCP and have been promised 15, 10 and 5 Mbit/s, more than their cell
   with 65 resource blocks can carry. Every 100 ms an xApp shares out the
   blocks: "soft" makes the total shortfall small, "strict" serves as many
   phones as possible in full; without it the scheduler is proportionally
   fair. The published numbers are the bars of Fig. 5: throughput below the
   promise, averaged over the time in which a phone downloads. What a block
   carries for each phone is not in the paper. Here it follows from the run
   without xApp, where every phone gets a third of the blocks (Fig. 4c, 7.85,
   6.88 and 6.67 Mbit/s while all three are active); the other runs are
   predictions. Starts and ends of the downloads are those of Fig. 4.

2. ORANSlice on the test beds Arena and X5G (arXiv 2410.12978, Fig. 3). Every
   10 s an xApp gives the slice with the lower throughput of the last 5 s a
   maximum of 90 % of the resource blocks and the other one 10 %. The
   published numbers are the levels of the curves, without the first 2.5 s
   and the last second of every step.

The curves and bars were read from the vector graphics of the papers. About
1.5 minutes on 4 cores.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from propagon.oran import Label, Monitor, Ric, SliceAssurance, XApp  # noqa: E402
from propagon.stack import Download, ProtocolBench, RrmPolicyRatio, Slice  # noqa: E402

VOLUME, BLOCKS = "DRB.MacSduTransmittedVolumeDL", "RRU.PrbUsedDl"
S = [Slice(1, i) for i in (1, 2, 3)]

# arXiv 2309.07508: promised rates, rates with a third of 65 blocks (Mbit/s), and per run: (start, end) of the downloads
# (s) and what was missing (Mbit/s), for UE1, UE2 and UE3
PROMISED, FAIR = (15, 10, 5), (7.85, 6.88, 6.67)
COLOSSEUM = {"soft": ([(27.2, 65.8), (16.8, 74.5), (5.5, 79.4)], [0.21, 1.77, 1.59]),
             "strict": ([(22.1, 37.1), (14.0, 37.1), (3.9, 37.1)], [6.49, 0.31, 0.38]),
             "fair": ([(17.1, 58.9), (8.3, 58.9), (2.0, 58.9)], [7.41, 3.15, 0.16])}
# arXiv 2410.12978: resource blocks of the cell -> mean levels of UE1 in steps with 90 % and of UE2 with 90 %, and the
# same with 10 %
ORANSLICE = {106: ([91.5, 92.8], [9.6, 9.5]), 273: ([234.0, 225.8], [26.9, 26.5])}


def promises(rule: str) -> dict:
    """What is missing for every phone (Mbit/s)."""
    when, published = COLOSSEUM[rule]
    bits = [3 * r * 1e6 / 13 * 0.5e-3 / (53 / 70) * 1.11 for r in FAIR]  # 13 groups, 53 of 70 symbols, a tenth fails
    mon = Monitor({VOLUME: [Label(slice=s) for s in S]}, every=0.5)
    xapps = [mon] if rule == "fair" else [mon, SliceAssurance(dict(zip(S, [1e6 * p for p in PROMISED])), rule,
                                                              margin=0.0)]
    ProtocolBench(apps=[Download(user=u, qos=(9, S[u]), start=a, until=b) for u, (a, b) in enumerate(when)], n_users=3,
                  duration=max(b for _, b in when), rbgs=13, rbg_prbs=5, dl_bits=bits, scheduler="pf",
                  ric=Ric(xapps)).run()
    missing, rates = [], []
    together = max(a for a, _ in when) + 3, min(b for _, b in when) - 2
    for s, goal, (a, b) in zip(S, PROMISED, when):
        t, v = mon.series(VOLUME, slice=s)
        rate = v / 0.5 / 1e3
        missing.append(float(np.maximum(goal - rate[(t > a + 0.5) & (t <= b)], 0).mean()))
        rates.append(float(rate[(t > together[0]) & (t <= together[1])].mean()))
    return dict(published=published, propagon=np.round(missing, 2).tolist(), published_total=round(sum(published), 2),
                propagon_total=round(sum(missing), 2), rates_together=np.round(rates, 2).tolist())


class Swap(XApp):
    """The rule of ORANSlice."""

    def start(self):
        self.rate = {s: [] for s in S[:2]}
        self.every(10.0, self.swap)

    def on_node(self, node):
        self.measure({VOLUME: [Label(slice=s) for s in S[:2]]}, 0.5, node.cells[0].pci)
        self.first = self.set_shares(node.cells[0].pci, {S[0]: RrmPolicyRatio(0, 90), S[1]: RrmPolicyRatio(0, 10)})

    def on_report(self, r):
        self.cell = r.cell
        for s, x in self.rate.items():
            x.append(r.get(VOLUME, slice=s) or 0)

    def swap(self):
        slow = min(self.rate, key=lambda s: sum(self.rate[s][-10:]))
        self.set_shares(self.cell, {s: RrmPolicyRatio(0, 90 if s == slow else 10) for s in self.rate})


def swap(blocks: int) -> dict:
    """Resource blocks of the slices, as in Fig. 3."""
    mon, group = Monitor({BLOCKS: [Label(slice=s) for s in S[:2]]}, every=0.5), {106: 2, 273: 7}[blocks]
    ProtocolBench(apps=[Download(user=u, qos=(9, S[u])) for u in (0, 1)], n_users=2, duration=60.0,
                  rbgs=blocks // group, rbg_prbs=group, dl_bits=10000.0 / (blocks // group), scheduler="pf",
                  ric=Ric([mon, Swap()])).run()
    many, few = [], []
    for u, s in enumerate(S[:2]):
        t, v = mon.series(BLOCKS, slice=s)
        level = [v[(t > 10 * k + 2.5) & (t <= 10 * k + 9)].mean() for k in range(6)]
        many.append(round(float(np.mean(level[u::2])), 1))
        few.append(round(float(np.mean(level[1 - u::2])), 1))
    return dict(published_90=ORANSLICE[blocks][0], propagon_90=many, published_10=ORANSLICE[blocks][1], propagon_10=few)


def _run(job):
    f, x = job
    return f(x)


def main(out=None):
    jobs = [(promises, "soft"), (swap, 273), (promises, "fair"), (promises, "strict"), (swap, 106)]
    with Pool(4) as pool:
        got = pool.map(_run, jobs, chunksize=1)
    res = dict(promises={x: r for (f, x), r in zip(jobs, got) if f is promises},
               oranslice={str(x): r for (f, x), r in zip(jobs, got) if f is swap})
    print("Missing throughput (Mbit/s), published / Propagon")
    for rule, r in res["promises"].items():
        print(f"  {rule:7}", *(f"UE{u + 1} {a:5.2f} / {b:5.2f} " for u, (a, b) in
                              enumerate(zip(r["published"], r["propagon"]))),
              f"total {r['published_total']:5.2f} / {r['propagon_total']:5.2f}   while all are active:",
              r["rates_together"])
    print("Resource blocks of a slice, published / Propagon")
    for blocks, r in res["oranslice"].items():
        print(f"  {blocks} blocks: 90 %", r["published_90"], "/", r["propagon_90"], " 10 %", r["published_10"], "/",
              r["propagon_10"])
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
