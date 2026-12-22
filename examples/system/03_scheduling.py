"""Propagon System, module 3: scheduling and link adaptation.

* Shows the NR link abstraction: MCS thresholds of TS 38.214 MCS table 1 with
  the default MIESM placeholder, and the transport block sizes.
* Runs a 7-site (21-cell) network with wrap-around, BS antenna configuration
  1 (4 ports), 4 users per cell, in the downlink with proportional-fair and
  round-robin scheduling, and in the uplink with TS 38.213 power control.
* Runs the same network with FTP model 3 and XR traffic.
"""
import numpy as np

from propagon.system import (FTPModel3, MIESMAbstraction, Network, SystemSimulation, XRTraffic, config1_bs_array,
                             link_budget)

# 1. The NR link abstraction: MCS thresholds and transport block sizes
ab = MIESMAbstraction()
thr = ab.thresholds_db(n_prb=10)
for i in (0, 9, 16, 28):
    m = ab.mcs[i]
    print(f"MCS {i:2d}: Q_m {m.qm}, R {m.rate:.3f}, TBS over 10 PRB {ab.tbs(i, 10):5d} bits, "
          f"10 % BLER at {thr[i]:5.1f} dB")

# 2. A 7-site, 21-cell network with wrap-around and 4 users per cell
net = Network.hexagonal(isd=500, n_rings=1, wrap_around=True, fc=3.5e9, power_dbm=46.0)
arr = config1_bs_array(3.5e9)
for c in net.cells:
    c.antenna = arr
ues = net.drop_ues(per_cell=4, seed=1)
lb = link_budget(net, ues, seed=1)


# 3. A helper that prints the results of a run
print(f"{np.sum(np.bincount(lb.serving, minlength=net.n_cells) == 0)} of {net.n_cells} cells serve no user "
      "(users attach to the strongest cell); they stay idle")


def show(label, r):
    s = r.summary()
    line = (f"{label:28s} cell {s['cell_throughput_mbps']:5.1f} Mbps, initial BLER {s['initial_bler']:.3f}, "
            f"mean MCS {s['mean_mcs']:4.1f}, RBGs used {100 * s['rbg_use']:.0f} %")
    if r.packets is None:                       # full buffer: user throughput percentiles
        u = s["user_throughput_mbps"]
        line += f", user 5 %/50 % {u['p5']:.2f}/{u['p50']:.2f} Mbps"
    print(line)
    return r


# 4. Downlink and uplink, proportional fair and round robin, full buffer and FTP traffic
show("DL full buffer, PF", SystemSimulation(lb, n_slots=200, seed=2).run())
show("DL full buffer, round robin", SystemSimulation(lb, n_slots=200, seed=2, scheduler="rr").run())
show("UL full buffer, PF", SystemSimulation(lb, n_slots=200, seed=2, direction="UL").run())
r = show("DL FTP 3 (2 files/s/user)", SystemSimulation(lb, n_slots=600, seed=3, traffic=FTPModel3(rate=2.0)).run())
pk = r.packets
done = np.isfinite(pk["done"])
print(f"  files done {done.sum()} of {len(done)} (the rest arrived near the end of the 300 ms run), "
      f"median transfer time {1e3 * np.median((pk['done'] - pk['t'])[done]):.1f} ms")
r = show("DL XR cloud gaming 8 Mbps", SystemSimulation(lb, n_slots=600, seed=4, traffic=XRTraffic("CG", 8)).run())
pk = r.packets
d = pk["done"] - pk["t"]
print(f"  packets within the 15 ms budget: {100 * np.mean(d <= pk['pdb']):.1f} % "
      f"(4 users x 8 Mbps on 18 MHz is a heavy load)")
