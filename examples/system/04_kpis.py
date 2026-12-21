"""Propagon System, module 4: KPIs.

* Full buffer: average and 5th percentile user spectral efficiency (Report
  ITU-R M.2410-0 / M.2412-0) over two user drops of a 7-site network.
* FTP model 3 at several loads: user perceived throughput, resource
  utilization and (harmonic-mean) normalized cell throughput (TR 36.814).
* XR cloud gaming (8 and 30 Mbps) on 100 MHz: share of satisfied UEs against
  the number of UEs per cell and the XR capacity (TR 38.838 Clause 7.2), with
  nested drops (run_loads).
"""
import numpy as np

from propagon.system import (FTPModel3, Network, XRTraffic, config1_bs_array, kpis, run_drops, run_loads,
                             xr_capacity)


# 1. The network: 7 sites with wrap-around, 4 users per cell
def network(bandwidth=20e6):
    net = Network.hexagonal(isd=500, n_rings=1, wrap_around=True, fc=3.5e9, bandwidth=bandwidth,
                            power_dbm=46.0 + 10 * np.log10(bandwidth / 20e6))
    arr = config1_bs_array(3.5e9)
    for c in net.cells:
        c.antenna = arr
    return net


# 2. Full-buffer KPIs over two drops
net = network()
fb = kpis(run_drops(net, n_drops=2, per_cell=4, seed=1, n_slots=200))
print("Full buffer, downlink, proportional fair\n" + fb.table())
c = fb.compare_imt2020("DenseUrban-eMBB")
print(f"IMT-2020 Dense Urban requirement (M.2410-0, for its own test setup with massive MIMO): "
      f"SE_avg {c['se_avg']['value']} vs {c['se_avg']['requirement']}, "
      f"5 % user SE {c['se_user_p5']['value']} vs {c['se_user_p5']['requirement']} bit/s/Hz\n")

# 3. FTP model 3 at three loads: resource use, user throughput and delays
print("FTP model 3 (0.5 MB files), 4 users per cell, 0.5 s per load")
print(" files/s/user  RU     served Mbps/cell  UPT 5 % / 50 % (Mbps)  NCT   HM-NCT  files done/total")
for rate in (0.5, 1.0, 2.0):
    k = kpis(run_drops(net, n_drops=1, per_cell=4, seed=1, n_slots=1000, traffic=FTPModel3(rate=rate)),
             full_buffer=fb)
    s = k.summary()
    print(f" {rate:11.1f}  {s['resource_utilization']:.3f}  {s['cell_throughput_mbps']:16.2f}  "
          f"{s['upt_mbps']['p5']:9.2f} / {s['upt_mbps']['p50']:6.2f}       {s['nct']:.3f} {s['hm_nct']:.3f}   "
          f"{s['files']['completed']}/{s['files']['total']}")

# 4. XR capacity on 100 MHz
wide = network(100e6)
for app, rate, loads in (("CG", 8, [8, 16, 24]), ("CG", 30, [2, 4, 6])):
    tr = XRTraffic(app, rate)
    print(f"\n{tr.name}, 100 MHz, PDB {tr.pdb_ms:g} ms, satisfied = more than 99 % of packets in time "
          "(nested drops: every load keeps the users of the lighter ones)")
    res = run_loads(wide, loads, n_drops=1, seed=2, n_slots=300, traffic=tr)
    sat = []
    for n in loads:
        k = kpis(res[n])
        sat.append(k.satisfied_ues)
        print(f"  {n:2d} UEs per cell: {100 * k.satisfied_ues:5.1f} % satisfied, "
              f"{100 * k.files['within_pdb']:.2f} % of packets within the PDB, RU {k.resource_utilization:.2f}")
    print(f"  capacity (at least 90 % satisfied): {xr_capacity(loads, sat):.1f} UEs per cell")
