"""Propagon System 3.0.0 (System 3.0, module 4): run a Propagon network in
ns-3.

A TR 38.901 urban macro network (7 sites, 21 sectors, 500 m, 3.5 GHz,
20 MHz, one 3GPP antenna element per sector, 10 outdoor users per sector)
is exported to the ns-3 5G-LENA module (propagon.system.ns3), run there
with full-buffer downlink traffic, and the users' downlink SINR is put next
to Propagon's: without shadow fading and with it.

    python examples/system/16_ns3.py --ns3 /path/to/ns-3        # runs ns-3 (about 15 minutes)
    python examples/system/16_ns3.py                            # only writes the files

ns-3 must be ns-3.49 with 5G-LENA v5.3 in contrib/nr, configured with the
nr module; the example copies the program into its scratch/ folder and
builds it.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np                                             # noqa: E402

from propagon import AntennaArray                              # noqa: E402
from propagon.system import DropRule, Network, link_budget, ns3   # noqa: E402

# Settings: where ns-3 is and where to work
ns3_dir = Path(sys.argv[sys.argv.index("--ns3") + 1]) if "--ns3" in sys.argv else None
work = Path(sys.argv[sys.argv.index("--work") + 1]) if "--work" in sys.argv else Path("ns3-run")
out = Path(__file__).resolve().parents[2] / "docs" / "system-ns3.json"

# 1. The network: TR 38.901 urban macro, 7 sites, 21 sectors, 10 users per sector
rng = np.random.default_rng(1)
net = Network.hexagonal(500.0, n_rings=1, sectors=3, h_bs=25.0, scenario="UMa", fc=3.5e9, bandwidth=20e6,
                        power_dbm=46.0, antenna=AntennaArray(1, 1, "V", "3gpp", fc=3.5e9), downtilt=12.0,
                        wrap_around=False, ue_rule=DropRule(indoor=0.0, in_car=0.0, min_distance=35.0))
ues = net.drop_ues(10, rng=rng)
lb = link_budget(net, ues, seed=1, association="rsrp")
RUNS = {f"{'shadowing' if sh else 'no-shadowing'}-seed{s}": dict(shadowing=sh, seed=s)
        for sh in (False, True) for s in (1, 2)}
for name, kw in RUNS.items():
    ns3.export_network(lb, work / name, sim_time_s=0.3, warmup_s=0.1, dump_pathloss=True, **kw)
print(f"{net.n_cells} cells, {lb.n_ues} users; scenarios in {work}/")
if ns3_dir is None:
    print("no --ns3: files written, nothing run")
    sys.exit(0)

# Build the program in ns-3
ns3.write_program(ns3_dir / "scratch")
subprocess.run(["./ns3", "build", "scratch/propagon-network"], cwd=ns3_dir, check=True)
exe = next((ns3_dir / "build" / "scratch").glob("ns3*-propagon-network-*"))


def run(name):
    d = (work / name).resolve()
    subprocess.run([str(exe), f"--scenario={d / 'scenario.txt'}", f"--output={d / 'results.txt'}"], check=True,
                   cwd=ns3_dir, env=dict(os.environ, LD_LIBRARY_PATH=str(ns3_dir / "build" / "lib")))
    return name


# Run ns-3
with ThreadPoolExecutor(2) as ex:
    for name in ex.map(run, RUNS):
        print("ns-3 done:", name, flush=True)

# Compare the SINR of ns-3 and Propagon and write the report
res = dict(setup=dict(network="TR 38.901 UMa, 7 sites x 3 sectors, ISD 500 m, no wrap-around", fc_hz=3.5e9,
                      bandwidth_hz=20e6, power_dbm=46.0, antenna="one 3GPP element (8 dBi) per sector, 12 deg downtilt",
                      ue="1 isotropic element, outdoor, 1.5 m, 10 per sector", ns3="ns-3.49, 5G-LENA v5.3",
                      sim_time_s=0.3, warmup_s=0.1), cases={})
for sh in (False, True):
    key = "shadowing" if sh else "no-shadowing"
    runs = [ns3.read_results(work / f"{key}-seed{s}" / "results.txt") for s in (1, 2)]
    c = ns3.compare(lb, runs, shadowing=sh, realizations=20)
    # ns-3's shadow fading per link: the spread between the sectors of one site (TR 38.901 draws
    # large-scale parameters per site, so Propagon's is zero) and whether it stays fixed in the run
    pl = [np.loadtxt(work / f"{key}-seed{s}" / "pathloss.txt") for s in (1, 2)]
    pl0 = [np.loadtxt(work / f"{key}-seed{s}" / "pathloss.txt.0") for s in (1, 2)]
    site = np.unique(np.round([cl.position[:2] for cl in net.cells], 1), axis=0, return_inverse=True)[1].ravel()
    spread = np.concatenate([np.ptp(P[:, site == k], axis=1) for P in pl for k in np.unique(site)])
    c["ns3_sector_spread_db"] = dict(median=round(float(np.median(spread)), 2), p90=round(float(np.percentile(spread, 90)), 2))
    c["ns3_shadowing_stable"] = bool(all(np.allclose(a, b) for a, b in zip(pl, pl0)))
    res["cases"][key] = c
    print(f"{key}: percentiles {c['percentiles']}\n  Propagon {c['propagon_db']}\n  ns-3     {c['ns3_db']}\n"
          f"  diff     {c['diff_db']}\n  ns-3 sector spread {c['ns3_sector_spread_db']}, stable {c['ns3_shadowing_stable']}")
out.write_text(json.dumps(res, indent=1))
print("wrote", out)
