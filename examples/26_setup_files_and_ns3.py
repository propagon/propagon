"""One-file setups, the command line and ns-3 export.

Builds a setup in code, saves it as TOML, runs it (ray tracing on a city
grid), and writes JSON, CSV and ns-3 quasi-deterministic (Q-D) traces that
the ns-3 ``QdChannelModel`` reads. The same file runs from a shell with
``propagon run setup.toml``. A 3GPP drop is exported the same way.
"""
import os
import tempfile

import propagon as pg

# 1. A setup file: the simulation, the devices and the outputs
out = tempfile.mkdtemp(prefix="propagon-")
setup = {
    "simulation": {"model": "raytrace", "scenario": "UMi", "fc": 28e9, "bandwidth": 400e6, "seed": 1},
    "scene": {"city_grid": {"n_x": 3, "n_y": 3, "block": 60, "street": 20}},
    "raytrace": {"max_depth": 2, "diffraction": True},
    "transmitters": [{"position": [40.0, -40.0, 10.0]}],
    "receivers": {"positions": [[40.0, 80.0, 1.5], [0.0, -40.0, 1.5], [-40.0, 40.0, 1.5]]},
    "output": {"dir": "results", "formats": ["json", "csv", "ns3-qd"]},
}
path = os.path.join(out, "setup.toml")
pg.save_config(setup, path)
print(open(path).read())

# 2. Run it (the same as the command line: propagon run setup.toml)
res = pg.run_config(path)
for L in res["summary"]["links"]:
    print(f"RX {L['rx']}: {'LOS ' if L['los'] else 'NLOS'} {L['n_paths']:2d} paths, gain {L['gain_db']:7.1f} dB, "
          f"DS {L['delay_spread_ns']:5.1f} ns")
print(f"{len(res['files'])} files under {os.path.join(out, 'results')}")

# 3. Read the ns-3 Q-D files back, and export a stochastic channel too
qd = pg.read_ns3_qd(os.path.join(out, "results", "ns3"), "tx0")
print("ns-3 Q-D:", qd["config"], "nodes", qd["nodes"].tolist(), "links", sorted(qd["links"]))

sim = pg.Simulation("UMi", fc=28e9, seed=1)
chans = [sim.run(pg.Transmitter(position=[0, 0, 10]), pg.Receiver(position=[x, 20, 1.5])) for x in (50, 100, 150)]
info = pg.export_ns3_qd(chans, os.path.join(out, "ns3-3gpp"), scenario="umi")
print("3GPP drop exported:", len(info["files"]), "files,", len(info["nodes"]), "nodes")
