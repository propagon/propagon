"""Puts the results of the workflow cloud-costs together:  python cloud/tools/collect_costs.py LOG...

Each log of a job has one line with COSTS and what that job measured. What is not in the logs stays as it is."""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "worker" / "propagon_worker" / "costs.json"
costs = json.loads(OUT.read_text())
for name in sys.argv[1:]:
    for line in Path(name).read_text(encoding="utf-8", errors="replace").splitlines():
        if "COSTS {" in line:
            new = json.loads(line.split("COSTS ", 1)[1])
            costs["studies"].update(new.pop("studies"))
            costs.update(new)
costs["studies"] = dict(sorted(costs["studies"].items()))
OUT.write_text(json.dumps(costs, indent=1) + "\n")
print(len(costs["studies"]), "studies", "and channels" if "channel" in costs else "")
