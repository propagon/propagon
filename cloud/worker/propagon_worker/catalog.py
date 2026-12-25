"""What this worker can simulate. The server passes it on to the pages, so forms and simulator always fit together."""
from __future__ import annotations

import json
from pathlib import Path


def catalog() -> dict:
    import numpy as np
    import propagon
    from propagon_desktop import engine, studies

    out = []
    for s in studies.catalog().values():
        d = json.loads(json.dumps(s.describe()))
        for f in d["fields"]:
            # "The map and transmitters of the Channel workspace" exists only in the desktop app
            if s.key == "city" and f["key"] == "map":
                f["options"] = [o for o in f["options"] if o[0] != "mine"]
        out.append(d)
    # the building heights of `city_grid`, block by block, so that the page draws the city that is simulated
    heights = np.random.default_rng(0).uniform(12.0, 40.0, 400).round(1).tolist()
    costs = json.loads(Path(__file__).with_name("costs.json").read_text(encoding="utf-8"))
    return dict(version=propagon.__version__, studies=out, samples=dict(chicago=engine.scene_info(engine.sample_scene()), city_heights=heights), costs=costs)
