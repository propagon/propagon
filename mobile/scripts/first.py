"""What the app shows before Python has started: first.py REPO OUT.json

The two built-in maps, and one small preview per Lab experiment, all computed
here by the same functions that run on the phone.
"""
import json
import math
import os
import sys

repo, out = os.path.abspath(sys.argv[1]), sys.argv[2]
os.environ["PROPAGON_MOBILE_DATA"] = os.path.join(repo, "tests", "data")
sys.path[:0] = [repo, os.path.join(repo, "mobile", "src", "py")]
import mobile_api as api  # noqa: E402

LABS = ["pathloss", "drive", "beam", "ris", "satellites", "apps", "air", "sensing", "mimo"]


def unit(v, lo, hi, log=False):
    if v is None:
        return None
    if log:
        v, lo, hi = (math.log10(max(q, 1e-30)) for q in (v, lo, hi))
    return round(min(max((v - lo) / ((hi - lo) or 1), 0), 1), 3)


def preview(c):
    """The first chart of an experiment, thinned and scaled to 0..1."""
    if c["type"] == "bars":
        lo = min(c["y"]) * 1.1
        return dict(bars=[unit(v, lo, 0) for v in c["y"]])
    if c["type"] == "heat":
        z = c["z"][::max(1, len(c["z"]) // 40)]
        z = [r[::max(1, len(r) // 60)] for r in z]
        vals = [v for r in z for v in r if v is not None]
        lo = c["lo"] if c.get("lo") is not None else min(vals)
        return dict(z=[[unit(v, lo, max(vals)) or 0 for v in r] for r in z])
    xs = [v for s in c["series"] for v in s["x"]]
    ys = c.get("y_range") or [v for s in c["series"] for v in s["y"] if v is not None]
    lines = []
    for s in c["series"]:
        k = max(1, len(s["x"]) // 90)
        lines.append([[unit(x, min(xs), max(xs), c.get("x_log")), unit(y, min(ys), max(ys), c.get("y_log"))]
                      for x, y in list(zip(s["x"], s["y"]))[::k]])
    return dict(lines=lines)


data = dict(maps={k: api.load_builtin(k) for k in api.BUILTIN},
            labs={"lab_" + k: preview(getattr(api, "lab_" + k)()["charts"][0]) for k in LABS})
with open(out, "w", encoding="utf-8") as f:
    json.dump(data, f, separators=(",", ":"), allow_nan=False)
