"""Compare what the installed app showed (its --self-test report) with propagon.config.run_config in plain Python."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propagon import config  # noqa: E402
from propagon_desktop import engine  # noqa: E402
from propagon_desktop.studies import pool  # noqa: E402


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    return a == b


if __name__ == "__main__":                         # studies start processes of their own, which import this file
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    assert report.get("ok"), report
    for model, (setup, shown) in report["models"].items():
        if "geojson" in setup.get("scene", {}):        # the installed app's copy of the sample map
            setup["scene"]["geojson"] = str(engine.CHICAGO)
        ref = engine._finite(config.run_config(setup, write=False)["summary"])
        assert same(ref, shown), f"{model}: {ref} != {shown}"
        print("same numbers:", model)
    assert "median path gain" in report["home"], report["home"]
    assert set(report["models"]) == set(config.MODELS)
    for key, (values, kpis, chart) in report["studies"].items():
        ref = json.loads(json.dumps(pool.run(key, values, cores=2)))
        assert same(ref["charts"][0], chart) and same(ref["kpis"], kpis), key
        print("same numbers:", key)
    twin = report["twin"]
    assert twin["cells"] == 9 and twin["n"] > 100 and twin["rms_db"] < 12, twin
    print("the twin follows its practice network:", twin)
    assert "Users in line of sight" in report["city"] and "best -" in report["program"], report
    assert "RayTracer" in report["suggested"] and "linspace" in report["suggested"], report["suggested"]
    assert report["in_environment"].splitlines()[-1] == report["program"].splitlines()[-1], report["in_environment"]
    # who asked about the city library: the window, or the Windows installer
    if len(sys.argv) > 2:
        assert report["asked"] == {k: k == sys.argv[2] for k in ("installer", "window")}, report["asked"]
