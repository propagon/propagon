"""The public checklist of dataset-generator features (docs/generator-checklist.json) stays true: every
function it names exists, and every row that says Propagon has a feature points to a test that exists."""
import importlib
import json
import re
from pathlib import Path

import pytest

import propagon

ROOT = Path(__file__).resolve().parent.parent
ROWS = [r for g in json.loads((ROOT / "docs" / "generator-checklist.json").read_text(encoding="utf-8"))["groups"]
        for r in g["rows"]]


def resolve(name):
    """``atlas.Dataset.select`` -> the object, from the package down."""
    obj, path = propagon, "propagon"
    for part in name.split("."):
        path += "." + part
        if not hasattr(obj, part):
            try:
                obj = importlib.import_module(path)
                continue
            except ImportError:
                raise AttributeError(f"{name}: no {part!r} in {obj!r}") from None
        obj = getattr(obj, part)
    return obj


@pytest.mark.parametrize("row", ROWS, ids=[r["feature"] for r in ROWS])
def test_row(row):
    assert row["status"] in ("done", "ahead", "partial", "planned", "missing")
    for name in row["api"]:
        resolve(name)
    for test in row["tests"]:
        file, func = test.split("::")
        assert re.search(rf"^def {func}\(", (ROOT / "tests" / file).read_text(encoding="utf-8"), re.M), test
    if row["status"] in ("done", "ahead"):
        assert (row["api"] and row["tests"]) or row["feature"] == "Cross-tool check on every release"
    if row["status"] == "partial":
        assert row["note"]
