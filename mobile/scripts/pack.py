"""Zip the propagon package, mobile_api.py and the built-in map: pack.py REPO OUT.zip"""
import sys
import zipfile
from pathlib import Path

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
STAMP = (1980, 1, 1, 0, 0, 0)          # same input, same zip


def add(z, src, name):
    z.writestr(zipfile.ZipInfo(name, STAMP), src.read_bytes(), zipfile.ZIP_DEFLATED, 9)


with zipfile.ZipFile(out, "w") as z:
    for f in sorted((repo / "propagon").rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
            add(z, f, f.relative_to(repo).as_posix())
    add(z, repo / "mobile/src/py/mobile_api.py", "mobile_api.py")
    add(z, repo / "tests/data/chicago_1130_s_michigan.geojson", "data/chicago_1130_s_michigan.geojson")
