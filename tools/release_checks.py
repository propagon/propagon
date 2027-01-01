"""Runs the comparisons with formulas, standards, measurements and other tools again and compares their results with the
stored ones in ``docs/``. A release goes out only if none of them changed for the worse (``.github/workflows/publish.yml``).

    python tools/release_checks.py --list                     # the groups and their parts
    python tools/release_checks.py bodies walls               # run two groups
    python tools/release_checks.py --part "people spheres"    # run one part
    python tools/release_checks.py bodies --keep out/         # and keep the new results

Every random number in these comparisons has a fixed seed: the same code gives the same results, up to rounding and the
time it took. A number that moved is therefore an effect of the change since the last release. If it is wanted, for
example because a formula was corrected, run the tool of that part with ``--json`` (or ``--out``) on the stored file and
put the new file into the same pull request: the difference is then there for everyone to see.

The groups ``sionna`` and ``itu`` need the package ``sionna-no-rt`` and the validation files of the ITU, which are
downloaded. The comparison of whole links with Sionna, NeoRadium and the MATLAB 5G Toolbox is a workflow of its own
(``cross-tool.yml``).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# group -> part: (command, stored file or None); the tools write their results with --json or --out
GROUPS = {
    "rays": {
        "ray tracer same": ("check_ray_tracer.py same --json", "ray-tracer-checks"),
        "ray tracer search": ("check_ray_tracer.py search --json", "ray-tracer-checks"),
        "band scenes": ("check_band.py scenes --json", "fullwave-band-benchmark"),
        "band edges": ("check_band.py edges --json", "fullwave-band-benchmark"),
        "band corners": ("check_band.py corners --json", "fullwave-band-benchmark"),
        "band beside": ("check_band.py beside --json", "fullwave-band-benchmark"),
        "band copies": ("check_band.py copies --json", "fullwave-band-benchmark"),
        "band antenna": ("check_band.py antenna --json", "fullwave-band-benchmark"),
        "error bars": ("check_error_bars.py maps --json", "error-bars"),
    },
    "bodies": {
        "people spheres": ("check_people.py spheres --json", "fullwave-people-benchmark"),
        "people person": ("check_people.py person --json", "fullwave-people-benchmark"),
        "people walks": ("check_people.py walks --json", "fullwave-people-benchmark"),
        "radar shapes": ("check_radarscene.py shapes --json", "fullwave-radar-benchmark"),
        "radar echoes": ("check_radarscene.py radar --json", "fullwave-radar-benchmark"),
        "radar turning": ("check_radarscene.py turning --json", "fullwave-radar-benchmark"),
    },
    "metal": {
        "full wave spheres": ("check_fullwave.py spheres --json", "fullwave-benchmark"),
        "full wave almond": ("check_fullwave.py almond --f 3.5 --div 14 --json", "fullwave-benchmark"),
        "full wave scene": ("check_fullwave.py scene --json", "fullwave-benchmark"),
        "platforms solver": ("check_platforms.py solver --json", "fullwave-platforms-benchmark"),
        "platforms plates": ("check_platforms.py plates --json", "fullwave-platforms-benchmark"),
        "platforms roof": ("check_platforms.py roof --json", "fullwave-platforms-benchmark"),
        "platforms car": ("check_platforms.py car --json", "fullwave-platforms-benchmark"),
        "platforms pillar": ("check_platforms.py pillar --json", "fullwave-platforms-benchmark"),
    },
    "walls": {
        "walls slabs": ("check_walls.py slabs --json", "fullwave-walls-benchmark"),
        "walls bricks": ("check_walls.py bricks --json", "fullwave-walls-benchmark"),
        "walls metal": ("check_walls.py metal --json", "fullwave-walls-benchmark"),
        "walls array": ("check_walls.py array --order 3 --grade 1 --json", "fullwave-walls-benchmark"),
        "walls blindness": ("check_walls.py blindness --json", "fullwave-walls-benchmark"),
        "walls scene": ("check_walls.py scene --json", "fullwave-walls-benchmark"),
    },
    "trees": {
        "volumes particles": ("check_volumes.py particles --json", "fullwave-volumes-benchmark"),
        "volumes weather": ("check_volumes.py weather --json", "fullwave-volumes-benchmark"),
        "volumes transfer": ("check_volumes.py transfer --json", "fullwave-volumes-benchmark"),
        "volumes species": ("check_volumes.py species --json", "fullwave-volumes-benchmark"),
        "volumes forest": ("check_volumes.py forest --json", "fullwave-volumes-benchmark"),
        "volumes wind": ("check_volumes.py wind --json", "fullwave-volumes-benchmark"),
    },
    "hills": {
        "planets exact": ("check_planets.py exact --json", "fullwave-planets-benchmark"),
        "planets hills": ("check_planets.py hills --json", "fullwave-planets-benchmark"),
        "planets shadows": ("check_planets.py shadows --json", "fullwave-planets-benchmark"),
        "planets joined": ("check_planets.py joined --json", "fullwave-planets-benchmark"),
        "planets warmth": ("check_planets.py warmth --json", "fullwave-planets-benchmark"),
        "planets air": ("check_planets.py air --json", "fullwave-planets-benchmark"),
        "missions": ("check_missions.py --json", "mars-moon-missions"),
        "planets relays": ("check_planets.py relays --json", "fullwave-planets-benchmark"),
        "planets echoes": ("check_planets.py echoes --json", "fullwave-planets-benchmark"),
        "planets p2170": ("check_planets.py p2170 --json", "fullwave-planets-benchmark"),
        "land cover": ("check_landcover.py flat hills back screens --json", "fullwave-landcover-benchmark"),
        "underground road": ("check_underground.py road --json", "underground-benchmark"),
        "underground echoes": ("check_underground.py delays --json", "underground-benchmark"),
        "underground sensors": ("check_underground.py sensors --json", "underground-benchmark"),
        "underground rays": ("check_underground.py rays --json", "underground-benchmark"),
        "underground curve": ("check_underground.py curve --json", "underground-benchmark"),
        "underground train": ("check_underground.py train --json", "underground-benchmark"),
        "underground scatter": ("check_underground.py scatter --json", "underground-benchmark"),
        "underground plates": ("check_underground.py plates --json", "underground-benchmark"),
    },
    "sea": {
        "sea sound": ("check_ocean.py sound --json", "ocean-benchmark"),
        "sea light": ("check_ocean.py light --json", "ocean-benchmark"),
        "sea coils and long waves": ("check_ocean.py radio --json", "ocean-benchmark"),
        "sea ships": ("check_ocean.py sea --json", "ocean-benchmark"),
    },
    "itu": {"itu": ("validate_itu.py --dir {tmp}/itu --json", "itu-validation")},
    "sionna": {
        "sionna link": ("compare_sionna_link.py --out", "link-sionna-compare"),
        "sionna convolutional codes": ("compare_sionna_codes.py conv --out", "link-codes-compare"),
        "sionna ordered statistics": ("compare_sionna_codes.py osd --out", "link-codes-compare"),
        "sionna parity checks": ("compare_sionna_codes.py bp --out", "link-codes-compare"),
        "sionna polar codes": ("compare_sionna_codes.py polar-bp --out", "link-codes-compare"),
        "sionna curves": ("compare_sionna_codes.py exit --out", "link-codes-compare"),
        "sionna receivers": ("compare_sionna_iterative.py --steps ep,pic,ml,interp --out", "link-iterative-compare"),
        "sionna learning": ("compare_sionna_e2e.py --steps pulse,discrete,optical --out", "link-e2e-compare"),
    },
}

# not results: how long it took, on what, with which versions
SKIP = re.compile(r"second|minute|speed|time_s$|_s_per|_ms$|version|^torch|^about|^data$|^date|machine|python|links$|^per_trace")


def leaves(x, path=()):
    """Every number and text in a tree of results: ``(path, value)``."""
    if isinstance(x, dict):
        for k, v in x.items():
            if not SKIP.search(str(k)):
                yield from leaves(v, path + (str(k),))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from leaves(v, path + (str(i),))
    else:
        yield path, x


def moved(stored, new, rel: float = 0.02, small: float = 0.02) -> list:
    """Entries of ``new`` that differ from ``stored``: ``(path, stored, new)``. A number may differ by the share
    ``rel`` or by ``small`` (the tools print dB and percent), whichever is more; numbers below 1e-3, which are rounding
    errors of two equal results, by a factor of 30. A missing entry counts as moved."""
    old, out = dict(leaves(stored)), []
    now = dict(leaves(new))
    for path in old.keys() | now.keys():
        a, b = old.get(path), now.get(path)
        if isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            same = a == b
        elif not (math.isfinite(a) and math.isfinite(b)):
            same = a == b or (a != a and b != b)
        elif 0 < abs(a) < 1e-3:
            same = abs(b) <= 30 * abs(a)
        elif a == 0:
            same = abs(b) <= 1e-9
        else:
            same = abs(a - b) <= max(rel * abs(a), small if abs(a) >= 0.1 else 0.2 * abs(a))
        if not same:
            out.append((" / ".join(path), a, b))
    return sorted(out, key=lambda x: x[0])


def rows_of(old, new):
    """The rows of a stored table that a shorter run repeats: those with the same first entry."""
    if not (isinstance(old, list) and isinstance(new, list) and len(new) < len(old) and all(isinstance(r, dict) for r in old + new)):
        return old
    ids = [next(iter(r.values())) for r in new]
    return [r for r in old if next(iter(r.values())) in ids]


def run(name: str, command: str, stored: str, keep: Path, tmp: Path):
    """Run one part; returns ``(name, problems, minutes)``."""
    out = keep / (name.replace(" ", "-") + ".json")
    out.unlink(missing_ok=True)
    tool, *rest = command.format(tmp=tmp).split()
    t = time.time()
    r = subprocess.run([sys.executable, str(ROOT / "tools" / tool), *rest, str(out)], cwd=tmp, text=True, encoding="utf-8",
                       errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out.with_suffix(".log").write_text(r.stdout, encoding="utf-8")
    used = (time.time() - t) / 60
    if r.returncode:
        return name, ["it stopped with an error:\n" + "\n".join(r.stdout.splitlines()[-15:])], used
    new = json.loads(out.read_text(encoding="utf-8"))
    old = json.loads((ROOT / "docs" / f"{stored}.json").read_text(encoding="utf-8"))
    new = {k: v for k, v in new.items() if not SKIP.search(k)}
    if not new:
        return name, ["it wrote no result"], used
    diff = moved({k: rows_of(old.get(k), new[k]) for k in new}, new)
    return name, [f"{p}: {a} before, {b} now" for p, a, b in diff], used


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("group", nargs="*", help=", ".join(GROUPS))
    p.add_argument("--part", action="append", default=[], help="one part by its name")
    p.add_argument("--list", action="store_true")
    p.add_argument("--keep", type=Path, help="folder for the new results and what the tools printed")
    p.add_argument("--jobs", type=int, default=2, help="parts at the same time")
    a = p.parse_args()
    if a.list:
        for g, parts in GROUPS.items():
            print(f"{g}: {', '.join(parts)}")
        return
    every = {n: v for g in GROUPS.values() for n, v in g.items()}
    unknown = [g for g in a.group if g not in GROUPS] + [n for n in a.part if n not in every]
    if unknown:
        p.error(f"unknown: {', '.join(unknown)}")
    todo = {n: v for g in a.group for n, v in GROUPS[g].items()} | {n: every[n] for n in a.part}
    todo = todo or every
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        keep = (a.keep or Path(tmp) / "results").resolve()
        keep.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(a.jobs) as pool:
            for name, bad, used in pool.map(lambda x: run(x[0], *x[1], keep, Path(tmp)), todo.items()):
                failed += bool(bad)
                print(f"{'CHANGED' if bad else 'same   '}  {name}  ({used:.1f} min)", flush=True)
                for b in bad[:40]:
                    print("    " + b.replace("\n", "\n    "))
                if len(bad) > 40:
                    print(f"    and {len(bad) - 40} more")
    print(f"{len(todo) - failed} of {len(todo)} parts gave the stored results")
    if failed:
        sys.exit("Results changed. Correct the cause, or store the new results in docs/ if the change is wanted.")


if __name__ == "__main__":
    main()
