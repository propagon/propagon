"""``propagon atlas``: the scenario library from the command line.

    propagon atlas search lagos                       # library places (add --community for theirs)
    propagon atlas download nairobi-cbd
    propagon atlas check myplace.pgs                  # the checks of a community upload
    propagon atlas submit myplace.pgs --zenodo 1234567
"""
from __future__ import annotations

import json
import sys


def add_parser(sub):
    """Add the ``atlas`` command to the argparse sub-parsers ``sub``."""
    a = sub.add_parser("atlas", help="scenario library: search, download, and check and submit your own places")
    c = a.add_subparsers(dest="action", required=True)
    p = c.add_parser("search", help="library places that match")
    p.add_argument("text", nargs="*", help="words in the name, city or country")
    p.add_argument("--library", help="atlas-1, atlas-2, atlas-3 or community")
    p.add_argument("--community", action="store_true", help="also places that Propagon users published")
    p.add_argument("--satellite", action="store_true", help="the sky files of the satellite library")
    p.add_argument("--continent")
    p.add_argument("--environment")
    p.add_argument("--carrier", type=float, help="GHz")
    p.add_argument("--json", action="store_true", help="the entries as JSON")
    p = c.add_parser("download", help="download a place by name (community/<name> for a community place)")
    p.add_argument("name")
    p.add_argument("--force", action="store_true")
    p.add_argument("--library", help="the library to take it from (default: the newest that holds it)")
    p = c.add_parser("check", help="the checks that a community upload must pass")
    p.add_argument("file")
    p.add_argument("--entry", help="also check this index entry (JSON) and its Zenodo record")
    p.add_argument("--links", type=int, default=50, help="random links traced again (default 50)")
    p.add_argument("--seed", type=int, help="choose the links with this seed (default: a fresh one)")
    p.add_argument("--offline", action="store_true", help="do not read the Zenodo record")
    p.add_argument("--json", help="write the report to this file")
    p = c.add_parser("submit", help="check a file published on Zenodo and write its community index entry")
    p.add_argument("file")
    p.add_argument("--zenodo", type=int, required=True, help="the number of the published Zenodo record")
    p.add_argument("--name", help="the place's name (default: the scenario's)")
    p.add_argument("--file-key", help="the file's name on Zenodo (default: as here)")
    for k in ("city", "country", "continent", "environment", "license", "about"):
        p.add_argument(f"--{k}")
    p.add_argument("--lat", type=float)
    p.add_argument("--lon", type=float)
    p.add_argument("--by", help="which creator of the record traced it (default: the first)")
    p.add_argument("--orcid")
    p.add_argument("--github", help="your GitHub login")
    p.add_argument("--links", type=int, default=50)
    p.add_argument("--seed", type=int)
    p.add_argument("--out", help="entry file (default <name>.entry.json)")
    p.add_argument("--into", help="also add the entry to this community.json")


def _table(rows):
    for r in rows:
        sets = r.get("rx_sets") or {}
        users = r.get("users", sets.get("grid", sets.get("street", "")))
        print(f"{r['name']:34s} {str(r.get('city', ''))[:22]:22s} {str(r.get('country', ''))[:18]:18s} "
              f"{str(r.get('environment', '')):12s} {users!s:>6s} users {r.get('bytes', 0) / 1e6:7.1f} MB")
    print(f"{len(rows)} places")


def run(a) -> int:
    """Run the parsed ``atlas`` command; returns the exit code."""
    from . import community, library
    try:
        if a.action == "search":
            rows = library.search(" ".join(a.text) or None, library=a.library, community=a.community, satellite=a.satellite,
                                  continent=a.continent, environment=a.environment, carrier=a.carrier)
            if a.json:
                print(json.dumps(rows, indent=1))
            else:
                _table(rows)
        elif a.action == "download":
            print(library.download(a.name, force=a.force, library=a.library))
        elif a.action == "check":
            entry = None
            if a.entry:
                with open(a.entry, encoding="utf-8") as f:
                    entry = json.load(f)
            rep = community.check_upload(a.file, entry, links=a.links, seed=a.seed, online=not a.offline)
            print(community.format_report(rep))
            if a.json:
                with open(a.json, "w", encoding="utf-8") as f:
                    json.dump(rep, f, indent=1, default=str)
                    f.write("\n")
            return 0 if rep["ok"] else 1
        elif a.action == "submit":
            e = community.community_entry(a.file, a.zenodo, name=a.name, file=a.file_key, city=a.city,
                                          country=a.country, continent=a.continent, environment=a.environment,
                                          lat=a.lat, lon=a.lon, license=a.license, by=a.by, orcid=a.orcid,
                                          github=a.github, about=a.about)
            rep = community.check_upload(a.file, e, links=a.links, seed=a.seed)
            print(community.format_report(rep))
            if not rep["ok"]:
                print("\nFix what failed (a missing field can be given as an option, see --help) and run it again.")
                return 1
            out = a.out or f"{e['name']}.entry.json"
            with open(out, "w", encoding="utf-8") as f:
                json.dump(e, f, indent=1, ensure_ascii=False)
                f.write("\n")
            print(f"\nThe entry is in {out}.")
            if a.into:
                community.add_to_index(e, a.into)
                print(f"It is also in {a.into}.")
            print("Next: open a pull request on https://github.com/propagon/propagon.github.io that adds it to "
                  "data/atlas/community.json (see https://propagon.github.io/docs/atlas-community/).")
    except (OSError, ValueError, KeyError, LookupError) as exc:
        print(f"propagon atlas {a.action}: {exc}", file=sys.stderr)
        return 2
    return 0

