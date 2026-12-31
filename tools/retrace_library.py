"""Trace every scenario of a library again with this Propagon version.

    python tools/retrace_library.py --index library_atlas-2.json \\
        --find ~/propagon-atlas-2/w0 ~/propagon-atlas-2/w1 --out ~/propagon-atlas-2.1 \\
        --workers 3 --backend torch --device cpu

Each scenario keeps its scene, devices, carriers, pruning and tracer settings;
every stored link is traced again (:meth:`Scenario.retrace`) and the file is
written to OUT under the same name. A file is used only when its SHA-256 matches
the index (with --fetch, a missing one is downloaded from the index's base_url
and deleted after use). Finished files are skipped, so a stopped run resumes.

OUT/index.json holds the new index entries, OUT/retrace_report.json how much
the received power of each link changed (links in line of sight and the others
apart), and OUT/retrace.log the progress. --library-index FILE writes a library
index for the new files, with --base-url, --index-url, --doi and --title.

--remake makes each place again instead (:func:`propagon.atlas.remake_scenario`):
the buildings that the map gave no height get one from open data
(atlas.heights.LIBRARY_HEIGHTS; the data set indexes are cached in
--heights-cache, by default ~/.cache/propagon/heights, and filled once before
the workers start), the base stations are placed again on the roofs, and all
links are traced with atlas.LIBRARY_TRACER of this version. The user grid,
terrain and carriers stay. OUT/remake_report.json then holds, per place, how
many buildings each source gave a height, and the share of users in line of
sight and without any path before and after; the log is OUT/remake.log.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def link_stats(before, after) -> dict:
    """How the received power of each link changed: ``before`` and ``after`` are
    flat link arrays of one stored link (see :mod:`propagon.atlas.format`)."""
    import numpy as np

    def per_link(flat):
        off = np.asarray(flat["offsets"], np.int64)
        a = np.abs(np.asarray(flat["a"]).astype(np.complex128).reshape(len(flat["a"]), -1)) ** 2
        power, los = np.zeros(len(off) - 1), np.zeros(len(off) - 1, bool)
        has = off[1:] > off[:-1]
        if has.any():
            power[has] = np.add.reduceat(a.sum(1), off[:-1][has])
            los[has] = np.add.reduceat((np.asarray(flat["kind"]) == 0).astype(np.int64), off[:-1][has]) > 0
        return power, los

    p0, los0 = per_link(before)
    p1, _ = per_link(after)
    both = (p0 > 0) & (p1 > 0)
    d = 10 * np.log10(np.where(both, p1, 1.0) / np.where(both, p0, 1.0))
    out = dict(links=int(len(p0)), lost=int(((p0 > 0) & (p1 == 0)).sum()), gained=int(((p0 == 0) & (p1 > 0)).sum()))
    for key, m in (("in_view", both & los0), ("not_in_view", both & ~los0)):
        x = d[m]
        big = np.abs(x) > 1
        out[key] = dict(links=int(m.sum()), max_abs_db=round(float(np.abs(x).max()), 3) if len(x) else 0.0,
                        over_0_1_db=round(float((np.abs(x) > 0.1).mean()), 5) if len(x) else 0.0,
                        over_1_db=round(float(big.mean()), 5) if len(x) else 0.0,
                        weaker_of_over_1_db=round(float((x[big] < 0).mean()), 4) if big.any() else 0.0)
    return out


def _no_path_share(sc, fc):
    """Share of the grid users that no base station reaches at carrier ``fc``."""
    import numpy as np
    try:
        f = sc.link_arrays("bs", "grid", fc)
    except KeyError:
        return None
    off = np.asarray(f["offsets"], np.int64)
    has = (off[1:] > off[:-1]).reshape(len(sc.tx_sets["bs"]), len(sc.rx_sets["grid"]))
    return round(float(1.0 - has.any(0).mean()), 4)


def _place_numbers(sc):
    from propagon.atlas import fc_key
    from propagon.atlas.city import _los_share
    return dict(n_paths=int(sum(l["n_paths"] for l in sc.links)),
                in_view={fc_key(f): _los_share(sc, f) for f in sc.carriers},
                no_path={fc_key(f): _no_path_share(sc, f) for f in sc.carriers})


def _init(backend, device, threads):
    import propagon as pg
    if threads:
        try:
            import torch
            torch.set_num_threads(threads)
        except ImportError:
            pass
    if backend != "numpy":
        pg.set_backend(backend, device=device)


def retrace_one(name: str, src: str, dst: str, old_entry: dict) -> tuple[str, dict, dict]:
    """Trace one scenario file again; returns (name, new index entry, report)."""
    import propagon as pg
    from propagon.atlas import Scenario, fc_key
    from propagon.atlas.city import _los_share

    t0 = time.time()
    sc = Scenario.open(src, verify=True)
    before = {l["key"]: sc.link_arrays(l["tx_set"], l["rx_set"], l["fc"]) for l in sc.links}
    sc.retrace(sc.carriers)                              # every stored pair and carrier, same pruning and settings
    report = {}
    for l in sc.links:
        report[f"{l['tx_set']}->{l['rx_set']}@{fc_key(l['fc'])}"] = link_stats(
            before[l["key"]], sc.link_arrays(l["tx_set"], l["rx_set"], l["fc"]))
    sc.meta["retraced"] = dict(by=f"propagon {pg.__version__}", previous_sha256=old_entry.get("sha256"),
                               at=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    path = sc.save(dst)
    entry = dict(old_entry)
    entry.update({k: v for k, v in sc.summary().items() if k != "materials"})
    entry.update(file=os.path.basename(path), bytes=os.path.getsize(path), sha256=sha256_file(path),
                 seconds=round(time.time() - t0, 1), los_share={fc_key(f): _los_share(sc, f) for f in sc.carriers})
    return name, entry, report


def remake_one(name: str, src: str, dst: str, old_entry: dict, cache_dir=None, heights=None) -> tuple[str, dict, dict]:
    """Make one place again (see --remake); returns (name, new index entry, report)."""
    from propagon.atlas import Scenario, fc_key, remake_scenario
    from propagon.atlas.city import _los_share

    t0 = time.time()
    old = Scenario.open(src, verify=True)
    before = _place_numbers(old)
    sc = remake_scenario(old, heights=heights, cache_dir=cache_dir)
    sc.meta["remade"].update(previous_sha256=old_entry.get("sha256"),
                             at=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    path = sc.save(dst)
    entry = dict(old_entry)
    entry.update({k: v for k, v in sc.summary().items() if k != "materials"})
    entry.update(file=os.path.basename(path), bytes=os.path.getsize(path), sha256=sha256_file(path),
                 seconds=round(time.time() - t0, 1), los_share={fc_key(f): _los_share(sc, f) for f in sc.carriers},
                 height_sources=sc.meta["height_sources"])
    rem = sc.meta["remade"]
    report = dict(heights=rem["heights"], marked_assumed=rem["marked_assumed"], assumed_before=rem["assumed_before"],
                  height_sources_before=rem["height_sources_before"], height_sources=sc.meta["height_sources"],
                  before=before, after=_place_numbers(sc), bytes_before=old_entry.get("bytes"), bytes=entry["bytes"],
                  seconds=entry["seconds"])
    return name, entry, report


def find_inputs(index: dict, dirs) -> dict:
    """``{name: path}`` of the files in ``dirs`` whose SHA-256 matches the index."""
    found = {}
    for name, e in index["scenarios"].items():
        for d in dirs:
            p = os.path.join(os.path.expanduser(d), e["file"])
            if os.path.exists(p) and os.path.getsize(p) == e["bytes"] and sha256_file(p) == e["sha256"]:
                found[name] = p
                break
    return found


def fetch(entry: dict, base_url: str, folder: str, tries: int = 3) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, entry["file"])
    for i in range(tries):
        try:
            urllib.request.urlretrieve(base_url.rstrip("/") + "/" + entry["file"], path + ".part")
            os.replace(path + ".part", path)
            if sha256_file(path) == entry["sha256"]:
                return path
        except OSError:
            time.sleep(10 * (i + 1))
    raise IOError(f"could not download {entry['file']} with the right SHA-256")


def library_doc(old: dict, entries: dict, version: str, base_url=None, index_url=None, doi=None, title=None) -> dict:
    doc = {k: v for k, v in old.items() if k != "scenarios"}
    for k, v in (("base_url", base_url), ("index_url", index_url), ("doi", doi), ("title", title)):
        if v:
            doc[k] = v
    doc.update(built_with=f"propagon {version}", n_scenarios=len(entries),
               total_bytes=int(sum(e["bytes"] for e in entries.values())), scenarios=dict(sorted(entries.items())))
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True, help="library index of the files to trace again")
    ap.add_argument("--find", nargs="*", default=[], help="folders that hold the files")
    ap.add_argument("--fetch", action="store_true", help="download files not found in --find")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", help="comma-separated names")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=None, help="threads per worker (default: cores / workers)")
    ap.add_argument("--backend", default="numpy", help="numpy, torch (CUDA/MPS/CPU) or cupy")
    ap.add_argument("--device", default=None)
    ap.add_argument("--remake", action="store_true",
                    help="make each place again: real building heights, base stations placed again, today's tracer")
    ap.add_argument("--heights", default="library",
                    help="height data sets for --remake, in order: 'library' (atlas.heights.LIBRARY_HEIGHTS), "
                         "'none', or names separated by commas")
    ap.add_argument("--heights-cache", help="cache of the height data sets (default ~/.cache/propagon/heights)")
    ap.add_argument("--library-index", help="write a library index for the new files to this path")
    ap.add_argument("--base-url")
    ap.add_argument("--index-url")
    ap.add_argument("--doi")
    ap.add_argument("--title")
    a = ap.parse_args(argv)

    old = json.load(open(a.index))
    names = sorted(old["scenarios"])
    if os.path.abspath(os.path.expanduser(a.out)) in {os.path.abspath(os.path.expanduser(d)) for d in a.find}:
        ap.error("--out must be a new folder, not one of --find")
    if a.only:
        want = set(a.only.split(","))
        names = [n for n in names if n in want]
    os.makedirs(a.out, exist_ok=True)
    what = "remake" if a.remake else "retrace"
    idx_path, rep_path = os.path.join(a.out, "index.json"), os.path.join(a.out, f"{what}_report.json")
    done = json.load(open(idx_path))["scenarios"] if os.path.exists(idx_path) else {}
    report = json.load(open(rep_path)) if os.path.exists(rep_path) else {}
    logf = open(os.path.join(a.out, f"{what}.log"), "a", buffering=1)

    def log(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        print(line, flush=True)
        logf.write(line + "\n")

    def finished(n):
        e = done.get(n)
        p = os.path.join(a.out, e["file"]) if e else None
        return bool(e) and os.path.exists(p) and os.path.getsize(p) == e["bytes"]

    todo = [n for n in names if not finished(n)]
    found = find_inputs({"scenarios": {n: old["scenarios"][n] for n in todo}}, a.find)
    missing = [n for n in todo if n not in found]
    if missing and not a.fetch:
        log(f"{len(missing)} files not found with the right SHA-256 (use --fetch): {', '.join(missing[:10])}")
        todo = [n for n in todo if n in found]
    # longest and shortest in turn: the run ends on short files, and the heaviest do not all run at once
    todo.sort(key=lambda n: -old["scenarios"][n].get("seconds", 0))
    todo = [todo[i // 2] if i % 2 == 0 else todo[-1 - i // 2] for i in range(len(todo))]
    threads = a.threads or max(1, (os.cpu_count() or 1) // max(a.workers, 1))
    for v in THREAD_VARS:
        os.environ.setdefault(v, str(threads))
    import propagon as pg
    log(f"propagon {pg.__version__}: {len(todo)} to {'make again' if a.remake else 'trace again'}, "
        f"{len(names) - len(todo)} done, {a.workers} workers x {threads} threads, backend {a.backend}")
    from propagon.kernels import HAVE_NUMBA
    if not HAVE_NUMBA:
        log("numba is missing: on a CPU the tracing takes many times longer without it (pip install 'propagon[fast]')")
    from propagon.atlas import heights as H
    sources = (H.LIBRARY_HEIGHTS if a.heights == "library" else () if a.heights == "none"
               else tuple(x.strip() for x in a.heights.split(",") if x.strip()))
    if a.remake and todo and sources:
        t = time.time()
        got = H.prepare([(old["scenarios"][n]["lat"], old["scenarios"][n]["lon"]) for n in todo
                         if "lat" in old["scenarios"][n]], sources, cache_dir=a.heights_cache)
        log(f"height data indexes ready in {time.time() - t:.0f} s: EUBUCCO {got.get('eubucco-0.1', 0)} files, "
            f"PLATEAU {got.get('plateau', 0)} files, Google tiles in {len(got.get('open-buildings-2023', {}))} UTM zones")

    def source(n):
        entry = old["scenarios"][n]                 # a merged index keeps each library's base_url in its entries
        return found.get(n) or fetch(entry, entry.get("base_url") or old["base_url"], os.path.join(a.out, "_download"))

    t0, n_done = time.time(), 0
    kw = dict(max_workers=a.workers, mp_context=mp.get_context("spawn"), initializer=_init,
              initargs=(a.backend, a.device, threads))
    try:
        pool = ProcessPoolExecutor(max_tasks_per_child=4, **kw)
    except TypeError:                                    # Python < 3.11
        pool = ProcessPoolExecutor(**kw)
    with pool:
        jobs, queue = {}, list(todo)

        def submit():
            while queue and len(jobs) < 2 * a.workers:
                n = queue.pop(0)
                try:
                    src = source(n)
                except IOError as exc:
                    log(f"[fail] {n}: {exc}")
                    continue
                dst = os.path.join(a.out, old["scenarios"][n]["file"])
                try:
                    if a.remake:
                        fut = pool.submit(remake_one, n, src, dst, old["scenarios"][n], a.heights_cache, sources)
                    else:
                        fut = pool.submit(retrace_one, n, src, dst, old["scenarios"][n])
                    jobs[fut] = (n, src)
                except BrokenProcessPool:
                    log("[stop] the worker processes stopped; run the same command again to resume")
                    queue.clear()
        submit()
        while jobs:
            fut = next(as_completed(jobs))
            n, src = jobs.pop(fut)
            try:
                _, entry, rep = fut.result()
            except Exception as exc:  # noqa: BLE001 - one bad file must not stop the run
                log(f"[fail] {n}: {type(exc).__name__}: {exc}")
            else:
                done[n], report[n] = entry, rep
                with open(idx_path + ".part", "w") as f:
                    json.dump({"scenarios": dict(sorted(done.items()))}, f, indent=1)
                os.replace(idx_path + ".part", idx_path)
                with open(rep_path + ".part", "w") as f:
                    json.dump(dict(sorted(report.items())), f, indent=1)
                os.replace(rep_path + ".part", rep_path)
                n_done += 1
                if os.path.dirname(src) == os.path.join(a.out, "_download"):
                    os.remove(src)
                left = len(queue) + len(jobs)
                eta = (time.time() - t0) / n_done * left / 3600
                if a.remake:
                    b, f = rep["before"], rep["after"]
                    guessed, still = rep["assumed_before"], rep["height_sources"].get("assumed", 0)
                    log(f"[done] {n}: {entry['seconds']:.0f} s, {entry['bytes'] / 1e6:.1f} MB; heights guessed "
                        f"{100 * guessed:.0f} % -> {100 * still:.0f} %; users in view at 28 GHz "
                        f"{100 * (b['in_view'].get('28GHz') or 0):.0f} -> {100 * (f['in_view'].get('28GHz') or 0):.0f} %, "
                        f"without any path {100 * (b['no_path'].get('28GHz') or 0):.1f} -> "
                        f"{100 * (f['no_path'].get('28GHz') or 0):.1f} %; {left} left, about {eta:.1f} h")
                else:
                    nv = rep.get("bs->grid@28GHz", {}).get("not_in_view", {})
                    log(f"[done] {n}: {entry['seconds']:.0f} s, {entry['bytes'] / 1e6:.1f} MB; 28 GHz links not in "
                        f"view over 1 dB {100 * nv.get('over_1_db', 0):.1f} %, up to {nv.get('max_abs_db', 0):.1f} dB; "
                        f"{left} left, about {eta:.1f} h")
            submit()
    complete = [n for n in names if finished(n)]
    log(f"finished: {len(complete)} of {len(names)} done")
    if a.library_index and len(complete) == len(names):
        doc = library_doc(old, {n: done[n] for n in names}, pg.__version__, a.base_url, a.index_url, a.doi, a.title)
        with open(a.library_index, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")
        log(f"library index: {a.library_index} ({doc['n_scenarios']} scenarios, {doc['total_bytes'] / 1e9:.2f} GB)")
    return 0 if len(complete) == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
