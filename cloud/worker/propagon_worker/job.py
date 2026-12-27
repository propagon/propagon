"""Runs one job in this process: ``python -m propagon_worker.job FOLDER`` reads job.json, writes the files of the
result to ``out/`` and an answer to answer.json, and prints its progress. The worker starts it without its token and
with limits on memory and file sizes, because the settings and maps come from users."""
from __future__ import annotations

import json
import os
import sys
import traceback


def limit(memory_mb: int, file_mb: int):
    try:                                           # when memory runs out, Linux ends the job, not the worker
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass
    try:
        import resource
        # RLIMIT_DATA counts what is really allocated for data; RLIMIT_AS would also count reserved addresses
        resource.setrlimit(resource.RLIMIT_DATA, (memory_mb << 20,) * 2)
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_mb * 1_000_000,) * 2)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, ValueError, OSError):
        pass


def used_mb() -> int:
    """The most memory that this job had, with the processes that a study starts for each core."""
    import resource
    own, child = (resource.getrusage(w).ru_maxrss / 1024 for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    return round(own + child * (int(os.environ.get("JOB_CORES", "1")) if child else 0))


def graphics_card():
    """On a machine with a graphics card, the parts of Propagon that can use one do."""
    if os.environ.get("GPU_BACKEND"):
        from propagon import backend
        backend.set_backend(os.environ["GPU_BACKEND"], device="cuda")


def report(share, text=""):
    with open("progress.part", "w", encoding="utf-8") as f:
        json.dump([float(share), str(text)[:300]], f)
    os.replace("progress.part", "progress.json")


def scene_of(spec: dict, map_file: str | None, kind: str | None) -> dict:
    """The [scene] section with the map file next to the setup, so that the folder runs on any computer."""
    import shutil

    from propagon_desktop import engine
    s = dict(spec)
    m = s.pop("map", None)
    if m == "chicago":
        shutil.copy(engine.CHICAGO, "out/chicago_south_loop.geojson")
        return {"center": engine.sample_scene()["center"], "radius_m": 160, **s, "geojson": "chicago_south_loop.geojson"}
    if m:
        if not map_file:
            raise ValueError("the map of this setup was deleted")
        os.replace(map_file, f"out/{map_file}")
        kind = kind or "geojson"
        if kind != "geojson":                      # only GeoJSON maps can be cut to a circle
            s.pop("center", None), s.pop("radius_m", None)
        return {**s, kind: map_file}
    return s


def simulate(spec: dict, map_file, kind) -> dict:
    if "study" in spec:
        from propagon_desktop import studies
        from propagon_desktop.studies import pool
        s = studies.catalog()[spec["study"]]
        if spec["study"] == "city" and spec["values"].get("map") == "mine":
            raise ValueError("this map is only in the desktop app")
        r = pool.run(spec["study"], spec["values"], report=report, cores=int(os.environ.get("JOB_CORES", "1")))
        studies.save(r, "out")
        with open("out/settings.json", "w", encoding="utf-8") as f:
            json.dump(dict(study=s.key, title=s.title, propagon=r["version"], values=r["settings"]), f, indent=1)
        return dict(version=r["version"], kpis=r["kpis"][:6])
    from propagon import config
    from propagon_desktop import engine
    setup = spec["setup"]
    if "scene" in setup:
        setup = dict(setup, scene=scene_of(setup["scene"], map_file, kind))
    report(0.1, "Simulating")
    out = engine.run(setup, os.path.abspath("out"))
    cfg = config.load_config(setup)
    config.save_config(cfg, "out/setup.toml")      # with the default output folder, not the one of this computer
    summary = os.path.join("out", "summary.json")
    if os.path.exists(summary):
        with open(summary, encoding="utf-8") as f:
            d = json.load(f)
        d["config"] = cfg
        with open(summary, "w", encoding="utf-8") as f:
            json.dump(engine._finite(d), f, indent=2)
    if "scene" in setup:
        out["scene"] = engine.scene_info(setup["scene"], os.path.abspath("out"))
    out["setup"] = cfg
    with open("out/result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False)
    return dict(version=out["version"], kpis=figures(out))


def figures(out: dict) -> list:
    """The few numbers that the list of runs shows."""
    s = out["summary"]
    show = lambda v, unit, n=1: "none" if v is None else f"{v:,.{n}f} {unit}"           # noqa: E731
    if "coverage" in s:
        c = s["coverage"]
        return [["Area above −100 dBm", show(100 * c["coverage_rx"], "%", 0)], ["Median received power", show(c["median_rx_dbm"], "dBm")],
                ["Median SINR", show(c["median_sinr_db"], "dB")], ["Outdoor points", f"{int(c['points']):,}"]]
    links = s["links"]
    gain = sorted(v for v in (q["gain_db"] if "gain_db" in q else None if q.get("loss_db") is None else -q["loss_db"] for q in links) if v is not None)
    los = sum(bool(q["los"]) if "los" in q else q.get("state") == "LOS" for q in links)
    return [["Links", f"{len(links):,}"], ["In line of sight", f"{los:,}"], ["Median path gain", show(gain[len(gain) // 2] if gain else None, "dB")],
            ["Paths", f"{sum(q['n_paths'] for q in links):,}"]]


def prepare_map(kind: str, map_file: str | None, place: dict | None) -> dict:
    from propagon_desktop import engine
    if place:
        os.makedirs("out", exist_ok=True)
        with open("out/map.json", "w", encoding="utf-8") as f:
            f.write(download(**place))
        map_file, kind = "out/map.json", "osm"
    info = engine.scene_info({kind: map_file}, os.getcwd())
    n = len(info["buildings"])
    if place and not n:
        raise ValueError("OpenStreetMap has no buildings there. Try a larger radius or another place")
    if n > 5000 or len(info["mesh"]) > 20000:
        raise ValueError(f"this map has {n:,} buildings. The limit is 5,000: use a smaller part of it")
    return dict(outline=info)


def download(lat, lon, radius) -> str:
    """Buildings of a place: from the tiles of OpenFreeMap, with the Overpass servers as reserve."""
    from propagon_bot import tiles
    try:
        return tiles.fetch(lat, lon, radius, os.environ.get("TILES_URL") or tiles.INDEX)
    except (OSError, ValueError, KeyError, IndexError):
        traceback.print_exc()
    from propagon.scene import OVERPASS_MIRRORS, overpass_post, overpass_query
    try:
        return overpass_post(overpass_query(lat, lon, radius), url=OVERPASS_MIRRORS[0], retries=1, timeout=30)
    except (OSError, RuntimeError) as e:
        raise ValueError("the map servers do not answer right now. Try again in a few minutes") from e


def main(folder: str):
    os.chdir(folder)
    with open("job.json", encoding="utf-8") as f:
        job = json.load(f)
    limit(job["limits"]["memoryMb"], job["limits"]["fileMb"])
    os.makedirs("out", exist_ok=True)
    try:
        if job["type"] == "map":
            answer = prepare_map(job["map"]["kind"], job.get("map_file"), job.get("place"))
        else:
            graphics_card()
            answer = simulate(job["spec"], job.get("map_file"), (job.get("map") or {}).get("kind"))
        answer.update(status="done", usedMb=used_mb())
    except MemoryError:
        answer = dict(status="failed", error="It needs more memory than one run may use. Try fewer receivers, users or a smaller map.")
    except Exception as e:                         # the log keeps the details
        traceback.print_exc()
        text = str(e) or type(e).__name__
        if type(e) is not ValueError:              # ValueError is how Propagon explains a wrong setting
            text = f"{type(e).__name__}: {text}"
        answer = dict(status="failed", error=text[:1].upper() + text[1:1000])
    with open("answer.part", "w", encoding="utf-8") as f:
        json.dump(answer, f, allow_nan=False)
    os.replace("answer.part", "answer.json")


if __name__ == "__main__":
    main(sys.argv[1])
