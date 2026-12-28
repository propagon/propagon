"""Put a city library on Zenodo: join its indexes, pack its files into zips, make
the next version of a record, upload the zips, and see what the draft holds.

    python tools/zenodo_library.py join --template library_atlas-2.json \\
        --indexes ~/propagon-remake/atlas-1/index.json ~/propagon-remake/atlas-2/index.json \\
        --library atlas-3 --title "..." --doi 10.5281/zenodo.26000001 --built-with "propagon 9.3.0" \\
        --out library_atlas-3.json
    python tools/zenodo_library.py pack --index library_atlas-3.json \\
        --find ~/propagon-remake/atlas-1 ~/propagon-remake/atlas-2 --out ~/atlas-3-zenodo --prefix atlas-3
    python tools/zenodo_library.py new-version --record 25550774 --metadata zenodo_atlas-3.json
    python tools/zenodo_library.py upload --draft 26000001 --dir ~/atlas-3-zenodo --jobs 6
    python tools/zenodo_library.py status --draft 26000001 --dir ~/atlas-3-zenodo

join makes one library index of the index.json files that
tools/retrace_library.py writes: the fields of --template (licence,
attribution), the given library name, title, DOI and addresses (by default the
GitHub release of that name), and the attribution lines of the building height
data sets that the places use.

pack writes <prefix>-<continent>-partN.zip of at most --part-gb (2.5 GB), with
the places of each continent in alphabetical order. Each .pgs is checked
against the size and SHA-256 of the index first, and a zip has a temporary name
until it is complete, so a stopped run resumes. zenodo_parts.json lists the
places in each zip, and the index goes along.

new-version makes a draft of the next version of a published record (Zenodo's
REST API, which does not copy the earlier files), reserves its DOI, and sets the
fields of --metadata (title, description, version, publication_date,
related_identifiers, subjects; the date is today when not given). It prints the
address of the draft and its DOI. set-metadata sets the same fields on an
existing draft. Nothing is published: that is a click on the draft's page.

upload sends the files of --dir that the draft does not hold yet, --jobs at a
time (Zenodo limits the speed of each connection), the small ones first, into
the draft's bucket. A file already there with the same size and MD5 is skipped,
and a different one is sent again under its name, so the command resumes.
status compares the draft with --dir.

The token is read from $ZENODO_TOKEN or --token-file (default ~/.zenodo_token)
and is never printed. --api sets another server, such as
https://sandbox.zenodo.org/api for trials.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://zenodo.org/api"
RELEASES = "https://github.com/propagon/propagon/releases/download"
FIELDS = ("title", "description", "version", "publication_date", "related_identifiers", "subjects")
FULL = ("quota", "size limit", "file size", "exceed", "too large")     # the draft is full: no use trying again
_print_lock = threading.Lock()


def say(msg: str) -> None:
    with _print_lock:
        print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, flush=True)


def file_hash(path: str, algo: str = "sha256", chunk: int = 1 << 22) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------- join

def height_attribution(scenarios: dict) -> list:
    """The attribution lines of the height data sets that any place uses."""
    from propagon.atlas import heights as H
    used = {H.dataset_of(k) for e in scenarios.values() for k, v in (e.get("height_sources") or {}).items() if v}
    return [H.DATASETS[k]["attribution"] for k in H.DATASETS if k in used and H.DATASETS[k]["attribution"]]


def join(template: str, indexes: list, library: str, title: str, doi: str | None = None,
         base_url: str | None = None, index_url: str | None = None, built_with: str | None = None) -> dict:
    head = {k: v for k, v in json.load(open(template, encoding="utf-8")).items() if k != "scenarios"}
    scen = {}
    for p in indexes:
        for name, e in json.load(open(os.path.expanduser(p), encoding="utf-8"))["scenarios"].items():
            if name in scen:
                raise SystemExit(f"{name} is in more than one index")
            scen[name] = e
    base_url = (base_url or f"{RELEASES}/{library}").rstrip("/")
    attrib = list(head.get("attribution", []))
    attrib += [a for a in height_attribution(scen) if a not in attrib]
    head.update(library=library, title=title, base_url=base_url,
                index_url=index_url or f"{base_url}/library_{library}.json", doi=doi, attribution=attrib)
    if built_with:
        head["built_with"] = built_with
    head.update(n_scenarios=len(scen), total_bytes=int(sum(int(e["bytes"]) for e in scen.values())),
                scenarios=dict(sorted(scen.items())))
    return head


# --------------------------------------------------------------------- pack

def slug(text: str) -> str:
    return "-".join(text.lower().split())


def plan_parts(scenarios: dict, prefix: str, part_bytes: int) -> dict:
    """{zip name: [place names]}: per continent, the places in alphabetical
    order, a new zip when the next file would make it larger than part_bytes."""
    by_cont: dict = {}
    for name, e in scenarios.items():
        by_cont.setdefault(slug(e.get("continent") or "other"), []).append(name)
    parts = {}
    for cont in sorted(by_cont):
        groups, size = [[]], 0
        for name in sorted(by_cont[cont]):
            b = int(scenarios[name]["bytes"])
            if groups[-1] and size + b > part_bytes:
                groups.append([])
                size = 0
            groups[-1].append(name)
            size += b
        for i, g in enumerate(groups, 1):
            parts[f"{prefix}-{cont}-part{i}.zip"] = g
    return parts


def _zip_complete(path: str, files: list) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            have = {i.filename: i.file_size for i in z.infolist()}
    except (OSError, zipfile.BadZipFile):
        return False
    return have == dict(files)


def pack(index_path: str, find: list, out: str, prefix: str, part_gb: float = 2.5, check: bool = True) -> dict:
    idx = json.load(open(index_path, encoding="utf-8"))
    scen = idx["scenarios"]
    where: dict = {}
    for d in find:
        d = os.path.expanduser(d)
        for fn in os.listdir(d):
            if fn.endswith(".pgs"):
                where.setdefault(fn, []).append(os.path.join(d, fn))
    paths, bad = {}, []
    for name, e in sorted(scen.items()):
        ok = None
        for p in where.get(e["file"], []):
            if os.path.getsize(p) == int(e["bytes"]) and (not check or file_hash(p) == e["sha256"]):
                ok = p
                break
        if ok:
            paths[name] = ok
        else:
            bad.append(name)
    if bad:
        raise SystemExit(f"{len(bad)} files not found with the size and SHA-256 of the index: {', '.join(bad[:10])}")
    out = os.path.expanduser(out)
    os.makedirs(out, exist_ok=True)
    parts = plan_parts(scen, prefix, int(part_gb * 1e9))
    for zname, names in parts.items():
        dst = os.path.join(out, zname)
        files = [(scen[n]["file"], int(scen[n]["bytes"])) for n in names]
        if _zip_complete(dst, files):
            say(f"[have] {zname}")
            continue
        tmp = dst + ".part"
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for n in names:
                z.write(paths[n], arcname=scen[n]["file"])
        os.replace(tmp, dst)
        say(f"[zip] {zname}: {len(names)} places, {os.path.getsize(dst) / 1e9:.2f} GB")
    with open(os.path.join(out, "zenodo_parts.json"), "w", encoding="utf-8") as f:
        json.dump(parts, f, indent=1)
        f.write("\n")
    with open(index_path, "rb") as src, open(os.path.join(out, os.path.basename(index_path)), "wb") as dst:
        dst.write(src.read())
    total = sum(os.path.getsize(os.path.join(out, z)) for z in parts)
    say(f"packed {len(scen)} places in {len(parts)} zips, {total / 1e9:.2f} GB; with zenodo_parts.json and "
        f"{os.path.basename(index_path)}: {len(parts) + 2} files")
    return parts


# ------------------------------------------------------------------ the API

class Zenodo:
    def __init__(self, token: str, api: str = API, timeout: float = 900.0):
        self._token = token
        self.api = api.rstrip("/")
        self.timeout = timeout

    def __repr__(self) -> str:                      # never show the token
        return f"Zenodo({self.api!r})"

    def request(self, method: str, path: str, body=None, data=None, headers=None, size=None):
        h = {"Authorization": f"Bearer {self._token}", "Accept": "application/json"}
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        if size is not None:
            h["Content-Length"] = str(size)
        h.update(headers or {})
        url = path if path.startswith("http") else self.api + path
        req = urllib.request.Request(url, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as exc:
            text = exc.read().decode("utf-8", "replace")[:800]
            raise RuntimeError(f"{method} {urllib.parse.urlparse(url).path}: HTTP {exc.code}: {text}") from None
        return json.loads(raw) if raw.strip() else {}

    def new_version(self, record) -> dict:
        return self.request("POST", f"/records/{record}/versions")

    def reserve_doi(self, draft) -> dict:
        return self.request("POST", f"/records/{draft}/draft/pids/doi")

    def draft(self, draft) -> dict:
        return self.request("GET", f"/records/{draft}/draft")

    def update_draft(self, draft, doc: dict) -> dict:
        keep = {k: doc[k] for k in ("access", "files", "metadata", "pids", "custom_fields") if k in doc}
        return self.request("PUT", f"/records/{draft}/draft", body=keep)

    def files(self, draft) -> dict:
        return {e["key"]: e for e in self.request("GET", f"/records/{draft}/draft/files").get("entries", [])}

    def bucket(self, draft) -> str | None:
        """The draft's file bucket (Zenodo's older API), or None."""
        try:
            return (self.request("GET", f"/deposit/depositions/{draft}").get("links") or {}).get("bucket")
        except RuntimeError:
            return None

    def put_rdm(self, draft, key: str, path: str, entry: dict | None, progress=None) -> tuple:
        """Send one file in three steps (start, content, commit) when there is no bucket."""
        q = f"/records/{draft}/draft/files"
        k = urllib.parse.quote(key)
        if entry is not None and entry.get("status") == "completed":
            self.request("DELETE", f"{q}/{k}")             # a different file under this name: send it again
            entry = None
        if entry is None:
            self.request("POST", q, body=[{"key": key}])
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            reader = _Reader(f, size, progress)
            self.request("PUT", f"{q}/{k}/content", data=reader, size=size,
                         headers={"Content-Type": "application/octet-stream"})
        got = self.request("POST", f"{q}/{k}/commit")
        return (got.get("checksum") or "").split(":")[-1], reader.md5.hexdigest()

    def put(self, bucket: str, key: str, path: str, progress=None) -> tuple:
        """Send one file into the bucket (a file of that name is replaced): (MD5 on Zenodo, MD5 sent)."""
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            reader = _Reader(f, size, progress)
            got = self.request("PUT", f"{bucket.rstrip('/')}/{urllib.parse.quote(key)}", data=reader, size=size,
                               headers={"Content-Type": "application/octet-stream"})
        return (got.get("checksum") or "").split(":")[-1], reader.md5.hexdigest()


class _Reader:
    """A file that hashes what is read and reports progress."""

    def __init__(self, f, size: int, progress=None):
        self.f, self.size, self.progress, self.done = f, size, progress, 0
        self.md5 = hashlib.md5()

    def read(self, n: int = -1) -> bytes:
        b = self.f.read(n if n and n > 0 else 1 << 20)
        self.md5.update(b)
        self.done += len(b)
        if self.progress:
            self.progress(self.done, self.size)
        return b


def read_token(token_file: str | None) -> str:
    tok = os.environ.get("ZENODO_TOKEN", "").strip()
    if not tok:
        p = os.path.expanduser(token_file or "~/.zenodo_token")
        if os.path.exists(p):
            tok = open(p, encoding="utf-8").read().strip()
    if not tok:
        raise SystemExit("no token: set ZENODO_TOKEN or give --token-file")
    return tok


def apply_metadata(doc: dict, meta: dict) -> dict:
    """Set the FIELDS of meta on a draft as the REST API returns it; the date is today unless given."""
    md = doc.setdefault("metadata", {})
    for k in FIELDS:
        if k in meta:
            md[k] = meta[k]
    if "publication_date" not in meta:
        md["publication_date"] = _dt.date.today().isoformat()
    return doc


def describe(doc: dict, api: str, n_files: int) -> str:
    rid = doc.get("id")
    html = (doc.get("links") or {}).get("self_html") or f"{api.rsplit('/api', 1)[0]}/uploads/{rid}"
    doi = ((doc.get("pids") or {}).get("doi") or {}).get("identifier", "")
    md = doc.get("metadata", {})
    return (f"draft {rid}: {html}  DOI {doi or '(none reserved)'}; title {md.get('title')!r}; "
            f"version {md.get('version')!r}; date {md.get('publication_date')}; files in it: {n_files}")


def new_version(z: Zenodo, record, meta: dict | None, draft=None) -> dict:
    if draft is None:
        doc = z.new_version(record)
        draft = doc["id"]
        say(f"draft {draft} made as the next version of record {record}")
    doc = z.draft(draft)
    if not ((doc.get("pids") or {}).get("doi") or {}).get("identifier"):
        z.reserve_doi(draft)
        doc = z.draft(draft)
    if meta:
        z.update_draft(draft, apply_metadata(doc, meta))
        doc = z.draft(draft)
    say(describe(doc, z.api, len(z.files(draft))))
    return doc


# ------------------------------------------------------------------- upload

def local_files(folder: str) -> dict:
    folder = os.path.expanduser(folder)
    return {fn: os.path.join(folder, fn) for fn in sorted(os.listdir(folder))
            if not fn.endswith(".part") and not fn.startswith(".") and os.path.isfile(os.path.join(folder, fn))}


def compare(remote: dict, local: dict, md5: bool = True) -> dict:
    """{name: 'ok' | 'missing' | 'incomplete' | 'different' | 'extra'}."""
    out = {}
    for k, p in local.items():
        e = remote.get(k)
        if e is None:
            out[k] = "missing"
        elif e.get("status", "completed") != "completed":
            out[k] = "incomplete"
        elif int(e.get("size") or -1) != os.path.getsize(p):
            out[k] = "different"
        elif md5 and (e.get("checksum") or "").split(":")[-1] != file_hash(p, "md5"):
            out[k] = "different"
        else:
            out[k] = "ok"
    for k in remote:
        if k not in local:
            out[k] = "extra"
    return out


def upload(z: Zenodo, draft, folder: str, jobs: int = 4, tries: int = 4, wait: float = 30.0) -> int:
    local = local_files(folder)
    state = compare(z.files(draft), local)
    # the index and the list of zips first, then the largest zips (the last ones do not hold up the end)
    todo = sorted((k for k, s in state.items() if s in ("missing", "incomplete", "different")),
                  key=lambda k: (not k.endswith(".json"), -os.path.getsize(local[k]), k))
    extra = [k for k, s in state.items() if s == "extra"]
    say(f"draft {draft}: {sum(1 for s in state.values() if s == 'ok')} files already there, {len(todo)} to send "
        f"({sum(os.path.getsize(local[k]) for k in todo) / 1e9:.2f} GB), {jobs} at a time"
        + (f"; in the draft but not in the folder: {', '.join(extra)}" if extra else ""))
    if not todo:
        return 0
    bucket = z.bucket(draft)
    say("sending into the draft's bucket" if bucket else "no bucket: sending each file in three steps")

    def one(key: str) -> str:
        path, size = local[key], os.path.getsize(local[key])
        last = [time.time()]

        def progress(done, total):
            if time.time() - last[0] > 600:
                last[0] = time.time()
                say(f"  {key}: {100 * done / total:.0f} % of {total / 1e9:.2f} GB")
        for attempt in range(1, tries + 1):
            t0 = time.time()
            try:
                if bucket:
                    got, sent = z.put(bucket, key, path, progress)
                else:
                    got, sent = z.put_rdm(draft, key, path, z.files(draft).get(key), progress)
                if got and got != sent:
                    raise RuntimeError(f"MD5 on Zenodo {got} differs from the one sent {sent}")
                dt = max(time.time() - t0, 1e-3)
                say(f"[sent] {key}: {size / 1e9:.2f} GB in {dt / 60:.1f} min ({size / dt / 1e6:.2f} MB/s)")
                return "sent"
            except Exception as exc:  # noqa: BLE001 - try again, then report
                say(f"[try {attempt}/{tries} failed] {key}: {type(exc).__name__}: {exc}")
                if any(w in str(exc).lower() for w in FULL):
                    return "quota"
                if attempt < tries:
                    time.sleep(min(600.0, wait * 2 ** attempt))
        return "failed"

    results = {}
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = {pool.submit(one, k): k for k in todo}
        for f in as_completed(futs):
            results[futs[f]] = f.result()
    bad = {k: r for k, r in results.items() if r != "sent"}
    say(f"sent {len(results) - len(bad)} of {len(todo)}" + (f"; not sent: {bad}" if bad else ""))
    if "quota" in bad.values():
        say("the draft is full: ask Zenodo for more space, then run the same command again")
    return 0 if not bad else 1


def status(z: Zenodo, draft, folder: str) -> int:
    state = compare(z.files(draft), local_files(folder))
    for k in sorted(state):
        say(f"{state[k]:>10}  {k}")
    mine = [s for s in state.values() if s != "extra"]
    say(f"{mine.count('ok')} of {len(mine)} files of the folder are in the draft")
    return 0 if mine.count("ok") == len(mine) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("join")
    j.add_argument("--template", required=True, help="an earlier library index: licence, attribution")
    j.add_argument("--indexes", nargs="+", required=True)
    j.add_argument("--library", required=True)
    j.add_argument("--title", required=True)
    j.add_argument("--doi")
    j.add_argument("--base-url")
    j.add_argument("--index-url")
    j.add_argument("--built-with")
    j.add_argument("--out", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--index", required=True)
    p.add_argument("--find", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--part-gb", type=float, default=2.5)
    p.add_argument("--no-check", action="store_true", help="check sizes only, not SHA-256")
    for name in ("new-version", "set-metadata", "upload", "status"):
        q = sub.add_parser(name)
        q.add_argument("--api", default=API)
        q.add_argument("--token-file")
        if name == "new-version":
            q.add_argument("--record", required=True, help="the published record to make the next version of")
        else:
            q.add_argument("--draft", required=True)
        if name in ("new-version", "set-metadata"):
            q.add_argument("--metadata", required=name == "set-metadata", help="JSON with the fields to set")
        if name in ("upload", "status"):
            q.add_argument("--dir", required=True)
        if name == "upload":
            q.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    if a.cmd == "join":
        doc = join(a.template, a.indexes, a.library, a.title, a.doi, a.base_url, a.index_url, a.built_with)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
            f.write("\n")
        say(f"{a.out}: {doc['n_scenarios']} places, {doc['total_bytes'] / 1e9:.2f} GB")
        return 0
    if a.cmd == "pack":
        pack(a.index, a.find, a.out, a.prefix, a.part_gb, check=not a.no_check)
        return 0
    z = Zenodo(read_token(a.token_file), a.api)
    meta = json.load(open(a.metadata, encoding="utf-8")) if getattr(a, "metadata", None) else None
    if a.cmd == "new-version":
        new_version(z, a.record, meta)
        return 0
    if a.cmd == "set-metadata":
        new_version(z, None, meta, draft=a.draft)
        return 0
    if a.cmd == "upload":
        return upload(z, a.draft, a.dir, a.jobs)
    return status(z, a.draft, a.dir)


if __name__ == "__main__":
    sys.exit(main())
