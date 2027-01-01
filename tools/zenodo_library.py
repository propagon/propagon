"""Put a city library on Zenodo: join its indexes, pack its files into zips, make
a record or its next version, upload the zips, and see what the draft holds.

    python tools/zenodo_library.py join --template library_atlas-2.json \\
        --indexes ~/propagon-remake/atlas-1/index.json ~/propagon-remake/atlas-2/index.json \\
        --library atlas-3 --title "..." --doi 10.5281/zenodo.26000001 --built-with "propagon 9.3.0" \\
        --out library_atlas-3.json
    python tools/zenodo_library.py pack --index library_atlas-3.json \\
        --find ~/propagon-remake/atlas-1 ~/propagon-remake/atlas-2 --out ~/atlas-3-zenodo --prefix atlas-3
    python tools/zenodo_library.py new-version --record 25550774 --metadata tools/zenodo/atlas-3.json
    python tools/zenodo_library.py upload --draft 26000001 --dir ~/atlas-3-zenodo --jobs 6
    python tools/zenodo_library.py status --draft 26000001 --dir ~/atlas-3-zenodo
    python tools/zenodo_library.py split --draft 26000001 --dir ~/atlas-3-zenodo --aside ~/atlas-3-zenodo-big

A library of another kind gets a record of its own. The draft comes first here,
so that the index can name its DOI:

    python tools/zenodo_library.py new-record --metadata tools/zenodo/sat-1.json
    python tools/zenodo_library.py pack --index library_sat-1.json --find ~/sat-1 --out ~/sat-1-zenodo \\
        --prefix sat-1 --doi 10.5281/zenodo.26000002

join makes one library index of the index.json files that
tools/retrace_library.py writes: the fields of --template (licence,
attribution), the given library name, title, DOI and addresses (by default the
GitHub release of that name), and the attribution lines of the building height
data sets that the places use.

pack writes <prefix>-<continent>-partN.zip of at most --part-gb (2.5 GB), with
the places of each continent in alphabetical order. Each .pgs is checked
against the size and SHA-256 of the index first, and a zip has a temporary name
until it is complete, so a stopped run resumes. zenodo_parts.json lists the
places in each zip, and the index goes along, with the DOI of --doi if given.

new-version makes a draft of the next version of a published record (Zenodo's
REST API, which does not copy the earlier files) and sets the fields of
--metadata through the deposit API (title, description, version,
publication_date, keywords, related: identifier, relation, scheme,
resource_type; creators, license, upload_type, access_right, language, method;
the other fields stay). It prints the address of the draft and its DOI
(Zenodo's DOI of a record is 10.5281/zenodo.<id>). new-record makes the draft of
a new record in the same way, set-metadata sets the fields on an existing draft,
and show prints what Zenodo holds about it. Nothing is published: that is a
click on the draft's page.

    python tools/zenodo_library.py correct --record 25701175 --metadata tools/zenodo/atlas-3.json

correct sets the fields of --metadata on a published record, which keeps its
files and its DOI. It says which fields change, and throws the edit away if
another field would change too. The new text waits on the record's page until it
is published there, or by the same command with --publish.

upload sends the files of --dir that the draft does not hold yet, --jobs at a
time (Zenodo limits the speed of each connection), the index and the list of
zips first and then the largest zips, into the draft's bucket. A file already
there with the same size and MD5 is skipped, and a different one is sent again
under its name, so the command resumes. It says first how much the draft may
hold (Manage storage on the draft's page sets that). status compares the draft
with --dir.

split cuts the zips of --dir that the draft does not hold complete yet into zips
of at most --part-gb (1 GB), <zip>a.zip, <zip>b.zip, ..., with the places in the
same order. Zenodo's connections are slow and can break, and a broken upload
starts again from the beginning, so smaller zips lose less. The zips that were
cut go to --aside, zenodo_parts.json is written again, and --skip leaves the
named zips as they are (those being sent). Run upload again afterwards.

The token is read from $ZENODO_TOKEN or --token-file (default ~/.zenodo_token)
and is never printed. --api sets another server, such as
https://sandbox.zenodo.org/api for trials.
"""
from __future__ import annotations

import argparse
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
    """{zip name: [place names]}: per continent or world, the places in alphabetical
    order, a new zip when the next file would make it larger than part_bytes."""
    by_cont: dict = {}
    for name, e in scenarios.items():
        by_cont.setdefault(slug(e.get("continent") or e.get("world") or "other"), []).append(name)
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


def pack(index_path: str, find: list, out: str, prefix: str, part_gb: float = 2.5, check: bool = True,
         doi: str | None = None) -> dict:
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
        dst.write((json.dumps(dict(idx, doi=doi), indent=1) + "\n").encode() if doi else src.read())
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

    def new_record(self) -> dict:
        return self.request("POST", "/deposit/depositions", body={})

    def new_version(self, record) -> dict:
        return self.request("POST", f"/records/{record}/versions")

    def draft(self, draft) -> dict:
        return self.request("GET", f"/records/{draft}/draft")

    def deposition(self, draft) -> dict:
        return self.request("GET", f"/deposit/depositions/{draft}")

    def put_deposition(self, draft, md: dict) -> dict:
        return self.request("PUT", f"/deposit/depositions/{draft}", body={"metadata": md})

    def files(self, draft) -> dict:
        return {e["key"]: e for e in self.request("GET", f"/records/{draft}/draft/files").get("entries", [])}

    def bucket(self, draft) -> str | None:
        """The draft's file bucket (the deposit API), or None."""
        try:
            return (self.deposition(draft).get("links") or {}).get("bucket")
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

    def quota(self, bucket: str | None) -> tuple:
        """(bytes the draft may hold, bytes it holds) from its bucket, or (None, None)."""
        if not bucket:
            return None, None
        try:
            b = self.request("GET", bucket)
        except RuntimeError:
            return None, None
        return b.get("quota_size"), b.get("size")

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


FIELDS = ("title", "description", "version", "publication_date", "keywords", "creators", "license", "upload_type",
          "access_right", "language", "method")


def deposit_metadata(md: dict, meta: dict) -> dict:
    """The deposit API's metadata of a draft with the fields of meta set: those of
    ``FIELDS`` (creators: name, affiliation, orcid; license: Zenodo's id, such as
    "odc-odbl") and related (identifier, relation such as isSupplementTo, scheme,
    resource_type). The other fields stay; fields that are only shown are left out."""
    md = {k: v for k, v in md.items() if k not in ("doi", "prereserve_doi", "doi_url")}
    if isinstance(md.get("license"), dict):
        md["license"] = md["license"].get("id")
    for k in FIELDS:
        if k in meta:
            md[k] = meta[k]
    if "related" in meta:
        md["related_identifiers"] = [{k: r[k] for k in ("identifier", "relation", "resource_type", "scheme") if k in r}
                                     for r in meta["related"]]
    return md


def doi_of(dep: dict) -> str:
    """The DOI of a draft: the one reserved, else the one Zenodo gives it on publishing."""
    pre = (dep.get("metadata") or {}).get("prereserve_doi") or {}
    return (pre.get("doi") if isinstance(pre, dict) else "") or f"10.5281/zenodo.{dep.get('id') or dep.get('record_id')}"


def describe(z: Zenodo, draft) -> str:
    dep = z.deposition(draft)
    md = dep.get("metadata") or {}
    html = (dep.get("links") or {}).get("html") or f"{z.api.rsplit('/api', 1)[0]}/uploads/{draft}"
    return (f"draft {draft}: {html}  DOI {doi_of(dep)}; state {dep.get('state')!r}, submitted "
            f"{dep.get('submitted')!r}; title {md.get('title')!r}; version {md.get('version')!r}; date "
            f"{md.get('publication_date')}; files in it: {len(z.files(draft))}")


def set_fields(z: Zenodo, draft, meta: dict) -> None:
    dep = z.deposition(draft)
    if dep.get("submitted") and dep.get("state") == "done":
        raise SystemExit(f"{draft} is published: use correct --record {draft}")
    z.put_deposition(draft, deposit_metadata(dep.get("metadata") or {}, meta))


def new_record(z: Zenodo, meta: dict) -> None:
    draft = z.new_record()["id"]
    say(f"draft {draft} made as a new record")
    set_fields(z, draft, meta)
    show(z, draft)


def new_version(z: Zenodo, record, meta: dict | None, draft=None) -> None:
    if draft is None:
        draft = z.new_version(record)["id"]
        say(f"draft {draft} made as the next version of record {record}")
    if meta:
        set_fields(z, draft, meta)
    say(describe(z, draft))


RDM = {"Accept": "application/vnd.inveniordm.v1+json"}       # the records API as it stores a record
STORED = dict(keywords="subjects", license="rights", upload_type="resource_type", language="languages",
              method="additional_descriptions", related="related_identifiers")       # our field: its name there


def changed_fields(pub: dict, new: dict) -> list:
    """The fields in which the open edit ``new`` of a published record differs from its public page ``pub``."""
    a, b = pub["metadata"], new["metadata"]
    out = sorted(k for k in {*a, *b} if a.get(k) != b.get(k))
    out += ["doi"] * (pub["pids"]["doi"]["identifier"] != new["pids"]["doi"]["identifier"])
    return out + ["access"] * (pub["access"]["record"] != new["access"]["record"])


def correct(z: Zenodo, record, meta: dict, publish: bool = False) -> int:
    """Set the fields of ``meta`` on a published record. If a field that ``meta`` does not name, the DOI or the access
    would change as well, the edit is thrown away. An edit that is open already, for example on the record's page, is
    left alone if it holds other changes."""
    page, act = f"/records/{record}", f"/deposit/depositions/{record}/actions/"
    named = {STORED.get(k, k) for k in meta}
    pub, dep = z.request("GET", page, headers=RDM), z.deposition(record)
    if dep.get("state") == "inprogress":
        other = [k for k in changed_fields(pub, z.request("GET", page + "/draft", headers=RDM)) if k not in named]
        if other:
            raise SystemExit(f"record {record} has an open edit that also changes {', '.join(other)}: "
                             "publish or discard it on its page first")
    else:
        dep = z.request("POST", act + "edit")
    old = dep.get("metadata") or {}
    z.put_deposition(record, dict(deposit_metadata(old, meta), doi=old.get("doi")))
    new = z.request("GET", page + "/draft", headers=RDM)
    changed, errors = changed_fields(pub, new), new.get("errors")
    other = [k for k in changed if k not in named]
    if other or errors or not changed:
        z.request("POST", act + "discard")
    if other or errors:
        why = [f"{', '.join(other)} would change too"] * bool(other) + [f"errors {errors}"] * bool(errors)
        raise SystemExit(f"record {record} is left as it is: {'; '.join(why)}")
    if not changed:
        say(f"record {record} has these texts already")
        return 0
    say(f"record {record}: the edit changes {', '.join(changed)}")
    if publish:
        z.request("POST", act + "publish")
        say("the new text is public")
    else:
        say(f"not public yet: look at it on {z.api.rsplit('/api', 1)[0]}/uploads/{record} and publish it there, "
            "or run this again with --publish")
    return 0


def files_summary(files) -> dict:
    """A draft's ``files`` in short: Zenodo gives a dict while the draft is empty, and a list of the files once it
    holds some."""
    if isinstance(files, dict):
        return {k: v for k, v in files.items() if k != "entries"}
    files = [f for f in files or [] if isinstance(f, dict)]
    return dict(count=len(files), bytes=sum(int(f.get("filesize") or f.get("size") or 0) for f in files))


def show(z: Zenodo, draft) -> None:
    """What the two APIs say about a draft, without the token."""
    doc, dep = z.draft(draft), z.deposition(draft)
    say(f"records API: keys {sorted(doc)}; status {doc.get('status')!r}; pids {json.dumps(doc.get('pids'))}; "
        f"files {json.dumps(files_summary(doc.get('files')))}")
    md = dep.get("metadata") or {}
    room, held = z.quota((dep.get("links") or {}).get("bucket"))
    say(f"deposit API: state {dep.get('state')!r}; submitted {dep.get('submitted')!r}; bucket "
        f"{'yes' if (dep.get('links') or {}).get('bucket') else 'no'}; prereserve_doi "
        f"{json.dumps(md.get('prereserve_doi'))}; metadata keys {sorted(md)}")
    say("fields: " + json.dumps({k: md.get(k) for k in ("upload_type", "access_right", "license", "language", "creators",
                                                        "keywords", "related_identifiers")}, ensure_ascii=False))
    if room:
        say(f"storage: the draft may hold {room / 1e9:.1f} GB and holds {(held or 0) / 1e9:.1f} GB")
    say(describe(z, draft))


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


def _groups(names: list, scenarios: dict, part_bytes: int) -> list:
    """The places in order, a new group when the next file would make it larger than part_bytes."""
    groups, size = [[]], 0
    for name in names:
        b = int(scenarios[name]["bytes"])
        if groups[-1] and size + b > part_bytes:
            groups.append([])
            size = 0
        groups[-1].append(name)
        size += b
    return groups


def _copy_members(src: str, dst: str, files: list) -> None:
    """A stored zip ``dst`` with the members ``files`` of the zip ``src``, under a temporary name until it is
    complete. Reading checks each member's CRC."""
    tmp = dst + ".part"
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zo:
        for fn in files:
            info = zi.getinfo(fn)
            out = zipfile.ZipInfo(fn, date_time=info.date_time)
            out.compress_type, out.external_attr = zipfile.ZIP_STORED, info.external_attr
            with zi.open(info) as r, zo.open(out, "w", force_zip64=info.file_size > 0x7FFFFFFF) as w:
                for b in iter(lambda: r.read(1 << 22), b""):
                    w.write(b)
    os.replace(tmp, dst)


def split(z: Zenodo, draft, folder: str, aside: str, part_gb: float = 1.0, skip=()) -> dict:
    """Cut the zips of ``folder`` that the draft does not hold complete into zips of at most ``part_gb``;
    returns the new {zip name: [place names]}, which is also written to zenodo_parts.json."""
    folder, aside = os.path.expanduser(folder), os.path.expanduser(aside)
    with open(os.path.join(folder, "zenodo_parts.json"), encoding="utf-8") as f:
        parts = json.load(f)
    index = [fn for fn in os.listdir(folder) if fn.startswith("library_") and fn.endswith(".json")]
    if len(index) != 1:
        raise SystemExit(f"{folder} should hold one library index (library_*.json), not {len(index)}")
    with open(os.path.join(folder, index[0]), encoding="utf-8") as f:
        scen = json.load(f)["scenarios"]
    keep = {k for k, s in compare(z.files(draft), local_files(folder)).items() if s == "ok"} | set(skip)
    new, cut = {}, []
    for zname, names in parts.items():
        groups = _groups(names, scen, int(part_gb * 1e9))
        if zname in keep or len(groups) == 1:
            new[zname] = names
            continue
        if len(groups) > 26:
            raise SystemExit(f"{zname} would need {len(groups)} zips: give a larger --part-gb")
        src = os.path.join(folder, zname)
        src = src if os.path.exists(src) else os.path.join(aside, zname)          # cut before, and moved
        for i, g in enumerate(groups):
            sub = f"{zname[:-4]}{chr(ord('a') + i)}.zip"
            files = [(scen[n]["file"], int(scen[n]["bytes"])) for n in g]
            dst = os.path.join(folder, sub)
            if not _zip_complete(dst, files):
                _copy_members(src, dst, [f for f, _ in files])
                if not _zip_complete(dst, files):
                    raise SystemExit(f"{sub} came out wrong")
            new[sub] = g
            say(f"[zip] {sub}: {len(g)} places, {os.path.getsize(dst) / 1e9:.2f} GB")
        if os.path.dirname(src) == folder:
            os.makedirs(aside, exist_ok=True)
            os.replace(src, os.path.join(aside, zname))
        cut.append(zname)
    with open(os.path.join(folder, "zenodo_parts.json"), "w", encoding="utf-8") as f:
        json.dump(new, f, indent=1)
        f.write("\n")
    say(f"cut {len(cut)} zips into smaller ones (moved to {aside})" if cut else "no zip to cut")
    say(f"{len(new)} zips and 2 lists in {folder}: {len(new) + 2} files")
    return new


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
    room, held = z.quota(bucket)
    if room:
        need = sum(os.path.getsize(p) for k, p in local.items() if state[k] != "ok")
        say(f"the draft may hold {room / 1e9:.1f} GB and holds {(held or 0) / 1e9:.1f} GB; "
            f"{need / 1e9:.1f} GB to send")
        if (held or 0) + need > room:
            say("not everything fits: give the draft more storage on its page (Manage storage), "
                "then run the same command again")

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
    p.add_argument("--doi", help="write this DOI into the copy of the index")
    for name in ("new-record", "new-version", "set-metadata", "correct", "show", "upload", "status", "split"):
        q = sub.add_parser(name)
        q.add_argument("--api", default=API)
        q.add_argument("--token-file")
        if name == "new-version":
            q.add_argument("--record", required=True, help="the published record to make the next version of")
        elif name == "correct":
            q.add_argument("--record", required=True, help="the published record whose text changes")
            q.add_argument("--publish", action="store_true", help="make the new text public")
        elif name != "new-record":
            q.add_argument("--draft", required=True)
        if name in ("new-record", "new-version", "set-metadata", "correct"):
            q.add_argument("--metadata", required=name != "new-version", help="JSON with the fields to set")
        if name in ("upload", "status", "split"):
            q.add_argument("--dir", required=True)
        if name == "split":
            q.add_argument("--aside", required=True, help="where the zips that were cut go")
            q.add_argument("--part-gb", type=float, default=1.0)
            q.add_argument("--skip", nargs="*", default=[], help="zips to leave as they are")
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
        pack(a.index, a.find, a.out, a.prefix, a.part_gb, check=not a.no_check, doi=a.doi)
        return 0
    z = Zenodo(read_token(a.token_file), a.api)
    meta = json.load(open(a.metadata, encoding="utf-8")) if getattr(a, "metadata", None) else None
    if a.cmd == "new-record":
        new_record(z, meta)
        return 0
    if a.cmd == "new-version":
        new_version(z, a.record, meta)
        return 0
    if a.cmd == "set-metadata":
        new_version(z, None, meta, draft=a.draft)
        return 0
    if a.cmd == "correct":
        return correct(z, a.record, meta, a.publish)
    if a.cmd == "show":
        show(z, a.draft)
        return 0
    if a.cmd == "upload":
        return upload(z, a.draft, a.dir, a.jobs)
    if a.cmd == "split":
        split(z, a.draft, a.dir, a.aside, a.part_gb, a.skip)
        return 0
    return status(z, a.draft, a.dir)


if __name__ == "__main__":
    sys.exit(main())
