"""Every finished run is kept: its settings, what the window showed, and its files when they are small.

One folder per run holds ``about.json`` (for the list), ``run.json.gz`` (settings and result),
``picture.jpg`` (the map as it looked) and ``files/``. The oldest runs go first when there are
too many; runs that the user keeps are never removed by the app."""
from __future__ import annotations

import base64
import gzip
import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

MOST_RUNS = 300
MOST_BYTES = 2_000_000_000
FILES_UP_TO = 60_000_000


def _size(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


class History:
    def __init__(self, folder):
        self.root, self._lock, self._about = Path(folder), threading.Lock(), None

    def _load(self) -> dict:
        if self._about is None:
            self._about = {}
            for f in self.root.glob("*/about.json"):
                try:
                    a = json.loads(f.read_text(encoding="utf-8"))
                    self._about[a["id"]] = a
                except (OSError, ValueError, KeyError):
                    continue                       # written halfway when the computer went off
        return self._about

    def _folder(self, run) -> Path:
        if run not in self._load():
            raise ValueError("this run is not there any more")
        return self.root / run

    def _write(self, about):
        f = self.root / about["id"] / "about.json"
        new = f.with_suffix(".new")
        new.write_text(json.dumps(about), encoding="utf-8")
        new.replace(f)

    def add(self, group, key, title, settings, result, files=None) -> str:
        """``settings``: what the form or the setup held, enough to run it again."""
        with self._lock:
            runs = self._load()
            run = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
            d = self.root / run
            d.mkdir(parents=True)
            with gzip.open(d / "run.json.gz", "wt", encoding="utf-8", compresslevel=5) as f:
                json.dump(dict(settings=settings, result=result), f, allow_nan=False)
            if files and _size(Path(files)) <= FILES_UP_TO:
                shutil.copytree(files, d / "files")
            about = dict(id=run, group=group, key=key, title=title, name="", keep=False, time=time.time(),
                         seconds=result.get("seconds", 0), version=result.get("version", ""), kpis=result.get("kpis", [])[:3],
                         bytes=_size(d))
            self._write(about)
            runs[run] = about
            self._tidy()
            return run

    def _tidy(self):
        loose = sorted((a for a in self._load().values() if not a["keep"]), key=lambda a: a["time"])
        total = sum(a["bytes"] for a in self._load().values())
        while len(loose) > MOST_RUNS or (total > MOST_BYTES and len(loose) > 1):
            a = loose.pop(0)
            total -= a["bytes"]
            self._drop(a["id"])

    def _drop(self, run):
        shutil.rmtree(self.root / run, ignore_errors=True)
        self._load().pop(run, None)

    def list(self) -> list:
        with self._lock:
            return sorted(self._load().values(), key=lambda a: -a["time"])

    def get(self, run) -> dict:
        d = self._folder(run)
        with gzip.open(d / "run.json.gz", "rt", encoding="utf-8") as f:
            data = json.load(f)
        pic = d / "picture.jpg"
        return dict(self._load()[run], **data, files=(d / "files").is_dir(),
                    picture="data:image/jpeg;base64," + base64.b64encode(pic.read_bytes()).decode() if pic.exists() else None)

    def files(self, run) -> Path | None:
        d = self._folder(run) / "files"
        return d if d.is_dir() else None

    def picture(self, run, data):
        m = re.fullmatch(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)", data)
        if m:
            (self._folder(run) / "picture.jpg").write_bytes(base64.b64decode(m[1]))

    def change(self, run, name=None, keep=None):
        with self._lock:
            self._folder(run)
            a = self._load()[run]
            if name is not None:
                a["name"] = str(name).strip()[:80]
            if keep is not None:
                a["keep"] = bool(keep)
            self._write(a)

    def remove(self, runs):
        with self._lock:
            for r in runs:
                if r in self._load():
                    self._drop(r)
