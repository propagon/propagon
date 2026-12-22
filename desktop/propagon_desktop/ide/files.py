"""The project folder and the open files of the Code workspace."""
from __future__ import annotations

import json
import os
from pathlib import Path

SKIP = {"__pycache__", "node_modules", "venv", "env", "build", "dist"}
MOST = 3000                                        # entries of the folder in the window
TEXT = 2_000_000                                   # bytes of a file that the editor opens


class Files:
    """Reads and writes only what the user opened: the project folder and files chosen in a dialog."""

    def __init__(self, session: Path):
        self._session, self.root, self._allowed, self._look = Path(session), None, set(), set()
        try:
            self._saved = json.loads(self._session.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._saved = {}
        if self._saved.get("folder") and Path(self._saved["folder"]).is_dir():
            self.root = Path(self._saved["folder"])
        for t in self._saved.get("tabs", []):
            if t.get("path"):
                self._allowed.add(Path(t["path"]))

    # what was open the last time, with text that was never saved
    def session(self) -> dict:
        tabs = []
        for t in self._saved.get("tabs", []):
            if t.get("path") and t.get("code") is None:
                try:
                    t = {**t, **self.read(t["path"])}
                except (OSError, ValueError):
                    continue
                t["code"], t["edited"] = t.pop("text"), False
            else:
                t = {**t, "edited": True}
            tabs.append(t)
        return dict(folder=self.tree(), tabs=tabs, active=self._saved.get("active", 0))

    def keep(self, tabs, active):
        self._saved = dict(folder=str(self.root) if self.root else None, tabs=tabs, active=active)
        self._session.parent.mkdir(parents=True, exist_ok=True)
        new = self._session.with_suffix(".new")
        new.write_text(json.dumps(self._saved), encoding="utf-8")
        os.replace(new, self._session)

    def open_folder(self, folder):
        self.root = Path(folder) if folder else None
        return self.tree()

    def tree(self):
        if not self.root or not self.root.is_dir():
            return None
        out = []

        def walk(d, depth):
            try:
                entries = sorted(os.scandir(d), key=lambda e: (not e.is_dir(), e.name.lower()))
            except OSError:
                return
            for e in entries:
                if len(out) >= MOST:
                    return
                if e.name.startswith(".") or e.name in SKIP or e.name.endswith(".pyc"):
                    continue
                folder = e.is_dir(follow_symlinks=False)
                out.append(dict(path=e.path, name=e.name, depth=depth, folder=folder))
                if folder and depth < 8:
                    walk(e.path, depth + 1)
        walk(self.root, 0)
        return dict(path=str(self.root), name=self.root.name or str(self.root), entries=out)

    def allow(self, path, look=False):
        """``look``: only to read, such as the source of a library that a jump led to."""
        (self._look if look else self._allowed).add(Path(path))

    def _check(self, path, write):
        p = Path(path)
        inside = self.root and self.root.resolve() in p.resolve().parents
        if not (inside or p in self._allowed or (not write and p in self._look)):
            raise ValueError("open this file or its folder first")
        return p

    def read(self, path):
        p = self._check(path, False)
        if p.stat().st_size > TEXT:
            raise ValueError(f"{p.name} is too large for the editor")
        data = p.read_bytes()
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError(f"{p.name} is not a text file") from None
        if "\0" in text:
            raise ValueError(f"{p.name} is not a text file")
        return dict(path=str(p), name=p.name, text=text.replace("\r\n", "\n"), time=p.stat().st_mtime_ns // 1_000_000,
                    locked=not (p in self._allowed or bool(self.root and self.root.resolve() in p.resolve().parents)))

    def write(self, path, text, time=None):
        """Refuses when another program changed the file since it was read; ``time`` None overwrites."""
        p = self._check(path, True)
        if time is not None and p.exists() and p.stat().st_mtime_ns // 1_000_000 != time:
            return dict(changed=True)
        crlf = p.exists() and b"\r\n" in p.read_bytes()[:100_000]
        new = p.with_name(p.name + ".propagon-new")
        new.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode())
        if p.exists():
            os.chmod(new, p.stat().st_mode)
        os.replace(new, p.resolve() if p.is_symlink() else p)      # never a half-written file
        return dict(path=str(p), name=p.name, time=p.stat().st_mtime_ns // 1_000_000)

    def create(self, folder, name):
        if not name or any(c in name for c in '/\\:*?"<>|') or name in (".", ".."):
            raise ValueError("choose a file name without special characters")
        p = Path(folder or self.root) / (name if "." in name else name + ".py")
        if p.exists():
            raise ValueError(f"there is a file {p.name} already")
        self._check(p, True)
        p.write_text("", encoding="utf-8")
        return self.read(p)
