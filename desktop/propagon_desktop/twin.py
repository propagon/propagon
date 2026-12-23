"""The Twin workspace: the 3D editor and the live view of propagon.twin.

The studio runs in a process of its own, with a local server of its own that the window's
calls are passed on to, so a map of a big city never holds up the window. The site is kept in
the app's folder a second after every change and comes back after a restart, saved or not."""
from __future__ import annotations

import http.client
import json
import multiprocessing as mp
import os
import re
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import urlsplit

_ctx = mp.get_context("spawn")
SAMPLE = Path(__file__).resolve().parent / "samples" / "chicago_masts.json"


class _Desk:
    """What the window asks for besides the calls of the studio's page: files of this computer."""

    def __init__(self, keep):
        from propagon.twin import SiteModel, Studio
        self._keep, self._site = Path(keep), SiteModel
        unsaved = False
        try:
            d = json.loads(self._keep.read_text(encoding="utf-8"))
            site, unsaved = SiteModel.from_dict(d["site"]), bool(d["unsaved"])
            site.file = Path(d["file"]) if d["file"] else None
        except (OSError, ValueError, KeyError, TypeError, AttributeError):   # the first start, or a broken file
            site = self._sample()
        self.studio = Studio(site)
        self._kept, self._saved = self.studio.edits, None if unsaved else self.studio.edits

    def _sample(self):
        s = self._site.load(SAMPLE)
        s.file = None                              # saving asks for a name
        return s

    def file(self) -> dict:
        s = self.studio
        name = re.sub(r'[\\/:*?"<>|\s]+', " ", s.twin.site.settings["name"]).strip(" .") or "site"
        return dict(name=s.path.name if s.path else None, suggested=name + ".json", unsaved=s.edits != self._saved)

    def _other(self) -> dict:
        self._saved = self.studio.edits
        return self.file()

    def new(self, sample=False) -> dict:
        self.studio.load(self._sample()) if sample else self.studio.new()
        return self._other()

    def load(self, path, name=None) -> dict:
        site = self._site.load(path)
        if name:
            site.settings["name"] = name
        self.studio.load(site)
        return dict(self._other(), opened=name or Path(path).name)

    def setup(self, setup) -> dict:
        """The map of the Channel workspace, with a mast of three cells at each transmitter."""
        from propagon import config
        from propagon.antenna import AntennaArray
        from propagon.coverage import Site

        from . import engine
        if "scene" not in setup:
            raise ValueError("this setup has no map. Choose a ray-tracing model first")
        scene, sim = config._scene(setup, os.getcwd()), setup["simulation"]
        array = AntennaArray(8, 1, element="3gpp", electrical_tilt=90.0)
        cells = [c for i, t in enumerate(setup["transmitters"], 1)
                 for c in Site.tri_sector(t["position"], 46, array, 8, name=f"mast {i}")]
        what = "Chicago" if setup["scene"].get("geojson") == str(engine.CHICAGO) else "Map of the Channel workspace"
        self.studio.load(self._site.from_scene(scene, cells, name=what, fc=sim["fc"], bandwidth=sim["bandwidth"],
                                               credit=engine.scene_info(setup["scene"])["credit"]))
        return dict(self._other(), opened=what)

    def save(self, path=None) -> dict:
        edits = self.studio.edits
        saved = self.studio.save_as(path) if path else self.studio.save()
        self._saved = edits
        self.keep(True)
        return saved

    def keep(self, now=False):
        """Write down the site when it has changed."""
        s = self.studio
        if s.edits == self._kept and not now:
            return
        edits, site = s.edits, json.loads(s.document()["text"])
        text = json.dumps(dict(site=site, file=str(s.path) if s.path else None, unsaved=edits != self._saved), separators=(",", ":"))
        try:
            self._keep.parent.mkdir(parents=True, exist_ok=True)
            part = self._keep.with_name(self._keep.name + ".part")
            part.write_text(text, encoding="utf-8")
            os.replace(part, self._keep)
        except OSError:                            # a full or read-only disk must not stop the twin
            traceback.print_exc()
        self._kept = edits


def _serve(conn, keep):
    from propagon_desktop import system
    from propagon_desktop.studies.pool import die_with_parent
    die_with_parent()
    system.prepare()
    desk = _Desk(keep)
    conn.send(desk.studio.serve(browser=False, block=False))
    while True:
        try:
            if conn.poll(1.0):
                name, args = conn.recv()
                try:
                    conn.send((True, getattr(desk, name)(**args)))
                except Exception as e:             # shown in the window; the details go to the log
                    traceback.print_exc()
                    conn.send((False, str(e) or type(e).__name__))
            desk.keep()
        except (EOFError, OSError, KeyboardInterrupt):
            os._exit(0)                            # the window is gone


class Twin:
    """The studio's process. It starts with the first call, and again after a crash."""

    def __init__(self, keep):
        self._keep, self._turn = Path(keep), threading.Lock()
        self._proc = self._conn = self._at = None
        self._starts = 0

    def _start(self):
        """Call with the turn taken."""
        if self._proc is not None and self._proc.is_alive():
            return
        self._conn, child = _ctx.Pipe()
        self._proc = _ctx.Process(target=_serve, args=(child, str(self._keep)))
        self._proc.start()
        child.close()
        self._starts += 1
        try:
            url = urlsplit(self._conn.recv())
        except (EOFError, OSError):
            raise RuntimeError("the twin could not start. The log file says why") from None
        self._at = url.port, url.query.removeprefix("t=")

    def call(self, name, args=None) -> dict:
        """A call of the studio's page: ``ok`` or ``error``, and how often the process has started."""
        if not str(name).isidentifier():
            raise ValueError(f"there is no {name!r}")
        with self._turn:
            self._start()
            port, token, starts = *self._at, self._starts
        c = http.client.HTTPConnection("127.0.0.1", port)
        try:
            c.request("POST", "/api/" + name, json.dumps(args or {}), {"X-Propagon-Token": token})
            return dict(json.loads(c.getresponse().read()), start=starts)
        except (OSError, http.client.HTTPException, ValueError):
            raise RuntimeError("the twin ended unexpectedly, most often because the computer ran out of memory. "
                               "It starts again with your site") from None
        finally:
            c.close()

    def ask(self, name, **args):
        """Something that only the window may ask for: opening and saving files."""
        with self._turn:
            self._start()
            try:
                self._conn.send((name, args))
                ok, value = self._conn.recv()
            except (EOFError, OSError):
                raise RuntimeError("the twin ended unexpectedly. It starts again with your site") from None
        if not ok:
            raise ValueError(value)
        return value

    def close(self):
        """End the process, after the last change has been kept."""
        if self._proc is None or not self._turn.acquire(timeout=3):
            if self._proc is not None:
                self._proc.terminate()
            return
        try:
            if self._proc.is_alive():
                self._conn.send(("keep", {}))
                self._conn.poll(5)
        except OSError:
            pass
        finally:
            self._proc.terminate()
            self._turn.release()
