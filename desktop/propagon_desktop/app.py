"""The native window: menus, file dialogs, and asking before unsaved work is lost."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import propagon

from . import system
from .server import Api, Dialogs, Server

SITE = "https://propagon.github.io"


class WindowDialogs(Dialogs):
    """The system's own file dialogs."""

    window = None

    def _ask(self, kind, **kw):
        r = self.window.create_file_dialog(kind, **kw)
        return (r if isinstance(r, str) else r[0]) if r else None

    def open_file(self, types):
        from webview import FileDialog
        return self._ask(FileDialog.OPEN, file_types=types)

    def save_file(self, name, types):
        from webview import FileDialog
        return self._ask(FileDialog.SAVE, save_filename=name, file_types=types)

    def choose_folder(self):
        from webview import FileDialog
        return self._ask(FileDialog.FOLDER)

    def quit(self):
        self.window.destroy()


def _menus(window):
    import webbrowser

    from webview.menu import Menu, MenuAction, MenuSeparator

    def do(name):
        return lambda: window.run_js(f"act({name!r})")
    return [
        Menu("File", [MenuAction("New Setup", do("new")), MenuAction("Open Setup…", do("open")), MenuSeparator(),
                      MenuAction("Save", do("save")), MenuAction("Save As…", do("saveas")), MenuSeparator(),
                      MenuAction("Open Map File…", do("mapfile")), MenuAction("Download a Place…", do("place")),
                      MenuSeparator(), MenuAction("Save Results…", do("export"))]),
        Menu("Simulation", [MenuAction("Run", do("run")), MenuAction("Stop", do("stop")), MenuSeparator(),
                            MenuAction("Make a Dataset…", do("dataset")), MenuAction("Continue a Dataset…", do("jobopen")),
                            MenuSeparator(),
                            MenuAction("Undo Change", do("undo")), MenuAction("Redo Change", do("redo"))]),
        Menu("Map", [MenuAction("2D", do("view2")), MenuAction("3D", do("view3")), MenuAction("Fit", do("fit"))]),
        Menu("Help", [MenuAction("Documentation", lambda: webbrowser.open(SITE + "/docs/")),
                      MenuAction("Propagon Website", lambda: webbrowser.open(SITE))]),
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="Propagon")
    ap.add_argument("setup", nargs="?", help="setup file to open")
    ap.add_argument("--version", action="version", version=propagon.__version__)
    ap.add_argument("--self-test", metavar="FILE", help="run every model in the real window, write a report and quit")
    a, _ = ap.parse_known_args(argv)               # macOS may add arguments of its own
    system.prepare()
    if not system.has_web_view():
        return 1
    import webview

    dialogs = WindowDialogs()
    api = Api(dialogs, open_path=str(Path(a.setup).resolve()) if a.setup else None)
    server = Server(api).start()
    width, height = 1360, 860
    if webview.screens:                            # not larger than a small laptop's screen
        width = max(980, min(width, webview.screens[0].width - 40))
        height = max(640, min(height, webview.screens[0].height - 100))
    window = webview.create_window("Propagon", server.url, width=width, height=height, min_size=(980, 640),
                                   background_color="#000000", text_select=True)
    dialogs.window = window

    def closing():
        if not (api.is_dirty or api.is_busy):
            return True
        # the page asks, and calls quit when it is fine; asking from here would block the window
        threading.Thread(target=lambda: window.run_js("act('close')"), daemon=True).start()
        return False
    window.events.closing += closing
    result = {}
    try:
        webview.start(_self_test if a.self_test else None, (window, result, api, dialogs) if a.self_test else None,
                      menu=_menus(window), gui="edgechromium" if sys.platform == "win32" else None)
    finally:
        api.shutdown()
    if a.self_test:
        Path(a.self_test).write_text(json.dumps(result, indent=1), encoding="utf-8")
        return 0 if result.get("ok") else 1
    return 0


def _self_test(window, result, api, dialogs):
    """Press Run for every model as a user would and keep what the window shows."""
    def wait(js, seconds):
        end = time.time() + seconds
        while time.time() < end:
            if window.evaluate_js(js):
                return
            time.sleep(0.2)
        raise TimeoutError(js + ": " + str(window.evaluate_js("document.getElementById('status').textContent")))
    try:
        wait("window.ready === true", 90)
        result["version"] = propagon.__version__
        result["agent"] = window.evaluate_js("navigator.userAgent")
        result["models"] = {}
        for m in ("raytrace", "hybrid", "tcsl", "3gpp", "coverage"):
            window.evaluate_js(f"(() => {{ const e = document.getElementById('model'); e.value = '{m}'; "
                               "e.dispatchEvent(new Event('change')); return 1; })()")
            window.evaluate_js("act('run'); 1")
            wait("!!last && !running", 300)
            result["models"][m] = json.loads(window.evaluate_js("JSON.stringify([S, last.summary])"))
        # a small dataset through its own processes, without the folder dialog
        window.evaluate_js("tab('data'); 1")
        folder = tempfile.mkdtemp(prefix="propagon-test-")
        dialogs.choose_folder = lambda: folder
        window.evaluate_js("api('job_create', {spec: {...datasetSpec(), spacing: 20}}).then(jobShow, e => { window.jobError = e.message; }); 1")
        wait("!!window.jobError || (!!jobNow && !jobNow.running)", 300)
        result["dataset"] = json.loads(window.evaluate_js("JSON.stringify(window.jobError || jobNow)"))
        if not result["dataset"]["finished"]:
            raise RuntimeError("the dataset is not complete")
        result["shown"] = window.evaluate_js("document.getElementById('kpis').innerText")
        time.sleep(float(os.environ.get("PROPAGON_TEST_HOLD", "0")))   # time for a screenshot
        result["ok"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        api.quit()
