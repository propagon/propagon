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
        Menu("File", [MenuAction("New", do("new")), MenuAction("Open…", do("open")), MenuAction("Open Folder…", do("openfolder")), MenuSeparator(),
                      MenuAction("Save", do("save")), MenuAction("Save As…", do("saveas")), MenuSeparator(),
                      MenuAction("Open Map File…", do("mapfile")), MenuAction("Open Measurements…", do("measured")), MenuAction("Download a Place…", do("place")),
                      MenuSeparator(), MenuAction("Save Results…", do("export"))]),
        Menu("Simulation", [MenuAction("Run", do("run")), MenuAction("Stop", do("stop")), MenuSeparator(),
                            MenuAction("Make a Dataset…", do("dataset")), MenuAction("Continue a Dataset…", do("jobopen")),
                            MenuSeparator(),
                            MenuAction("Undo Change", do("undo")), MenuAction("Redo Change", do("redo"))]),
        Menu("Map", [MenuAction("2D", do("view2")), MenuAction("3D", do("view3")), MenuAction("Fit", do("fit"))]),
        Menu("Appearance", [MenuAction(t, lambda k=k: window.run_js(f"act('look', {k!r})")) for k, t in
                            (("auto", "Same as the System"), ("light", "Light"), ("dark", "Dark"))]),
        Menu("Workspace", [MenuAction(t, lambda k=k: window.run_js(f"act('workspace', {k!r})")) for k, t in
                           (("home", "Home"), ("channel", "Channel"), ("link", "Link"), ("system", "System"), ("library", "Cities"), ("twin", "Twin"), ("code", "Code"), ("runs", "Runs"))]),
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
    api.library.start()                            # goes on with cities that were still downloading
    threading.Thread(target=api.refresh_environments, daemon=True).start()   # the app may be a new version
    server = Server(api).start()
    width, height = 1360, 860
    # on a small laptop's screen, fill the screen instead of hanging over its edge
    small = bool(webview.screens) and (webview.screens[0].width < width + 40 or webview.screens[0].height < height + 100)
    window = webview.create_window("Propagon", server.url, width=width, height=height, min_size=(980, 640),
                                   maximized=small, background_color="#EEF0F3" if system.is_light() else "#000000", text_select=True)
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


def _test_workspaces(window, result, wait):
    """One study of Link and of System, a downloaded city, a twin that follows its practice network, and a program."""
    hold = float(os.environ.get("PROPAGON_TEST_HOLD", "0"))
    result["studies"] = {}
    for ws, key, values in (("link", "modulation", {"drops": 2}), ("system", "city", {"slots": 60}), ("system", "connect", {}), ("system", "slices", {"seconds": 4})):
        window.evaluate_js(f"act('workspace', '{ws}'); 1")
        wait("!!studies", 60)
        window.evaluate_js(f"labKey['{ws}'] = '{key}'; openLab('{ws}').then(() => {{ Object.assign(labValues['{key}'], {json.dumps(values)}); return act('run'); }}); 1")
        wait(f"!labRun && !!labResults['{key}']", 300)
        result["studies"][key] = json.loads(window.evaluate_js(f"JSON.stringify([labValues['{key}'], labResults['{key}'].kpis, labResults['{key}'].charts[0]])"))
        time.sleep(hold)
    window.evaluate_js("act('workspace', 'library'); 1")
    wait("!!lib && !!document.querySelector('[data-city=rome-centro]')", 60)
    window.evaluate_js("document.querySelector('[data-city=rome-centro]').click(); 1")
    wait("lib.error || lib.have.includes('rome-centro')", 240)
    window.evaluate_js("lib.error || viewCity('rome-centro'); 1")
    wait("lib.error || (city === 'rome-centro' && !cityBusy)", 120)
    result["city"] = window.evaluate_js("lib.error || document.querySelector('#c-out .kpis').innerText")
    if window.evaluate_js("!!lib.error"):
        raise RuntimeError("the city: " + result["city"])
    time.sleep(hold)
    window.evaluate_js("act('workspace', 'twin'); 1")
    wait("!!twin && !!twin.maps", 180)
    window.evaluate_js("twin.startPractice(); 1")
    wait("twin.now.live && twin.now.stats.used > 40", 180)
    time.sleep(hold)
    result["twin"] = json.loads(window.evaluate_js("JSON.stringify({cells: Object.keys(twin.doc.cell).length, in_3d: !!twin.view.ok, "
                                                   "seconds: twin.now.stats.seconds, ...twin.now.accuracy})"))
    window.evaluate_js("twin.follow('connect'); 1")
    wait("!twin.now.live", 60)
    window.evaluate_js("act('workspace', 'code').then(() => act('run')); 1")
    wait("!!codeNow && !codeNow.running && document.querySelectorAll('#x-pics img').length > 0", 180)
    result["program"] = window.evaluate_js("codeNow.text")
    # suggestions for the packages inside the app, then the same program in a new environment
    window.evaluate_js("Promise.all(['import propagon as pg\\npg.RayT', 'import numpy as np\\nnp.linsp'].map(code => api('code_ask', "
                       "{question: 'complete', code, line: 2, col: code.split('\\n')[1].length}))).then(r => { window.suggested = JSON.stringify(r); }, e => { window.suggested = e.message; }); 1")
    wait("!!window.suggested", 120)
    result["suggested"] = window.evaluate_js("window.suggested")
    window.evaluate_js("document.getElementById('b-x-env').click(); envDo(() => api('env_create', {name: 'self-test', python: '3.13'})); 1")
    wait("!envs.job && (envs.selected === 'self-test' || !!document.getElementById('env-err').textContent)", 440)
    result["environment"] = window.evaluate_js("envs.error || envs.selected")
    if result["environment"] != "self-test":
        raise RuntimeError(result["environment"] + "\n" + window.evaluate_js("envs.log"))
    time.sleep(hold)
    window.evaluate_js("document.getElementById('env-close').click(); codeNow = null; act('run'); 1")
    wait("!!codeNow && !codeNow.running", 180)
    result["in_environment"] = window.evaluate_js("codeNow.text")
    window.evaluate_js("api('env_remove', {name: 'self-test'}).then(envShow); 1")
    wait("envs.selected === 'Built in'", 60)
    time.sleep(hold)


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
        # the question of the first start, unless the Windows installer already asked it
        wait("window.firstAsked !== undefined", 60)
        result["asked"] = {"installer": api.library.asked, "window": window.evaluate_js("window.firstAsked")}
        window.evaluate_js("(() => { const d = document.getElementById('d-first'); if (d.open) { "
                           "document.querySelector('[name=first][value=none]').checked = true; document.getElementById('first-go').click(); } return 1; })()")
        # Home starts an example, which is kept under Runs
        window.evaluate_js("document.querySelector('.card').click(); 1")
        wait("ws === 'channel' && !!last && !running", 300)
        window.evaluate_js("act('workspace', 'runs'); 1")
        wait("document.querySelectorAll('#r-out .chart svg').length > 1 && !!document.querySelector('.pics img')", 60)
        result["home"] = window.evaluate_js("document.querySelector('#r-out .kpis').innerText")
        time.sleep(float(os.environ.get("PROPAGON_TEST_HOLD", "0")))
        window.evaluate_js("act('workspace', 'channel'); 1")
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
        _test_workspaces(window, result, wait)
        result["shown"] = window.evaluate_js("document.getElementById('kpis').innerText")
        time.sleep(float(os.environ.get("PROPAGON_TEST_HOLD", "0")))   # time for a screenshot
        result["ok"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        api.quit()
