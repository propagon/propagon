"""What differs between macOS, Windows and Linux: folders, the log, the web view."""
from __future__ import annotations

import os
import sys
from pathlib import Path

WEBVIEW2 = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
WEBVIEW2_PAGE = "https://developer.microsoft.com/microsoft-edge/webview2/"


def cache_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "Propagon"
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Propagon" / "Cache"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "propagon-desktop"


def data_dir() -> Path:
    """What must stay: environments, open files."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Propagon"
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Propagon" / "Data"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "propagon-desktop"


LOOKS = ("auto", "light", "dark")


def look(folder: Path | None = None) -> str:
    """The chosen appearance of the window: auto (the system's), light or dark."""
    try:
        kept = (Path(folder or data_dir()) / "look").read_text(encoding="utf-8").strip()
    except OSError:
        kept = ""
    return kept if kept in LOOKS else "auto"


def set_look(name: str, folder: Path | None = None):
    if name not in LOOKS:
        raise ValueError(f"unknown appearance {name!r}")
    f = Path(folder or data_dir()) / "look"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(name, encoding="utf-8")


def is_light() -> bool:
    """Whether the window will open in light colours, for its colour before the page is there."""
    name = look()
    if name != "auto":
        return name == "light"
    try:
        if sys.platform == "darwin":
            import subprocess
            r = subprocess.run(["/usr/bin/defaults", "read", "-g", "AppleInterfaceStyle"], capture_output=True, text=True, timeout=5)
            return "dark" not in r.stdout.lower()
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
                return bool(winreg.QueryValueEx(k, "AppsUseLightTheme")[0])
    except Exception:                              # only the colour of the first moment depends on it
        pass
    return False


def clean_env(env: dict) -> dict:
    """For programs that are not part of the app: without the library paths of the packaged app."""
    if getattr(sys, "frozen", False):
        for k in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
            env.pop(k, None)
            if k + "_ORIG" in env:
                env[k] = env.pop(k + "_ORIG")
        for k in [k for k in env if k.startswith("_PYI")]:
            env.pop(k)
    return env


def prepare(log=True):
    """Call first in every process, before the simulator is imported.

    Compiled code goes to the user's cache folder: writing it into the app would
    break the app's signature. A packaged app has no console, so what it prints
    goes to a log file there, unless ``log`` is false."""
    _certificates()
    d = cache_dir()
    try:
        d.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("NUMBA_CACHE_DIR", str(d / "compiled"))
        if log and getattr(sys, "frozen", False) and not (sys.stderr and sys.stderr.isatty()):
            log = d / "propagon.log"
            big = log.exists() and log.stat().st_size > 1_000_000
            sys.stdout = sys.stderr = open(log, "w" if big else "a", encoding="utf-8", buffering=1)
    except OSError:
        pass                                       # a read-only home folder must not keep the app from starting


def _certificates():
    """The packaged Python of macOS and Linux does not know where the system keeps its certificates."""
    if getattr(sys, "frozen", False) and sys.platform != "win32":
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())


def has_web_view() -> bool:
    """True when the window can be shown. Windows 11 has WebView2; on an older
    Windows without it, explain and open Microsoft's download page."""
    if sys.platform != "win32":
        return True
    import winreg
    for root, key in ((winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\WOW6432Node\\" + WEBVIEW2),
                      (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\" + WEBVIEW2),
                      (winreg.HKEY_CURRENT_USER, "Software\\" + WEBVIEW2)):
        try:
            with winreg.OpenKey(root, key) as k:
                if winreg.QueryValueEx(k, "pv")[0] not in ("", "0.0.0.0"):
                    return True
        except OSError:
            continue
    import ctypes
    import webbrowser
    ctypes.windll.user32.MessageBoxW(None, "Propagon needs the Microsoft Edge WebView2 Runtime, which is missing on this "
                                     "computer. Press OK to open Microsoft's download page, install it, and start "
                                     "Propagon again.", "Propagon", 0x40)
    webbrowser.open(WEBVIEW2_PAGE)
    return False
