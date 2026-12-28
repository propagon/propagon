"""Build the installer for the system this runs on: ``python desktop/packaging/build.py``.

macOS: dist/Propagon-<version>-mac-<arm64|x86_64>.dmg. Windows: dist/Propagon-<version>-windows-setup.exe
(needs Inno Setup 6). Linux: only the folder dist/Propagon, for testing.
"""
import importlib.metadata as md
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIST, WORK = ROOT / "dist", ROOT / "build" / "desktop"
VERSION = re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "propagon" / "__init__.py").read_text()).group(1)
SHIPPED = ("numpy", "numba", "llvmlite", "pywebview", "bottle", "proxy-tools", "typing-extensions", "pythonnet",
           "clr-loader", "cffi", "pycparser", "pyobjc-core", "pyobjc-framework-Cocoa", "pyobjc-framework-WebKit",
           "pyobjc-framework-Quartz", "pyobjc-framework-Security", "pyobjc-framework-UniformTypeIdentifiers",
           "pyinstaller", "certifi", "matplotlib", "contourpy", "cycler", "fonttools", "kiwisolver", "packaging", "pillow",
           "pyparsing", "python-dateutil", "six", "uv", "ruff", "jedi", "parso")


def run(*cmd):
    print("+", *cmd, flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def licenses() -> str:
    """The license texts of everything inside the app."""
    out = ["Propagon includes the software below. Propagon itself is under the Apache License 2.0 (file LICENSE).",
           "Python " + platform.python_version() + ": Python Software Foundation License, https://docs.python.org/3/license.html",
           "Barlow font: SIL Open Font License 1.1, propagon_desktop/ui/fonts/OFL.txt"]
    for name in SHIPPED:
        try:
            d = md.distribution(name)
        except md.PackageNotFoundError:
            continue
        texts = [p for p in d.files or [] if ".dist-info" in str(p) and re.search("licen[sc]e|copying|notice", p.name, re.I)]
        out.append(f"{'=' * 78}\n{d.metadata['Name']} {d.version}: "
                   f"{d.metadata.get('License-Expression') or (d.metadata.get('License') or '').splitlines()[:1]}")
        out += [Path(d.locate_file(p)).read_text(encoding="utf-8", errors="replace") for p in texts]
    out.append("=" * 78 + "\nThe code editor\n\n" + (HERE.parent / "editor" / "LICENSES.txt").read_text(encoding="utf-8"))
    return "\n\n".join(out)


def windows_version_file():
    v = ", ".join((re.findall(r"\d+", VERSION) + ["0"] * 4)[:4])
    fields = dict(CompanyName="JuliaSpace LLC", FileDescription="Propagon", FileVersion=VERSION, ProductName="Propagon",
                  ProductVersion=VERSION, LegalCopyright="Apache License 2.0", OriginalFilename="Propagon.exe")
    strings = ", ".join(f"StringStruct({k!r}, {x!r})" for k, x in fields.items())
    (HERE / "version.txt").write_text(
        f"VSVersionInfo(ffi=FixedFileInfo(filevers=({v}), prodvers=({v})), kids=[StringFileInfo([StringTable('040904B0', "
        f"[{strings}])]), VarFileInfo([VarStruct('Translation', [1033, 1200])])])", encoding="utf-8")


def disk_image(folder, dmg, tries=6):
    """macOS looks through the new volume (Spotlight, malware check) while hdiutil wants to close it,
    which then ends with "Resource busy": wait and make it again."""
    for left in range(tries - 1, -1, -1):
        try:
            return run("hdiutil", "create", "-volname", "Propagon", "-srcfolder", folder, "-ov", "-format", "UDZO", dmg)
        except subprocess.CalledProcessError:
            if not left:
                raise
            time.sleep(15)


def main():
    shutil.rmtree(DIST / "Propagon", ignore_errors=True)
    (HERE / "THIRD_PARTY_LICENSES.txt").write_text(licenses(), encoding="utf-8")
    if sys.platform == "win32":
        windows_version_file()
    run(sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", DIST, "--workpath", WORK, HERE / "propagon.spec")
    if sys.platform == "darwin":
        app, stage = DIST / "Propagon.app", WORK / "dmg"
        run("codesign", "--verify", "--deep", "--strict", app)
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True)
        run("ditto", app, stage / "Propagon.app")
        (stage / "Applications").symlink_to("/Applications")
        disk_image(stage, DIST / f"Propagon-{VERSION}-mac-{platform.machine()}.dmg")
    elif sys.platform == "win32":
        iscc = shutil.which("ISCC") or r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
        run(iscc, f"/DAppVersion={VERSION}", f"/O{DIST}", HERE / "installer.iss")


if __name__ == "__main__":
    main()
