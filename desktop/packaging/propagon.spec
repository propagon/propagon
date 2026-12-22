# PyInstaller recipe: python -m PyInstaller desktop/packaging/propagon.spec
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

HERE = Path(SPECPATH)
DESKTOP = HERE.parent
sys.path.insert(0, str(DESKTOP.parent))
import propagon  # noqa: E402

app = "propagon_desktop"
a = Analysis(
    [str(DESKTOP / "launch.py")],
    pathex=[str(DESKTOP.parent), str(DESKTOP)],
    datas=collect_data_files("propagon") + [
        (str(DESKTOP / app / "ui"), app + "/ui"), (str(DESKTOP / app / "samples"), app + "/samples"),
        (str(DESKTOP.parent / "LICENSE"), "."), ("THIRD_PARTY_LICENSES.txt", ".")],
    hiddenimports=[app + ".app", app + ".engine", app + ".worker", app + ".jobs"],
    excludes=["torch", "matplotlib", "scipy", "tkinter", "PIL", "pytest", "IPython", "cupy", "pandas"],
    # as source files on disk: numba caches compiled code only for functions it finds in a file
    module_collection_mode={"propagon": "py"},
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="Propagon", console=False, icon=str(HERE / ("icon.ico" if sys.platform == "win32" else "icon.png")),
          version=str(HERE / "version.txt") if (HERE / "version.txt").exists() and sys.platform == "win32" else None)
coll = COLLECT(exe, a.binaries, a.datas, name="Propagon")
if sys.platform == "darwin":
    BUNDLE(coll, name="Propagon.app", icon=str(HERE / "icon.png"), bundle_identifier="com.juliaspace.propagon",
           version=propagon.__version__,
           info_plist=dict(NSHighResolutionCapable=True, LSApplicationCategoryType="public.app-category.education",
                           NSHumanReadableCopyright="Powered by JuliaSpace LLC. Apache License 2.0.",
                           NSAppTransportSecurity=dict(NSAllowsLocalNetworking=True)))
