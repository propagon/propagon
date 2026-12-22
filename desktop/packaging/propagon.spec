# PyInstaller recipe: python -m PyInstaller desktop/packaging/propagon.spec
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

HERE = Path(SPECPATH)
DESKTOP = HERE.parent
sys.path.insert(0, str(DESKTOP.parent))
import propagon  # noqa: E402

app = "propagon_desktop"
# the Code workspace runs any program with Propagon and NumPy: take all of both and of Python's own library
OWN = [app + "." + ".".join(p.relative_to(DESKTOP / app).with_suffix("").parts) for p in (DESKTOP / app).rglob("*.py") if p.name != "__init__.py"]
ALL = [".".join(p.relative_to(DESKTOP.parent).with_suffix("").parts).removesuffix(".__init__") for p in (DESKTOP.parent / "propagon").rglob("*.py") if p.name != "__main__.py"]
STDLIB = sorted(m for m in sys.stdlib_module_names if m not in {"test", "idlelib", "tkinter", "turtle", "turtledemo", "lib2to3", "ensurepip", "antigravity", "this"} and not m.startswith("_"))
for m in ("concurrent", "multiprocessing", "json", "xml", "urllib", "http", "email", "logging", "importlib", "unittest", "html", "sqlite3", "asyncio"):
    STDLIB += collect_submodules(m)
NUMPY = collect_submodules("numpy", filter=lambda m: not any(s in m for s in (".tests", "f2py", "distutils", "conftest")))
a = Analysis(
    [str(DESKTOP / "launch.py")],
    pathex=[str(DESKTOP.parent), str(DESKTOP)],
    datas=collect_data_files("propagon") + [
        (str(DESKTOP / app / "ui"), app + "/ui"), (str(DESKTOP / app / "samples"), app + "/samples"),
        (str(DESKTOP.parent / "examples"), "examples"), (str(DESKTOP.parent / "tests" / "data"), "tests/data"),
        (str(DESKTOP.parent / "LICENSE"), "."), ("THIRD_PARTY_LICENSES.txt", ".")],
    hiddenimports=OWN + ALL + STDLIB + NUMPY + ["certifi", "matplotlib.pyplot", "mpl_toolkits.mplot3d"],
    hooksconfig={"matplotlib": {"backends": ["Agg", "SVG", "PDF"]}},
    excludes=["torch", "scipy", "tkinter", "pytest", "IPython", "cupy", "pandas"],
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
