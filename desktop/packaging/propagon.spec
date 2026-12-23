# PyInstaller recipe: python -m PyInstaller desktop/packaging/propagon.spec
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

HERE = Path(SPECPATH)
DESKTOP = HERE.parent
sys.path[:0] = [str(DESKTOP.parent), str(DESKTOP)]
import propagon  # noqa: E402
from propagon_desktop.ide.brain import tool  # noqa: E402
from propagon_desktop.ide.envs import INSIDE  # noqa: E402
from propagon_desktop.scripts import EARLIER  # noqa: E402

app = "propagon_desktop"
# the Code workspace runs any program with Propagon and NumPy: take all of both and of Python's own library
OWN = [app + "." + ".".join(p.relative_to(DESKTOP / app).with_suffix("").parts) for p in (DESKTOP / app).rglob("*.py") if p.name != "__init__.py"]
ALL = [".".join(p.relative_to(DESKTOP.parent).with_suffix("").parts).removesuffix(".__init__") for p in (DESKTOP.parent / "propagon").rglob("*.py") if p.name != "__main__.py"]
STDLIB = sorted(m for m in sys.stdlib_module_names if m not in {"test", "idlelib", "tkinter", "turtle", "turtledemo", "lib2to3", "ensurepip", "antigravity", "this"} and not m.startswith("_"))


def have(name):
    import importlib.metadata as md
    try:
        return bool(md.version(name))
    except md.PackageNotFoundError:
        return False


for m in ("concurrent", "multiprocessing", "json", "xml", "urllib", "http", "email", "logging", "importlib", "unittest", "html", "sqlite3", "asyncio"):
    STDLIB += collect_submodules(m)
NUMPY = collect_submodules("numpy", filter=lambda m: not any(s in m for s in (".tests", "f2py", "distutils", "conftest")))
a = Analysis(
    [str(DESKTOP / "launch.py")],
    pathex=[str(DESKTOP.parent), str(DESKTOP)],
    binaries=[(tool("uv"), "tools"), (tool("ruff"), "tools")],
    # the suggestions of the Code workspace read the sources and type files of the packages
    datas=collect_data_files("propagon") + collect_data_files("jedi") + collect_data_files("parso") + collect_data_files("numpy", includes=["**/*.pyi", "**/py.typed"])
    + [m for n in INSIDE for m in (copy_metadata(n) if have(n) else [])] + [
        (str(DESKTOP / app / "ide" / "runner.py"), app + "/ide"),
        (str(DESKTOP / app / "ui"), app + "/ui"), (str(DESKTOP / app / "samples"), app + "/samples"),
        (str(DESKTOP.parent / "examples"), "examples"), (str(DESKTOP.parent / "tests" / "data"), "tests/data"),
        *[(str(DESKTOP.parent / "docs" / n), "docs") for n in EARLIER],
        (str(DESKTOP.parent / "LICENSE"), "."), ("THIRD_PARTY_LICENSES.txt", ".")],
    hiddenimports=OWN + ALL + STDLIB + NUMPY + collect_submodules("jedi") + collect_submodules("parso") + ["certifi", "matplotlib.pyplot", "mpl_toolkits.mplot3d"],
    hooksconfig={"matplotlib": {"backends": ["Agg", "SVG", "PDF"]}},
    excludes=["torch", "scipy", "tkinter", "pytest", "IPython", "cupy", "pandas"],
    # as source files on disk: numba caches compiled code only for functions it finds in a file
    module_collection_mode={n: "py" for n in ("propagon", "numpy", "matplotlib", "jedi", "parso")},
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="Propagon", console=False, icon=str(HERE / ("icon.ico" if sys.platform == "win32" else "icon.png")),
          version=str(HERE / "version.txt") if (HERE / "version.txt").exists() and sys.platform == "win32" else None)
coll = COLLECT(exe, a.binaries, a.datas, name="Propagon")
if sys.platform == "darwin":
    BUNDLE(coll, name="Propagon.app", icon=str(HERE / "icon.png"), bundle_identifier="com.juliaspace.propagon",
           version=propagon.__version__,
           info_plist=dict(NSHighResolutionCapable=True, NSRequiresAquaSystemAppearance=False, LSApplicationCategoryType="public.app-category.education",
                           NSHumanReadableCopyright="Powered by JuliaSpace LLC. Apache License 2.0.",
                           NSAppTransportSecurity=dict(NSAllowsLocalNetworking=True)))
