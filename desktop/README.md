# Propagon desktop

The simulator in a window for macOS and Windows: place transmitters and receivers on a map, run, look at
paths, delay profiles and coverage in 2D and 3D, and save the results. Simulations run on your computer with
the same Python code as `propagon run setup.toml`; only "Download a place" uses the internet.

It covers the five models of a setup file: ray tracing, coverage maps, ray tracing with 3GPP clusters,
3GPP TR 38.901, and the measurement-based model. Propagon Link, Propagon System and the AI datasets need Python.

## Install

Installers are attached to each release from the first one that includes the app.

| Computer | File |
|---|---|
| Mac with Apple silicon | `Propagon-<version>-mac-arm64.dmg` |
| Mac with an Intel processor | `Propagon-<version>-mac-x86_64.dmg` (ray tracing is several times slower: numba has no Intel Mac packages) |
| Windows 10 or 11, 64 bit | `Propagon-<version>-windows-setup.exe` |

The installers are not signed with a developer certificate yet, so the system warns the first time:

- **macOS**: drag Propagon to Applications and open it once. When macOS refuses, open System Settings,
  Privacy & Security, scroll down and choose Open Anyway.
- **Windows**: when SmartScreen appears, choose More info, then Run anyway.

## Develop

```
pip install -e . -r desktop/requirements.txt
python desktop/launch.py                      # Linux also needs: pip install "pywebview[qt]"
python -m pytest desktop/tests
python desktop/tests/serve_ui.py              # then: node desktop/tests/test_ui.js <the address it prints>
python desktop/packaging/build.py             # installer for this system, in dist/
```

- `propagon_desktop/engine.py`: what the window asks the simulator to do, JSON in and JSON out.
- `propagon_desktop/worker.py`: runs simulations in a process of their own, so Stop works at once.
- `propagon_desktop/server.py`: serves the page and the calls on 127.0.0.1, protected by a token.
- `propagon_desktop/app.py`: the native window (pywebview), menus and file dialogs; `--self-test` runs every model.
- `propagon_desktop/ui/`: the page, without a build step.
- `.github/workflows/desktop.yml`: builds, installs and tests the app on macOS and Windows, and attaches the
  installers to a version release.

The sample map holds buildings from the Overture Maps Foundation and © OpenStreetMap contributors (ODbL).
