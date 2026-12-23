# Propagon desktop

The simulator in a window for macOS and Windows: place transmitters and receivers on a map, run, look at
paths, delay profiles and coverage in 2D and 3D, and save the results. Simulations run on your computer with
the same Python code as `propagon run setup.toml`; only "Download a place" and downloading cities use the internet.

It has eight workspaces:

| Workspace | What it does |
|---|---|
| Home | Nine examples that start with one click, and your recent runs |
| Channel | One scene on a map: ray tracing, coverage maps with sector antennas or the antenna files of manufacturers (MSI), a material for each building, ray tracing with 3GPP clusters, 3GPP TR 38.901, the measurement-based model. Compares coverage maps with your own field measurements (CSV) and saves them for Google Earth (KMZ) and mapping software (GeoTIFF) |
| Link | 19 studies of the physical layer: the coded 5G NR chain, codes, estimation, MIMO, beams, HARQ, hardware, 6G waveforms, sensing, neural receivers, conformance, satellites, surfaces |
| System | 32 studies of whole networks: coverage, scheduling, XR, massive and cell-free MIMO, handover, duplex, energy, satellites, drones, the IMT-2030 scorecard, 3GPP calibration, ray-traced cities, planning, sidelink; phones with every protocol from the radio to the app: web pages, video, calls, games, queues, handovers, sleep, connecting, network slices with an O-RAN controller; recordings of streets with camera, LiDAR and radio, datasets of more than 90 scenarios, and the AI benchmarks with a ranking of your own predictions |
| Cities | The Propagon Atlas ([DOI 10.5281/zenodo.25509358](https://doi.org/10.5281/zenodo.25509358)): download any of 100 traced cities, look at them, make channel datasets, open their maps in Channel |
| Twin | A 3D editor for buildings, cells and vehicles with coverage maps, paths and "what if" questions, and a live twin that follows a recording, a UDP port or a practice network ([how it works](https://propagon.github.io/docs/live-twin/)) |
| Runs | Every finished simulation: open it again, compare up to six, make a report |
| Code | A Python editor for your programs and projects, with every example of this repository, a debugger, a console and environments with any package |

The Windows installer, or the first start on a Mac, asks which cities to download: 9 starter cities (162 MB), all
100 (4.8 GB) or none. Downloads run in the background and go on after a restart. They come from the GitHub release
`atlas-1`, which holds the same files as Zenodo, and are kept in `~/.cache/propagon/atlas`, shared with
`propagon.atlas` in Python. For a silent install on Windows: `Propagon-<version>-windows-setup.exe /VERYSILENT /CITIES=starter`.

Every study can run for several values of one setting and compares the results.
The studies start small, so that a first result takes seconds to about two minutes; raise blocks, drops or slots for
smooth curves. The four examples that need PyTorch or pyarrow say so; create an
environment with them in the Code workspace.

## Runs

Every finished simulation of Channel, Link and System is kept on this computer with its settings, results and a picture
of the map. **Runs** lists them: open one again, tick up to six of a kind to compare their curves, results and settings,
or make a report, one HTML page that any browser opens and prints. The oldest go after 300 runs or 2 GB; runs marked
Keep stay.

## Writing programs

- **Editor**: suggestions while you type (Tab or Enter takes one), the parameters of a call, documentation on hover,
  go to definition, rename in all files, problems marked with fixes, formatting, find and replace, several cursors.
  "Shortcuts" below the editor lists the keys; they are those of VS Code.
- **Projects**: open a folder and work on several files in tabs. Unsaved text comes back after a restart, and a file
  that another program changed is never overwritten without a question.
- **Console**: Shift+Enter runs the line or the selection and keeps the variables; the Variables tab lists them.
- **Environments**: create one with Python 3.10 to 3.13 and any packages from PyPI, or add one you already have. The app
  downloads Python itself, so nothing has to be installed first. PyTorch comes in the version for the graphics card.
  Propagon is always included. Environments are in `~/Library/Application Support/Propagon` on a Mac and
  `%LOCALAPPDATA%\Propagon` on Windows.

Suggestions, problems and formatting work offline, and no code leaves the computer.

## Datasets

The Dataset tab makes big datasets: channel matrices for every outdoor point of a grid on the map, or the
TR 38.843 datasets of `propagon.ai`. A dataset is a folder of parts. Stop, a crash or a restart loses only the
part being written, and Continue goes on with the missing ones; the data is the same either way. The app keeps
the computer awake while it works. The folder holds the map and `job.json`, so another computer can fill it:

```
cd desktop && python -m propagon_desktop.jobs run /path/to/folder --processes 16
```

Ray tracing uses all processor cores. The forms of the app do not use a graphics card; a program in an environment
with PyTorch can.

## Install

New releases carry no installers for now. The steps under "Develop" build them:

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
- `propagon_desktop/parallel.py`: large coverage maps on every processor core, with the numbers of one core.
- `propagon_desktop/history.py`: the finished runs. `ui/home.js`: Home, Runs, comparisons and reports.
- `propagon_desktop/measured.py`: field measurements next to a coverage map. `geo.py`: KMZ and GeoTIFF files.
- `propagon_desktop/ui/theme.js`: light or dark; the colours are at the top of `app.css`, `charts.js` and `map.js`.
- `propagon_desktop/worker.py`: runs simulations in a process of their own, so Stop works at once.
- `propagon_desktop/jobs.py`: dataset folders, filled part by part.
- `propagon_desktop/server.py`: serves the page and the calls on 127.0.0.1, protected by a token.
- `propagon_desktop/studies/`: the studies of Link and System. A study is a function with a list of form fields; the
  window builds the form and draws the charts it returns, so a new study needs no JavaScript.
- `propagon_desktop/twin.py`: the Twin workspace. It is the page of `propagon.twin.Studio`, whose process and local server run
  beside the window; the window opens and saves its files. The site is kept after every change, so nothing is lost at the end.
- `propagon_desktop/library.py`: downloads of the cities, their view and datasets. `scripts.py`: runs programs and
  the console.
- `propagon_desktop/ide/`: suggestions (jedi) and problems (ruff) in a process of their own, environments (uv), files.
  `runner.py` runs inside the chosen environment and uses only the standard library.
- `editor/`: the text editor (CodeMirror 6). After a change: `npm install && npm run build`, which writes
  `propagon_desktop/ui/editor.js` and the licences; both are committed.
- `propagon_desktop/app.py`: the native window (pywebview), menus and file dialogs; `--self-test` runs every model
  and each workspace.
- `propagon_desktop/ui/`: the page; all but `editor.js` is without a build step.
- `.github/workflows/desktop.yml`: builds, installs and tests the app on macOS and Windows. It attaches the
  installers to a version release only while the repository variable `ATTACH_INSTALLERS` is `yes`.

The sample map holds buildings from the Overture Maps Foundation and © OpenStreetMap contributors (ODbL).
