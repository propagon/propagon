"""Entry point of the packaged app (PyInstaller) and of ``python desktop/launch.py``."""
import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()               # the simulation processes start from this same program
    from propagon_desktop.app import main
    raise SystemExit(main())
