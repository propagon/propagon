"""Entry point of the packaged app (PyInstaller) and of ``python desktop/launch.py``."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()               # the simulation processes start from this same program
    if sys.argv[1:2] == ["--script"]:              # a program of the Code workspace
        from propagon_desktop.scripts import execute
        raise SystemExit(execute(sys.argv[2:]))
    from propagon_desktop.app import main
    raise SystemExit(main())
