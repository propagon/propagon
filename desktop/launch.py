"""Entry point of the packaged app (PyInstaller) and of ``python desktop/launch.py``."""
import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()               # the simulation processes start from this same program
    if sys.argv[1:2] == ["--runner"]:              # a program or the console of the Code workspace
        from propagon_desktop import system
        from propagon_desktop.ide import runner
        system.prepare(log=False)
        raise SystemExit(runner.main(sys.argv[2:]))
    if sys.argv[1:2] in (["-m"], ["-c"]) or sys.argv[1:2] and sys.argv[1].endswith(".py"):
        from propagon_desktop.scripts import as_python     # a program that starts Python through sys.executable
        raise SystemExit(as_python(sys.argv[1:]))
    from propagon_desktop.app import main
    raise SystemExit(main())
