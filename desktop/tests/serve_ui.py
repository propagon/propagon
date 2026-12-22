"""Serve the window's page without a window, for test_ui.js: prints the address and waits."""
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propagon_desktop.server import Api, Dialogs, Server  # noqa: E402

TMP = Path(tempfile.mkdtemp())


class Fixed(Dialogs):
    def open_file(self, types):
        return str(TMP / "setup.toml")

    def save_file(self, name, types):
        return str(TMP / name)

    def choose_folder(self):
        return str(TMP)


if __name__ == "__main__":
    print(Server(Api(Fixed(), maps_dir=TMP / "maps")).start().url, flush=True)
    time.sleep(3600)
