"""tools/remake_summary.py on a made-up remake folder."""
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
rs = importlib.import_module("remake_summary")


def test_summary_counts_heights_sizes_and_rises(tmp_path, capsys):
    idx = {"a": dict(n_buildings=100, rx_sets={"grid": 10}, bytes=300, n_paths=50, seconds=10, country="X",
                     height_sources={"height": 0.2, "eubucco-0.1": 0.8}),
           "b": dict(n_buildings=300, rx_sets={"grid": 20}, bytes=900, n_paths=70, seconds=20, country="Y",
                     height_sources={"assumed": 1.0})}
    rep = {"a": dict(bytes_before=100, assumed_before=0.8, before=dict(n_paths=40, in_view={"28GHz": 0.5},
                                                                      no_path={"28GHz": 0.01}),
                     after=dict(in_view={"28GHz": 0.4}, no_path={"28GHz": 0.2})),
           "b": dict(bytes_before=500, assumed_before=1.0, before=dict(n_paths=60, in_view={"28GHz": 0.3},
                                                                      no_path={"28GHz": 0.0}),
                     after=dict(in_view={"28GHz": 0.3}, no_path={"28GHz": 0.0}))}
    (tmp_path / "index.json").write_text(json.dumps({"scenarios": idx}))
    (tmp_path / "remake_report.json").write_text(json.dumps(rep))
    assert rs.main([str(tmp_path), "--json", str(tmp_path / "s.json")]) == 0
    out = capsys.readouterr().out
    assert "2 places, 30 users, 400 buildings" in out
    assert "size 0.00 -> 0.00 GB (x2.00)" in out
    assert "assumed 75.0 %" in out and "eubucco-0.1 20.0 %" in out           # shares of all buildings
    assert "guessed (assumed) heights: 95.0 % -> 75.0 %" in out
    assert "Y 1" in out and "b 100 %" in out
    assert "rose by more than 5 points: 1" in out and "a: 1.0 -> 20.0 %" in out
    assert json.loads((tmp_path / "s.json").read_text())["a"]["paths_before"] == 40
