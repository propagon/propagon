"""Write docs/scenario-coverage.md from the scenario catalog."""
from pathlib import Path

from propagon import multimodal as mm

if __name__ == "__main__":
    c = mm.scenario_catalog()
    Path(__file__).resolve().parent.parent.joinpath("docs", "scenario-coverage.md").write_text(
        "# Scenario coverage\n\nA dataset for every scenario of every channel model in Propagon: "
        f"`propagon.multimodal.make_dataset(id)`.\n{len(c)} scenarios. Written by `python tools/build_coverage.py`; "
        "run it after adding a model.\n\nMETIS is missing: its parameter tables (deliverable D1.4) are no longer published.\n\n"
        + mm.catalog_table(c) + "\n", encoding="utf-8")
    print(len(c), "scenarios")
