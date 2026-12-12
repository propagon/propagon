"""Check the implemented Rel-19 tables against cell text extracted from the
official TR 38.901 V19.5.0 Word file (tools/extract_38901_tables.py)."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from propagon.scenarios import SMa, UMa, UMi

DATA = json.loads((Path(__file__).parent / "data" / "tr38901_v19_lsp_tables.json").read_text(encoding="utf-8"))


def evaluate(expr: str, fc: float) -> float:
    e = expr.split("/")[0].replace("–", "-").replace("−", "-").strip().rstrip(",")
    if e.startswith("max("):  # cluster DS style cells are not compared here
        raise ValueError(e)
    e = re.sub(r"log10\(", "np.log10(", e)
    e = re.sub(r"(\d)\s*np\.log10", r"\1*np.log10", e)
    return float(eval(e, {"np": np, "fc": fc}))  # noqa: S307 - trusted test data


SCEN = {"UMa": (UMa, 6.0, 25.0), "UMi": (UMi, 2.0, 10.0), "SMa": (SMa, 0.0, 35.0)}


@pytest.mark.parametrize("case", [k for k in DATA if not k.startswith("_")])
@pytest.mark.parametrize("fc", [7.0, 12.0, 24.0])
def test_lsp_table_matches_spec(case, fc):
    name, state = case.split("/")
    cls, f_floor, h_bs = SCEN[name]
    p = cls().params(state, fc, 200.0, 1.5, h_bs)
    f = max(fc, f_floor)  # Table notes 6/7: UMa below 6 GHz uses 6, UMi below 2 GHz uses 2
    row = DATA[case]
    for lsp in ("DS", "ASD", "ASA", "ZSA"):
        assert p.mu[lsp] == pytest.approx(evaluate(row[f"mu_{lsp}"], f), abs=1e-9), (lsp, "mu")
        assert p.sigma[lsp] == pytest.approx(evaluate(row[f"sigma_{lsp}"], f), abs=1e-9), (lsp, "sigma")
    assert p.r_tau == pytest.approx(float(row["r_tau"]))
    assert p.n_clusters == int(row["N"])
    assert p.c_asa == pytest.approx(float(row["c_asa"]))
    assert p.c_zsa == pytest.approx(float(row["c_zsa"]))
    assert p.zeta == pytest.approx(float(row["zeta"]))
    assert p.c_asd == pytest.approx(evaluate(row["c_asd"], f))
