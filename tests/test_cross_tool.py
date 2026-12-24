"""The published comparison of four tools (docs/cross-tool.json) fits this version of Propagon: a part of it, repeated
here, gives the same coded bits and loses the same blocks. The other tools run in .github/workflows/cross-tool.yml."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
DOC = json.loads((ROOT / "docs" / "cross-tool.json").read_text(encoding="utf-8"))
_spec = importlib.util.spec_from_file_location("cross_tool_validation", ROOT / "tools" / "cross_tool_validation.py")
ct = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ct)


@pytest.fixture(scope="module")
def case():
    return ct.draw_case()


def published(link, tool, key, snr):
    """One entry per transport block: received or lost."""
    row = DOC["links"][link]
    return np.unpackbits(np.frombuffer(bytes.fromhex(row["results"][tool][key][row["snr_db"].index(snr)]), np.uint8)).astype(bool)


@pytest.mark.parametrize("link, snr, decoder, key, others", [(0, -4.5, "okfl", "blocks_flooding", ("sionna", "matlab")),
                                                             (1, 7, "ok", "blocks", ()), (2, 10, "okms", "blocks_min_sum", ())])
def test_same_blocks_as_published(case, link, snr, decoder, key, others):
    blocks = np.flatnonzero(np.arange(len(case["user"])) % 12 < 4)              # four of the twelve blocks of every user
    bits, _, _, llr = ct.transmit(case, link, [snr], blocks)
    assert hashlib.sha256(np.packbits(bits[:ct.SAVED].astype(np.uint8))).hexdigest() == \
        DOC["links"][link]["results"]["propagon"]["coded_bits_sha256"]
    ok = ct.received(case, link, llr, blocks, **ct.DECODERS[decoder])[0]
    assert 5 < ok.sum() < len(blocks) - 5                                       # some lost, some received
    np.testing.assert_array_equal(ok, published(link, "propagon", key, snr)[blocks])
    for tool in others:
        np.testing.assert_array_equal(ok, published(link, tool, "blocks", snr)[blocks])


def test_published_results_keep_the_limits(case):
    assert DOC["passed"] and set(DOC["tools"]) == {"propagon", "sionna", "neoradium", "matlab"}
    assert [(r["name"], r["mcs"], r["snr_db"]) for r in DOC["links"]] == [(x["name"], x["mcs"], x["snr"]) for x in ct.LINKS]
    for i, row in enumerate(DOC["links"]):
        r = row["results"]
        assert r["matlab"]["same_decision_percent"] == 100 and r["matlab"]["blocks"] == r["propagon"]["blocks_flooding"]
        assert r["sionna"]["same_decision_percent"] > 99.9
        for snr in row["snr_db"]:                   # Sionna's decoder runs all iterations; without its early stop, so does Propagon's
            sionna = published(i, "sionna", "blocks", snr)
            differ = np.flatnonzero(sionna != published(i, "propagon", "blocks_flooding", snr))
            if len(differ):
                llr = ct.transmit(case, i, [snr], differ)[3]
                ok = ct.received(case, i, llr, differ, early_stop=False, **ct.DECODERS["okfl"])[0]
                np.testing.assert_array_equal(ok, sionna[differ])


def test_snr_at():
    snr, bler = [0, 1, 2], np.array([1.0, 0.1 * 10 ** 0.5, 0.1 / 10 ** 0.5])
    assert ct.snr_at(snr, bler) == pytest.approx(1.5)
    assert ct.snr_at(snr, np.array([1.0, 0.9, 0.5])) is None
