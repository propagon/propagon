"""Model hub: cards, hashes, reproducible checks, packed model files."""
import json
import warnings

import numpy as np
import pytest

from propagon.ai import hub

warnings.simplefilter("ignore")


def test_every_model_has_a_complete_card():
    cards = {c.id: c for c in hub.models()}
    assert set(cards) == set(hub.SPECS)
    for c in cards.values():
        assert c.summary and c.training and c.valid and c.metrics and c.limits
        assert c.parameters > 1000 and c.size_bytes > 0
        assert c.check["value"] == pytest.approx(c.check["value"]) and c.check["tolerance"] > 0
        assert hub.sha256(c.path()) == c.sha256, c.id
        md = c.markdown()
        for head in ("## Training data", "## Valid range", "## Accuracy", "## Limits", "## Reproducible check"):
            assert head in md
    assert hub.models("CSI") and all(c.task == "CSI" for c in hub.models("csi"))
    with pytest.raises(KeyError):
        hub.card("no-such-model")


def test_verify_reproduces_the_card():
    for mid in ("neural-receiver-16qam", "csi-compressor-129", "channel-link-diffusion"):
        r = hub.verify(mid)
        assert r["hash_ok"] and r["ok"], r
        assert r["value"] == pytest.approx(r["expected"], abs=1e-4)   # BLAS libraries differ in the last digits


def test_load_refuses_a_changed_file(tmp_path, monkeypatch):
    c = hub.card("neural-receiver-qpsk")
    bad = tmp_path / "rx.json"
    bad.write_text(c.path().read_text().replace("0", "1", 1))
    cards = {x.id: x for x in hub.models()}
    cards["neural-receiver-qpsk"].file = str(bad)
    monkeypatch.setattr(hub, "_builtin_cards", lambda: cards)
    with pytest.raises(ValueError):
        hub.load("neural-receiver-qpsk")


@pytest.mark.parametrize("model_id", ["neural-radio-map", "csi-compressor-80", "csi-predictor", "neural-receiver-qpsk"])
def test_every_kind_of_model_survives_a_file(tmp_path, model_id):
    model = hub.load(model_id)
    hub.save_model(tmp_path / "m.json", hub.card(model_id), model.to_dict())
    again, card = hub.load_file(tmp_path / "m.json")
    assert type(again) is type(model) and card.id == model_id
    assert json.dumps(again.to_dict(), sort_keys=True) == json.dumps(model.to_dict(), sort_keys=True)


def test_save_load_register_and_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "_EXTRA", {})
    pred = hub.load("csi-predictor")
    c = hub.ModelCard.from_dict(dict(hub.card("csi-predictor").to_dict(), id="my-predictor", name="Mine"))
    path = tmp_path / "mine.json"
    hub.save_model(path, c, pred.to_dict())
    m2, c2 = hub.load_file(path)
    assert c2.id == "my-predictor" and c2.source == "file"
    assert json.dumps(m2.to_dict(), sort_keys=True) == json.dumps(pred.to_dict(), sort_keys=True)
    assert "my-predictor" in hub.register(tmp_path)
    assert hub.card("my-predictor").name == "Mine" and hub.load("my-predictor") is not None
    d = json.loads(path.read_text())
    d["payload"]["n_obs"] += 1
    (tmp_path / "bad.json").write_text(json.dumps(d))
    with pytest.raises(ValueError):
        hub.load_file(tmp_path / "bad.json")

    # a remote index served from files
    site = tmp_path / "site"
    site.mkdir()
    src = hub.card("neural-receiver-64qam").path()
    (site / src.name).write_bytes(src.read_bytes())
    (site / "mine.json").write_bytes(path.read_bytes())
    idx = hub.index()
    idx["models"] = [m for m in idx["models"] if m["id"] == "neural-receiver-64qam"]
    idx["models"].append(dict(id="my-predictor", url="mine.json", sha256=hub.sha256(path)))
    (site / "index.json").write_text(json.dumps(idx))
    url = (site / "index.json").as_uri()
    rx, rc = hub.fetch("neural-receiver-64qam", url, cache=tmp_path / "cache")
    assert rc.source == "download" and rx.scheme == hub.load("neural-receiver-64qam").scheme
    m3, c3 = hub.fetch("my-predictor", url, cache=tmp_path / "cache")
    assert c3.id == "my-predictor"
    idx["models"][0]["sha256"] = "0" * 64
    (site / "index.json").write_text(json.dumps(idx))
    with pytest.raises(ValueError):
        hub.fetch("neural-receiver-64qam", url, cache=tmp_path / "cache2")


def test_table_lists_every_model():
    t = hub.table()
    assert all(f"`{c.id}`" in t for c in hub.models())
