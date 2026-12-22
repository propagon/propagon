"""IMT-2030 evaluation toolkit (propagon.imt2030)."""
import json
import math
import zipfile

import numpy as np
import pytest

from propagon import imt2030 as t
from propagon.config import main


def test_requirements_and_configurations():
    rows = t.requirements()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) == 55
    assert len(t.requirements(optional=False)) == 51
    by = {r["id"]: r for r in rows}
    assert by["average_se/InH-IC/DL"]["value"] == 27 and by["mobility/RU-IC/UL/500"]["value"] == 0.675
    assert t.meets(by["average_se/InH-IC/DL"], 27.0) and not t.meets(by["average_se/InH-IC/DL"], 26.9)
    assert t.meets(by["user_latency/HRLLC"], 1.0) and t.meets(by["ai"], True) and t.meets(by["ai"], None) is None
    lat = by["composite/DU-IC/latency"]
    assert t.meets(lat, dict(DL=9, UL=29)) and not t.meets(lat, dict(DL=11, UL=20)) and t.meets(lat, dict(total=39))
    assert t.configuration("DU-IC", "B")["fc"] == 7e9
    with pytest.raises(ValueError):
        t.configuration("InF-ISAC", "A")
    assert {d["status"] for d in t.documents()} == {"published", "draft", "waiting"}


def test_acceptance_rules():
    rows = t.requirements(optional=False)
    full = {r["id"]: True for r in rows}
    assert t.acceptance(full)["final"] == "met"
    # one urban requirement missed: still three IC environments are needed, so nothing passes but a component
    a = t.acceptance(dict(full, **{"p5_se/DU-IC/UL": False}))
    assert a["environments"]["DU-IC"] == "not met" and a["submission"] == "not met" and a["component"] == "met"
    a = t.acceptance(dict(full, **{"positioning/UMa-ISAC": False}))
    assert a["submission"] == "met" and a["final"] == "not met"
    assert t.acceptance({})["final"] == "incomplete"


def test_candidate_files(tmp_path):
    c = t.nr_reference()
    assert t.Candidate.load(c.save(tmp_path / "c.json")) == c
    p = tmp_path / "c.toml"
    p.write_text('name = "x"\n[[carriers]]\nbandwidth_hz = 1e8\nscs_hz = 3e4\nfr = "FR1"\n')
    assert t.Candidate.load(p).bandwidth_hz == 1e8
    with pytest.raises(ValueError, match="unknown candidate fields"):
        t.Candidate.from_dict(dict(name="x", layers=3))


def test_calculated_requirements():
    c = t.nr_reference()
    p = t.peak(c)
    assert p["peak_data_rate/DL"]["value"] == pytest.approx(p["peak_se/DL"]["value"] * 0.6)
    assert t.user_data_rate(c, 0.5)["user_data_rate/DU-IC/DL"]["value"] == pytest.approx(300)
    assert t.area_traffic_capacity(c, 27.0)["area_traffic_capacity/InH-IC/DL"]["value"] == pytest.approx(32.4)
    e = t.energy_unloaded(c)["energy/unloaded"]
    assert 0 < e["value"]["device"] < e["value"]["network"] < 1


def test_channel_tables_against_the_report():
    rows = t.compare_channel_tables(7.0)
    assert len(rows) > 1100
    bad = {(r["table"], r["where"], r["parameter"]) for r in rows if not r["same"]}
    assert bad == {("A-18", x, "correlation distance") for x in ("InF", "UMi", "UMa")} | {("A-30", "CDL-i row 14", "aod")}


def test_shadow_margin_covers_the_area():
    m = t.shadow_margin(0.95, 8.0, 3.7)
    r = np.sqrt((np.arange(20000) + 0.5) / 20000)                    # uniform over the disc
    x = (m - 37 * np.log10(r)) / 8.0
    cover = np.mean([0.5 * math.erfc(-v / math.sqrt(2)) for v in x[::20]])
    assert cover == pytest.approx(0.95, abs=1e-3)


@pytest.mark.parametrize("env", ["InH-IC", "DU-IC", "RU-IC", "UMa-MC", "InF-HRLLC"])
def test_link_budget_formulas(env):
    rows = t.link_budget_table(env)
    for d in ("DL", "UL"):
        x = {r["item"]: r[d] for r in rows if r["item"]}
        assert x["9a"] == pytest.approx(x["3"] + x["4"] + x["5"] + x["6"] - x["8"])
        assert x["9b"] == pytest.approx(x["3"] + x["4"] + x["5"] - x["7"] - x["8"])
        assert x["16"] == pytest.approx(10 * math.log10(10 ** ((x["13"] + x["14"]) / 10) + 10 ** (x["15"] / 10)))
        assert x["22b"] == pytest.approx(x["18"] + x["19b"] + x["20"] - x["21b"])
        for k in "ab":
            assert x["29" + k] == pytest.approx(x["23" + k] - x["25"] + x["26"] - x["27"] + x["28"] - x["12"])
            assert x["31" + k] == pytest.approx(math.pi * x["30" + k] ** 2)
    assert "| (30b) |" in t.format_link_budget(rows)


def test_evaluation_save_verify_report(tmp_path):
    ev = t.Evaluation(evaluator="Test <lab>").run("calculated")
    s = ev.summary()
    assert s["met"] + s["not_met"] + s["open"] == s["total"] == 51 and s["not_met"] == 2
    ev.add_external("p5_se/DU-IC/DL", 0.7, "measured, file x.csv")
    assert ev.results["user_data_rate/DU-IC/DL"]["value"] == pytest.approx(420)      # follows from it
    with pytest.raises(ValueError, match="evidence"):
        ev.add_external("mobility/RU-IC/UL/120", 2.0, " ")
    with pytest.raises(ValueError, match="unknown requirement"):
        ev.add_external("speed", 2.0, "x")
    p = ev.save(tmp_path / "e.json")
    again = t.Evaluation.load(p)
    assert again.to_dict() == ev.to_dict()
    assert all(r["same"] for r in again.verify())
    html = t.report(ev, tmp_path / "r.html")
    assert "Test &lt;lab&gt;" in html and "external" in html and "It is not a 6G proposal" in html
    md = t.report(ev)
    assert "3GPP 6G radio specifications | waiting" in md and "## Without a result" in md
    d = json.loads(open(p).read())
    d["results"]["peak_se/DL"]["value"] = 99.0
    open(p, "w").write(json.dumps(d))
    with pytest.raises(ValueError, match="changed"):
        t.Evaluation.load(p)


def test_results_of_two_configurations_stay_together():
    ev = t.Evaluation()

    def out(cfg, avg, p5):
        i = dict(configuration=cfg)
        return {"average_se/DU-IC/UL": dict(value=avg, how="", inputs=i), "p5_se/DU-IC/UL": dict(value=p5, how="", inputs=i)}
    ev._add("spectral_efficiency", {}, out("DU-IC/A", 17.0, 0.5), 0)
    ev._add("spectral_efficiency", {}, out("DU-IC/B", 30.0, 0.1), 0)   # misses one: A stays, both rows
    assert ev.results["average_se/DU-IC/UL"]["value"] == 17.0 and ev.results["p5_se/DU-IC/UL"]["value"] == 0.5
    other = t.Evaluation()
    other._add("spectral_efficiency", {}, out("DU-IC/A", 18.0, 0.6), 0)
    ev.merge(other)
    assert ev.results["average_se/DU-IC/UL"]["value"] == 18.0 and ev.results["average_se/DU-IC/UL"]["run"] == 2


def _docx(path, rows):
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    box = '<w:p><w:r><w:sym w:font="x" w:char="F072"/></w:r><w:r><w:t> {}</w:t></w:r></w:p>'

    def tc(x):
        return f"<w:tc>{x if x.startswith('<') else f'<w:p><w:r><w:t>{x}</w:t></w:r></w:p>' if x else '<w:p/>'}</w:tc>"
    body = "".join("<w:tr>" + "".join(tc(c) for c in (
        "5.2.4.3.1" if i == 0 else "", "IC", "", "", "", "N/A" if r["optional"] else box.format("Yes") + box.format("No"), ""))
        + "</w:tr>" for i, r in enumerate(rows))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="{w}"><w:body><w:tbl>{body}</w:tbl></w:body></w:document>')


def test_fill_word_template(tmp_path):
    pytest.importorskip("lxml")
    ev = t.Evaluation().run("calculated")
    src = tmp_path / "a.docx"
    _docx(src, t.requirements())
    n = t.fill_template(ev, src, tmp_path / "b.docx", link_budgets=False)
    assert n["results"] == len(ev.results)
    text = zipfile.ZipFile(tmp_path / "b.docx").read("word/document.xml").decode()
    assert text.count("\u2612") == len(ev.results) and "35.06" in text
    _docx(src, t.requirements()[:-1])
    with pytest.raises(ValueError, match="another edition"):
        t.fill_template(ev, src, tmp_path / "b.docx", link_budgets=False)


def test_command_line(tmp_path, capsys):
    e, r = str(tmp_path / "e.json"), str(tmp_path / "r.md")
    assert main(["imt2030", "run", "--plan", "calculated", "--out", e]) == 0
    assert main(["imt2030", "report", e, "--out", r]) == 0
    assert main(["imt2030", "verify", e, "--only", "peak"]) == 0
    assert "35.06" in capsys.readouterr().out
    assert main(["imt2030", "report", str(tmp_path / "none.json")]) == 2


def test_factory_sensing():
    f = t.FactorySensing(t.configuration("InF-ISAC", "A", "sensing"), targets=3, cpi_ms=50.0)
    r = f.drop(0)
    assert r.n_targets == 3 and r.n_missed == 0 and r.n_false == 0 and r.h_err.max() < 2
    assert f.drop(1, 0).n_objects == 0


def test_simulated_requirements_small():
    m = t.mobility("RU-IC", 120.0)["mobility/RU-IC/UL/120"]
    assert m["value"] > 1.2 and m["inputs"]["residual_error"] < 0.01
    p = t.positioning("InF-ISAC", users=20)["positioning/InF-ISAC"]
    assert p["value"] < 0.75
    u = t.spectral_efficiency("RU-IC", direction="UL", slots=4, warmup=6, ues_per_trxp=4)
    assert 1 < u["average_se/RU-IC/UL"]["value"] < 15
    assert set(t.spectral_efficiency("RU-IC", "D", "UL", slots=4, warmup=6, ues_per_trxp=4)) == \
        {"average_se/RU-IC-D/UL", "p5_se/RU-IC-D/UL"}
