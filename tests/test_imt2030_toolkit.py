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


def test_report_texts():
    from propagon.imt2030.linkbudget import _cell
    from propagon.imt2030.report import _input
    assert [_cell(v) for v in (2e7, 6986123.4, 1491.2, 0.5, -165.04, 1e-5, "UMa NLOS")] == \
        ["20,000,000", "6,990,000", "1,490", "0.50", "-165.0", "1e-05", "UMa NLOS"]
    assert [_input(*x) for x in (("median_sinr_db", 4.8381), ("line_of_sight", False), ("speed_ms", [1.0, 3.0]),
                                 ("satisfied_share", {"6": 0.81, "4": 0.92}), ("load", None))] == \
        ["median SINR dB: 4.838", "line of sight: no", "speed m/s: 1, 3", "satisfied share: 0.81 at 6, 0.92 at 4", "load: -"]
    ev = t.Evaluation().run("calculated")
    md, html = t.report(ev), t.report(ev, format="html")
    s = ev.summary()
    stated = sum(r["op"] is None and r["met"] is True for r in ev.rows())
    assert stated and md.count("| stated |") == html.count('class="stated short"') == stated
    assert f"{s['met']} are met ({stated} of them by a statement" in md and "Peak spectral efficiency: IC, DL" in md
    assert html.count("<table>") == html.count("</table>") == html.count("<div>") == html.count("</div>")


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
    assert "35.06" in capsys.readouterr().out
    before = open(e).read()
    assert main(["imt2030", "run", "--plan", "calculated", "--resume", "--out", e]) == 0       # nothing left to run
    assert "[1/" not in capsys.readouterr().out and open(e).read() == before
    assert main(["imt2030", "report", e, "--out", r]) == 0
    assert main(["imt2030", "verify", e, "--only", "peak"]) == 0
    assert "DIFFERENT" not in capsys.readouterr().out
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


def test_link_level_channel_of_the_uplink():
    from propagon.imt2030.simulate import _Fading, _link_channel, _link_model, _medians, case
    c = case("RU-IC", "A")
    ch = _link_channel(c, np.arange(3) * 1e-3, 120.0, False, np.random.default_rng(0))
    assert ch.coeff.shape[:3] == (3, 8, 2)                              # receive chains first, then the phone's antennas
    m, mu = _link_model("DU-IC", 4e9, False), _medians("DU-IC", 4e9, False)
    assert m.rms_delay_spread() == pytest.approx(10 ** mu["DS"], rel=1e-3)
    assert m.angle_spread("aod") == pytest.approx(10 ** mu["ASD"], rel=0.02)    # the base station sees the narrow spread
    f = _Fading(c, 1, False, 100)
    assert f.gain.mean() == pytest.approx(f.chains * 1.4, rel=0.35)              # 8 chains and the better of two antennas
    assert f.estimated(10.0) < 10.0 < f.estimated(10.0, 2) < 20.0


def test_connection_density_against_a_company():
    """The link-level step with a company's SINR distribution of TR 37.910."""
    from pathlib import Path
    d = json.loads((Path(__file__).parents[1] / "docs" / "imt2030-companies.json").read_text())["companies"]["connection_density"]
    c = t.nr_reference()
    c.antennas["UMa-MC/A"] = dict(bs=(8, 1, 2), txru=(1, 1), ue=(1, 1, 1))
    x = dict(sinr_db=np.array(d["sinr_db"]["Huawei (NR)"]), prb=1.0, iot_db=0.0, chains=2)
    from propagon.imt2030.simulate import case
    x["case"] = case("UMa-MC", "A", c)
    r = t.connection_density("A", c, sinr=x, overhead=0.0, states=60)["connection_density/UMa-MC/UL"]
    assert r["value"] * 0.18 / 10 == pytest.approx(d["per_km2_in_180_khz"]["Huawei"], rel=0.2)
    with pytest.raises(ValueError, match="at most 10 MHz"):
        t.connection_density("A", c, sinr=x, bandwidth_hz=50e6)


def test_uplink_round_robin():
    from propagon.imt2030.simulate import MESSAGE_GRANT
    x = t.uplink_sinr("UMa-MC", "A", slots=4, warmup=1, **MESSAGE_GRANT)
    assert x["chains"] == 8 and 1.0 <= x["prb"] < 1.5 and x["sinr_db"].size > 400
    assert np.percentile(x["sinr_db"], 5) < np.median(x["sinr_db"]) < 15
    with pytest.raises(ValueError, match="scheduler"):
        t.uplink_sinr("UMa-MC", "A", scheduler="fifo")


def test_uplink_receiver_estimates_interference():
    from propagon.imt2030.simulate import _drops, _uplink, case
    from propagon.system.imt2020 import bs_array_imt2020, ue_array_imt2020
    c = case("InH-IC", "A")
    lb = next(iter(_drops(c, 1, 4, 0)))
    kw = dict(max_layers=8, snapshots=1, slots=3, warmup=8, n_sites=12)
    exact, long, short = (_uplink(c, lb, 1, covariance_re=k, **kw).cell_bits.mean() for k in (float("inf"), 1500, None))
    assert abs(long / exact - 1) < 0.1                      # many samples: as good as an exact covariance
    assert 0.5 * exact < short < 0.9 * exact
    # layer SINRs against filters built one by one, with a covariance that is not the true one
    u = t.UplinkMIMO(lb, bs_antenna=bs_array_imt2020(c)[0], ue_antenna=ue_array_imt2020(c), seed=1, max_rank=1, **kw)
    u._prepare()
    u.rank = np.ones(u.U, int)
    u.on = np.ones((u.U, 1), np.float32)
    u.on_c = np.zeros((u.C, u.nmax, 1), bool)
    for k, m in enumerate(u.members):
        u.on_c[k, :len(m)] = True
    R = u._covariance(0, np.ones((u.U, u.F), bool))
    X, (Y, d) = u._own(0), u._estimate(R, 100)
    Rh = Y @ np.swapaxes(Y.conj(), -1, -2) + d[..., None, None] * np.eye(u.Nb)
    sel = np.repeat(u.on_c[:, None, :, 0], u.F, 1)
    L = sel.sum(2)
    A = u._whiten(Y, d, X)
    Q, P0 = np.swapaxes(X.conj(), -1, -2) @ A, np.swapaxes(A.conj(), -1, -2) @ R @ A
    got = u._sinr(Q.astype(complex), sel, L, P0.astype(complex))
    f = next(k for k in range(u.C) if L[k, 0] > 1)
    H, g = X[f, 0][:, :L[f, 0]].astype(complex), 1 + L[f, 0] / u.gain
    W = np.linalg.solve(H @ H.conj().T + g * Rh[f, 0], H)
    T = np.abs(W.conj().T @ H) ** 2
    noise = g * np.real(np.einsum("ik,ij,jk->k", W.conj(), R[f, 0], W))
    want = np.diag(T) / (T.sum(1) - np.diag(T) + noise)
    assert np.allclose(got[f, 0, :L[f, 0], 0], want, rtol=2e-2)
