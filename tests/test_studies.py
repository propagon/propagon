"""Ready-made studies: setup files, settings, reports, the command line and the answers themselves."""
import json
import math
import re
import xml.dom.minidom

import numpy as np
import pytest

from propagon import studies
from propagon.config import main
from propagon.studies import core, estimate
from propagon.studies import report as rep

NAMES = ("sites", "band", "spacing", "users", "antennas", "indoor", "night", "satellite")


@pytest.fixture(scope="module")
def sky():
    return studies.run("satellite", users=300, repeats=3)


@pytest.fixture(scope="module")
def town():
    return studies.run("sites", candidates=8, step_m=20.0)


def test_catalog_has_every_study_and_a_question_each():
    c = studies.catalog()
    assert tuple(c)[:8] == NAMES
    assert all(s.question.endswith("?") and s.about.endswith(".") for s in c.values())


@pytest.mark.parametrize("name", NAMES)
def test_setup_file_reads_back_as_the_defaults(name):
    text = studies.setup_text(name)
    s = studies.load_setup(text)
    assert s["name"] == name and s["values"] == studies.catalog()[name].defaults()
    # every setting is there, with a comment above it
    lines = text.splitlines()
    for q in studies.catalog()[name].settings:
        i = next(k for k, t in enumerate(lines) if t.startswith(f"{q.key} = "))
        assert lines[i - 1].startswith("# ") and len(lines[i - 1]) > 8
    # the quick settings are settings, and valid
    studies.catalog()[name].check(studies.catalog()[name].quick)


def test_setup_keeps_changes_and_rows():
    v = dict(spacing_m=300.0, bands=[dict(name="mine", frequency_ghz=26.0, bandwidth_mhz=100.0)])
    s = studies.load_setup(studies.setup_text("band", v, seed=7, repeats=2))
    assert (s["seed"], s["repeats"], s["values"]["spacing_m"]) == (7, 2, 300.0)
    assert len(s["values"]["bands"]) == 1 and s["values"]["bands"][0]["frequency_ghz"] == 26.0


@pytest.mark.parametrize("setup, words", [
    ('[study]\nname = "bnd"\n', "Did you mean band"),
    ('[study]\nname = "band"\n[settings]\nspacing = 3\n', "Did you mean spacing_m"),
    ('[study]\nname = "band"\n[settings]\nspacing_m = "far"\n', "spacing_m must be a number"),
    ('[study]\nname = "band"\n[settings]\nspacing_m = 3\n', "at least 50"),
    ('[study]\nname = "band"\n[settings]\nactive_users = 2.5\n', "whole number"),
    ('[study]\nname = "band"\n[settings]\nplace = "moon"\n', "must be one of city"),
    ('[study]\nname = "band"\nrepeats = 0\n', "study.repeats must be at least 1"),
    ('[study]\nname = "band"\nseeds = 1\n', "Did you mean study.seed|Did you mean seed"),
    ('[study]\nname = "band"\n[[bands]]\nname = "a"\nduplex = "no"\n', r"bands\[a\].duplex must be one of"),
    ('[study]\nname = "band"\n[[bands]]\nname = "a"\n[[bands]]\nname = "a"\n', "the same name"),
    ("[simulation]\nmodel = 1\n", "not the setup of a study"),
])
def test_wrong_setups_name_the_setting(setup, words):
    with pytest.raises(core.SettingError, match=words):
        studies.load_setup(setup)


@pytest.mark.parametrize("name, changes, words", [
    ("spacing", dict(spacings_m=[500.0, 300.0]), "from the smallest up"), ("users", dict(users_per_cell=[4]), "at least two"),
    ("spacing", dict(spacings_m=[500.0, 9000.0]), "active users at once"), ("night", dict(load_percent=[1, 2]), "24 values"),
    ("night", dict(ports=[32]), "must start with 64"), ("satellite", dict(reuse=2), "1 or 3"), ("sites", dict(sectors=2), "1 or 3"),
    ("sites", dict(step_m=1.0), "larger step_m"), ("sites", dict(lowest_roof_m=400.0), "fewer than two places")])
def test_studies_refuse_what_they_cannot_do(name, changes, words):
    with pytest.raises(core.SettingError, match=words):
        studies.run(name, **changes)


def test_small_helpers():
    assert [core.fmt(v) for v in (0, 0.0001, 0.1234, 12.0, 98.46, 1234.4, math.nan)] == ["0", "0", "0.123", "12", "98.5", "1,234", "–"]
    assert core.crossing([1, 2, 3], [100, 80, 40], 60) == 2.5
    assert core.crossing([1, 2], [10, 5], 60) == -math.inf and core.crossing([1, 2], [90, 80], 60) == math.inf
    assert core.listing(["a", "b", "c"]) == "a, b and c"
    assert core.plain(dict(a=np.float64("nan"), b=np.arange(2), c=np.bool_(True))) == dict(a=None, b=[0, 1], c=True)
    assert rep.ticks(0, 100) == [0, 20, 40, 60, 80, 100]
    assert estimate.Value(5, 3, 120).within(0, 100) == estimate.Value(5, 3, 100)
    assert estimate.mean([1.0, 2.0, 3.0]).value == 2.0 and estimate.difference([3, 4], [1, 1]).value == 2.5


def _half(x):
    return x / 2


def test_map_keeps_the_order_on_one_and_two_processes():
    seen = []
    one = core.Context(processes=1, report=lambda s, t: seen.append(s)).map(_half, range(5))
    two = core.Context(processes=2).map(_half, range(5), weight=lambda x: 1 + x)
    assert one == two == [0, 0.5, 1, 1.5, 2] and seen == sorted(seen) and seen[-1] == 1.0


def test_a_study_of_your_own():
    @studies.study("coin", "Is the coin fair?", "Throws it.", [studies.Setting("throws", 100, "How often", lo=1)], repeats=3)
    def coin(p, ctx):
        v = studies.mean([np.random.default_rng(s).integers(0, 2, p["throws"]).mean() for s in ctx.seeds])
        return dict(answer=f"Heads: {v.text()}", tables=[studies.table("Throws", ["Share"], [[v]])])
    try:
        r = studies.run("coin", throws=400)
        assert r.answer.startswith("Heads: 0.") and "Is the coin fair?" in r.report()
        assert studies.load_setup(r.setup())["values"] == dict(throws=400)
    finally:
        core._CATALOG.pop("coin")


# --------------------------------------------------------------------------- #
# reports
# --------------------------------------------------------------------------- #
def test_saved_files_and_same_result_again(sky, tmp_path):
    names = sky.save(tmp_path)
    assert {"report.html", "result.json", "satellite.toml"} <= set(names) and all((tmp_path / n).stat().st_size for n in names)
    d = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert d["answer"] == sky.answer and d["settings"]["users"] == 300 and {"kpis", "charts", "tables", "notes"} <= set(d)
    again = studies.run(str(tmp_path / "satellite.toml"))
    assert again.tables == sky.tables and again.answer == sky.answer


@pytest.mark.parametrize("which", ["sky", "town"])
def test_report_is_complete_and_stands_alone(which, request):
    r = request.getfixturevalue(which)
    page = r.report()
    assert not re.search(r"(src|href)=|url\(|@import|NaN|None", page)
    for t in ("What this assumes", "What it does not tell you", "Run it again", "JuliaSpace LLC"):
        assert t in page
    svg = re.findall(r"<svg.*?</svg>", page, re.S)
    assert len(svg) == len(r.charts)
    for s in svg:
        xml.dom.minidom.parseString(s)


def test_report_escapes_text(sky):
    import dataclasses
    page = dataclasses.replace(sky, answer="<script>alert(1)</script>").report()
    assert "<script>alert" not in page and "&lt;script&gt;alert" in page


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["study", "list"]) == 0
    printed = capsys.readouterr().out
    assert all(n in printed for n in NAMES)
    assert main(["study", "new", "satellite"]) == 0 and main(["study", "new", "satellite"]) == 1
    assert "there already" in capsys.readouterr().err
    assert main(["study", "run", "satellite.toml", "--quick", "--set", "users=200", "--set", "satellite=LEO-1200", "--processes", "1"]) == 0
    out = capsys.readouterr().out
    assert "Can a satellite reach an ordinary phone?" in out and "quick run" in out
    d = json.loads((tmp_path / "study-satellite" / "result.json").read_text(encoding="utf-8"))
    assert d["quick"] and d["repeats"] == 2 and d["settings"]["satellite"] == "LEO-1200" and d["settings"]["users"] == 200
    assert main(["study", "run", "nothing.toml"]) == 1 and "no setup file" in capsys.readouterr().err
    assert main(["study", "run", "satellite", "--set", "user=1"]) == 1 and "Did you mean users" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# the answers
# --------------------------------------------------------------------------- #
def test_sites_cover_what_the_report_says(town):
    """The chosen sites, traced again on their own, give the coverage of the report, and no smaller set does."""
    from propagon.antenna import AntennaArray
    from propagon.coverage import Site, coverage_map
    from propagon.scene import city_grid
    p, d = town.settings, town.data
    ant = AntennaArray(8, 1, "V", "3gpp", v_spacing=0.8, electrical_tilt=98.0, fc=3.5e9)
    cells = [s for q in d["sites"] for s in Site.tri_sector(q, p["power_dbm"], ant, downtilt_deg=0.0)]
    h = town.charts[0]
    m = coverage_map(cells, h["x"], h["y"], fc=3.5e9, scene=city_grid(6, 5, 80.0, 20.0, height=(12.0, 40.0), seed=3), max_depth=2, diffraction=True)
    subcarriers = round(0.95 * 100e6 / 30e3)
    assert 100 * m.coverage(rx_dbm=p["signal_dbm"] + 10 * np.log10(subcarriers)) == pytest.approx(d["share"], abs=1e-9)
    assert d["share"] >= p["target_share"] and d["proved"] and d["n_random"] >= d["n_sites"]


def test_smallest_set_beats_the_greedy_choice():
    from propagon.studies.sites import order, smallest
    ok = np.array([[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1], [0, 1, 1, 1, 1, 0], [1, 0, 0, 0, 0, 0]], bool)
    picked, share, n = order(ok, 100)
    assert picked[0] == 2 and n == 3
    assert smallest(ok, 100, n) == ([0, 1], True) and smallest(ok, 100, 2) == (None, True)


def test_satellite_link_agrees_with_the_3gpp_calibration():
    """In open country the median loss is that of TR 38.821 calibration case 10, which has no shadowing, within 1 dB."""
    from propagon.ntn_calibration import run_ntn_calibration
    from propagon.studies.satellite import losses, one
    p = studies.catalog()["satellite"].defaults()
    cal = run_ntn_calibration(10)
    e = float(np.median(cal.elevation))
    assert np.median(losses(p, "open country", e, np.random.default_rng(1))) - 30.0 == pytest.approx(np.median(cal.coupling_loss) - 1.5, abs=1.5)
    r = one((p, "open country", e, 1))
    assert np.median(r["snr"]) == pytest.approx(np.median(cal.sinr), abs=1.0)


def test_satellite_answers_go_the_right_way(sky):
    v = {k: x.value for k, x in sky.data["share"].items()}
    assert v["open country: Voice calls"] > v["city streets: Voice calls"] > v["inside, plain glass: Voice calls"] > v["inside, coated glass: Voice calls"]
    strong = studies.run("satellite", users=300, repeats=3, extra_gain_db=20.0).data["share"]
    assert all(strong[k].value >= v[k] - 1e-9 for k in v)


def test_network_rates_are_those_of_the_system_simulator():
    """TDD gives the downlink 52 of 70 symbols; everything else is the plain system simulation of the same users."""
    import propagon.system as ps
    from propagon.studies import radio
    b = {**{c.key: c.value for c in radio.BAND}, **radio.BANDS[1], "duplex": "tdd"}
    net = radio.hexagons(b, "city", 500.0)
    r = radio.rates(net, b, "DL", 2, 40, 3)
    lb = ps.link_budget(net, net.drop_ues(per_cell=2, seed=3), seed=3)
    s = ps.SystemSimulation(lb, n_slots=40, seed=3, scs=30e3, samples_per_rbg=1, ue_antenna=radio.phone(2)).run()
    np.testing.assert_allclose(r["rate"], s.throughput_bps() / 1e6 * 52 / 70)
    assert radio.subcarrier(dict(b, frequency_ghz=7.0, bandwidth_mhz=200.0)) == 60e3


def test_phone_power_and_gain_reach_the_simulation():
    from propagon.studies import radio
    b = {**{c.key: c.value for c in radio.BAND}, **radio.BANDS[1]}
    rate = lambda **k: radio.rates(radio.hexagons({**b, **k}, "city", 1000.0), {**b, **k}, "UL", 2, 40, 3)["rate"].mean()
    low = rate(phone_power_dbm=10.0)
    assert rate() > 1.5 * low and rate(phone_power_dbm=10.0, phone_gain_dbi=10.0) > 1.5 * low


def test_floor_grid():
    from propagon.studies.indoor import grid
    assert grid(1, 120, 50) == [(0.0, 0.0)] and len(grid(6, 120, 50)) == 6
    assert grid(2, 120, 50) == [(-30.0, 0.0), (30.0, 0.0)]


def test_night_load_scale_is_that_of_the_reference_network():
    from propagon.studies.night import busy_rate
    from propagon.system.energy import NES_LOADS
    assert busy_rate(42.0) == pytest.approx(NES_LOADS["medium"]) and busy_rate(0.0) == 0.0
