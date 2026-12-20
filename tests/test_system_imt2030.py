"""Tests of the System IMT-2030 evaluation (propagon.system.imt2030) and the
ns-3 export (propagon.system.ns3); the ns-3 run itself is checked by
examples/system/16_ns3.py."""
import json
from pathlib import Path

import numpy as np
import pytest

from propagon import AntennaArray
from propagon.system import DropRule, Network, imt2030, link_budget, ns3
from propagon.system.kpi import IMT2020

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_requirements_are_three_times_imt2020():
    r = imt2030.requirements()
    for scen, key in (("Indoor Hotspot", "InH-eMBB"), ("Dense Urban", "DenseUrban-eMBB"), ("Rural", "Rural-eMBB")):
        assert r["average_se"][scen]["dl"] == pytest.approx(3 * IMT2020[key]["se_avg"]["DL"])
        assert r["p5_se"][scen]["dl"] == pytest.approx(3 * IMT2020[key]["se_user_p5"]["DL"])
    assert r["peak_se"] == dict(dl=60.0, ul=30.0)
    assert r["peak_data_rate_gbps"] == dict(dl=36.0, ul=18.0)
    # the peak data rates are the peak spectral efficiencies over 600 MHz
    assert r["peak_data_rate_gbps"]["dl"] == pytest.approx(r["peak_se"]["dl"] * r["peak_assumed_bandwidth_mhz"] / 1e3)
    assert r["area_traffic_capacity_mbps_m2"]["dl"] == 40.0
    assert r["connection_density_per_km2"] == 1e6
    assert r["reliability"]["success"] == pytest.approx(1 - 1e-5)
    assert r["user_plane_latency_ms"] == dict(IC=4.0, HRLLC=1.0)
    assert "Rural (ISD 4 km, optional)" in r["average_se"]
    assert imt2030.scenario_38914("dense urban")["ISD"][0] == "Macro: 200 m"
    with pytest.raises(ValueError):
        imt2030.scenario_38914("Attributes")


def test_peak_rate_formula():
    p = imt2030.peak_rate(8, 10, 100e6, 30e3, "DL")
    # TS 38.306: 8 x 10 x 948/1024 x 273 x 12 / (1 ms / 28) x (1 - 0.14)
    want = 8 * 10 * 948 / 1024 * 273 * 12 * 28000 * 0.86
    assert p["rate_gbps"] * 1e9 == pytest.approx(want)
    assert p["n_prb"] == 273 and p["overhead"] == 0.14
    assert p["peak_se"] == pytest.approx(want / 100e6)
    ul = imt2030.peak_rate(4, 8, 100e6, 30e3, "UL")
    assert ul["overhead"] == 0.08 and ul["peak_se"] < 30
    two = imt2030.peak_rate(8, 10, 100e6, 30e3, "DL", n_carriers=2)
    assert two["rate_gbps"] == pytest.approx(2 * p["rate_gbps"]) and two["peak_se"] == pytest.approx(p["peak_se"])


def test_derived_kpis_and_scorecard():
    d = imt2030.derived_kpis(25.0, 0.8, 400e6, 12 / 6000)
    assert d["p5_user_data_rate_mbps"] == pytest.approx(320.0)
    assert d["area_traffic_capacity_mbps_m2"] == pytest.approx(0.002 * 400e6 * 25 / 1e6)
    rows = imt2030.scorecard(se={"DenseUrban-7GHz-128T": dict(avg=25.0, p5=0.8)},
                             peak={"DL": imt2030.peak_rate(8, 10, 100e6, 30e3, "DL")},
                             energy=imt2030.relative_energy({"zero load": 30.0}, 100.0))
    by = {r["kpi"].split(" (")[0]: r for r in rows}
    assert by["Average spectral efficiency, DL"]["met"] is True
    assert by["5th percentile user data rate, DL"]["value"] == pytest.approx(320.0)
    assert by["Peak spectral efficiency, DL"]["met"] is False             # 58.4 < 60 with NR's 8 layers
    assert by["Relative energy consumption, zero load"]["value"] == pytest.approx(0.3)
    assert by["Relative energy consumption, zero load"]["met"] is None


def test_sensing_check_against_system_2_results():
    s = json.loads((DOCS / "system-sensing.json").read_text())["runs"]["b1-multiple"]["summary"]
    c = imt2030.sensing_check(s)
    names = [r["kpi"] for r in c["rows"]]
    assert names[:3] == ["Detection probability", "False alarm probability", "Horizontal localization accuracy (m)"]
    assert c["rows"][0]["requirement"] == 0.95 and c["rows"][2]["requirement"] == 5.0
    assert c["all_met"] is all(r["met"] for r in c["rows"])
    bad = imt2030.sensing_check(dict(s, missed_detection=0.2))
    assert bad["rows"][0]["met"] is False and not bad["all_met"]


def test_cases_build_layouts():
    from propagon.system.imt2020_se import _layout
    for name, c in imt2030.IMT2030_CASES.items():
        lay = _layout(c)
        assert lay["fc"] == c.get("fc", lay["fc"]) and lay["bs"] == c["bs"]
        M, N, P = c["bs"]
        assert M * N * P <= 2304                                          # TR 38.914 limit at 7 GHz
        assert c["scenario"] in imt2030.SCENARIO_NAMES


def small_network():
    rng = np.random.default_rng(3)
    net = Network.hexagonal(500.0, n_rings=1, sectors=3, scenario="UMa", fc=3.5e9, bandwidth=20e6, power_dbm=46.0,
                            antenna=AntennaArray(1, 1, "V", "3gpp", fc=3.5e9), downtilt=12.0, wrap_around=False,
                            ue_rule=DropRule(indoor=0.0, in_car=0.0, min_distance=35.0))
    ues = net.drop_ues(2, rng=rng)
    return link_budget(net, ues, seed=1, association="rsrp")


def test_ns3_export_and_read(tmp_path):
    lb = small_network()
    f = ns3.export_network(lb, tmp_path, cells=range(6))
    lines = f.read_text().splitlines()
    kv = dict(ln.split(" ", 1) for ln in lines if ln and not ln.startswith(("#", "gnb ", "ue ")))
    assert kv["scenario"] == "UMa" and float(kv["fc_hz"]) == 3.5e9 and kv["gnb_element"] == "3gpp"
    assert kv["attach"] == "max_rsrp" and float(kv["gnb_downtilt_deg"]) == 12.0
    gnbs = [ln.split() for ln in lines if ln.startswith("gnb ")]
    ues = [ln.split() for ln in lines if ln.startswith("ue ")]
    assert len(gnbs) == 6
    users = np.load(tmp_path / "propagon_users.npy")
    assert len(ues) == len(users) and set(np.asarray(lb.serving)[users]) <= set(range(6))
    assert all(0 <= int(u[4]) < 6 for u in ues)
    assert float(gnbs[1][4]) == pytest.approx(lb.network.cells[1].azimuth)
    with pytest.raises(ValueError):
        ns3.export_network(lb, tmp_path, attach="nearest")
    g = ns3.export_network(lb, tmp_path / "s", attach="strongest", dump_pathloss=True, filename="other.txt")
    kv2 = dict(ln.split(" ", 1) for ln in g.read_text().splitlines() if ln and not ln.startswith(("#", "gnb ", "ue ")))
    assert kv2["attach"] == "strongest" and kv2["pathloss_file"].endswith("pathloss.txt")
    assert "pathloss_file" not in kv
    # a results file as the ns-3 program writes it
    rows = [f"{i} {int(u[4]) + 1} {i + 1} {u[4]} {5.0 + i} 100 50 1.5 {4.0 + i} 400" for i, u in enumerate(ues)]
    rows[0] = rows[0].replace(" 5.0 100 ", " -999 0 ")
    (tmp_path / "results.txt").write_text("# header\n" + "\n".join(rows) + "\n")
    r = ns3.read_results(tmp_path / "results.txt")
    assert np.isnan(r.sinr_db[0]) and r.ctrl_sinr_db[1] == pytest.approx(5.0)
    c = ns3.compare(lb, r, users=users, realizations=3)
    assert c["n_propagon"] == 3 * len(users) and c["n_ns3"] == len(users)
    assert len(c["cdf"]["propagon"]) == 51


def test_ns3_program_text(tmp_path):
    f = ns3.write_program(tmp_path)
    src = f.read_text()
    for token in ("NrHelper", "AttachToMaxRsrpGnb", "DlCtrlSinr", "DlDataSinr", "BearingAngle", "results",
                  "pathloss_file", "strongest", "GetElementFieldPattern"):
        assert token in src
    assert src == ns3.NS3_PROGRAM
