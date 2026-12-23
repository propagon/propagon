"""Check the uplink evaluations of propagon.imt2030 against published results.

Reports ITU-R M.2576 to M.2578 are new, nobody has published an evaluation
with them yet. Their predecessors were used by the companies in 3GPP for
IMT-2020 (3GPP TR 37.910), and four uplink methods are nearly the same:
spectral efficiency, mobility, connection density and the uplink SINR behind
the last two. This tool runs the functions of propagon.imt2030 with the
companies' antennas and power control and writes both sides to a JSON file.

The companies' numbers are read from the official attachments of
TR 37.910 V19.0.0 (www.3gpp.org/ftp/Specs/archive/37_series/37.910/):
``B.4.2_Mobility.zip`` (median SINR and normalized data rate, channel model A)
and ``B.4.5_ConnectionDensity.zip`` (SINR distribution, link curves and
density), unpacked into one directory. The spectral efficiencies are those of
propagon/data/se_imt2020.json (tools/extract_imt2020_se.py).

Usage:  python tools/compare_imt2030_companies.py <dir with the xlsx files> [out.json]
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

# environment -> workbook, sheets, company antenna and power control settings (its SLS_Assumptions sheet, Huawei column)
MOBILITY = {
    "InH-IC": dict(book="01_IndoorHotspot", sinr="MedianSINR_4GHz_12TRxP", rate="Mobility_4GHz_12TRxP", scheme="1x8 SIMO",
                   speeds=(10.0,), p0=-60.0, alpha=0.6, antennas=dict(bs=(4, 4, 2), txru=(1, 4), ue=(1, 1, 1))),
    "DU-IC": dict(book="02.DenseUrban", sinr="MedianSINR_4GHz", rate="Mobility_4GHz", scheme="1x8 SIMO", speeds=(30.0,),
                  p0=-86.0, alpha=0.9, antennas=dict(bs=(8, 4, 2), txru=(1, 4), ue=(1, 1, 1))),
    "RU-IC": dict(book="03_Rural", sinr="MedianSINR_700MHz", rate="Mobility_700MHz", scheme="1x4 SIMO", speeds=(120.0, 500.0),
                  p0=-76.0, alpha=0.8, antennas=dict(bs=(8, 2, 2), txru=(1, 2), ue=(1, 1, 1)))}
# uplink spectral efficiency: Propagon's IMT-2020 case and settings, and the companies' TDD rows in se_imt2020.json
EFFICIENCY = {
    "indoor, one user per block": dict(case="InH-A-12-32T", sheet=("InH-eMBB", "Results_4GHz_12TRxP"), scheme="4x32 SU-MIMO",
                                       settings=dict(max_users=1, max_layers=4, max_rank=4, p0_dbm=-60.0, alpha=0.6, n_sites=12)),
    "indoor, multi-user MIMO": dict(case="InH-A-12-32T", sheet=("InH-eMBB", "Results_4GHz_12TRxP"), scheme="4x32 MU-MIMO",
                                    settings=dict(max_rank=2, p0_dbm=-60.0, alpha=0.6, n_sites=12)),
    "dense urban, one user per block": dict(case="DenseUrban-A-32T", sheet=("DenseUrban-eMBB", "Results_4GHz"), scheme="4x32 SU-MIMO",
                                            settings=dict(max_users=1, max_layers=4, max_rank=4, p0_dbm=-80.0, n_sites=7)),
    "dense urban, multi-user MIMO": dict(case="DenseUrban-A-32T", bs=(8, 16, 2), txru=(1, 16), sheet=("DenseUrban-eMBB", "Results_4GHz"),
                                         scheme="4x32 MU-MIMO", settings=dict(max_rank=2, p0_dbm=-80.0, n_sites=7)),
    "rural, one user per block": dict(case="Rural-A-8T", sheet=("Rural-eMBB", "Results_700MHz"), scheme="2x8 SU-MIMO",
                                      settings=dict(max_users=1, max_layers=2, max_rank=2, p0_dbm=-80.0, n_sites=7))}
PERCENTILES = (1, 5, 10, 20, 50, 80, 95)


def _open(directory, part):
    import openpyxl
    from openpyxl.reader.excel import ExcelReader
    ExcelReader.read_custom = lambda self: None                      # some files have nameless custom properties
    found = [p for p in glob.glob(os.path.join(directory, "**", "*.xlsx"), recursive=True)
             if part.replace("_", " ") in os.path.basename(p).replace("_", " ")]
    if len(found) != 1:
        raise SystemExit(f"{len(found)} workbooks with {part!r} in the name under {directory}")
    return openpyxl.load_workbook(found[0], read_only=True, data_only=True)


def _numbers(cells):
    return [float(x) for x in cells if isinstance(x, (int, float)) and not isinstance(x, bool) and x]


def _text(x):
    return " ".join(str(x).split()) if x is not None else ""


def companies(directory: str) -> dict:
    """The companies' results for NR, channel model A."""
    out = dict(mobility={}, connection_density={}, efficiency={})
    data = json.loads((Path(__file__).resolve().parents[1] / "propagon" / "data" / "se_imt2020.json").read_text())["environments"]
    for name, q in EFFICIENCY.items():
        rows = [r["A"] for r in data[q["sheet"][0]]["results"][q["sheet"][1]] if (r["link"], r["duplex"], r["rit"]) == ("UL", "TDD", "NR")
                and r["scheme"].startswith(q["scheme"]) and r["A"]]
        out["efficiency"][name] = {k: {n: [round(r[k]["companies"][n], 3) for r in rows if n in r.get(k, {}).get("companies", {})]
                                       for n in sorted({n for r in rows for n in r.get(k, {}).get("companies", {})})} for k in ("avg", "p5")}
    for env, q in MOBILITY.items():
        book = _open(directory, q["book"])
        rows = list(book[q["sinr"]].iter_rows(min_row=25, max_row=27, max_col=31, values_only=True))
        assert _text(rows[2][0]).startswith("Median SINR"), rows[2][0]
        sinr = {_text(n): round(float(v), 2) for n, v in zip(rows[0][1:], rows[2][1:]) if isinstance(v, (int, float)) and v and n
                and _text(n) != "Mean"}
        rows = list(book[q["rate"]].iter_rows(min_row=1, max_row=70, max_col=22, values_only=True))
        end = next(i for i, x in enumerate(rows[0]) if x == "Mean")
        blocks, speed, duplex, scheme, rit = {}, 0, "", "", ""
        for r in rows:
            if _text(r[0]).startswith("UL mobility"):
                speed += 1
            if _text(r[1]) in ("FDD", "TDD"):
                duplex = r[1]
            if _text(r[1]) in ("NR", "LTE"):
                rit = r[1]
            if r[2]:
                scheme = _text(r[2])
            if duplex == "FDD" and rit == "NR" and scheme.startswith(q["scheme"]) and r[7] in ("NLOS", "LOS"):
                v = {_text(n): round(float(x), 3) for n, x in zip(rows[0][8:end], r[8:end]) if isinstance(x, (int, float)) and x}
                if v:
                    blocks.setdefault(speed, {}).setdefault(r[7], {}).update(v)
        out["mobility"][env] = dict(scheme=q["scheme"], median_sinr_db=sinr,
                                    rate={f"{v:g}": blocks[i + 1] for i, v in enumerate(q["speeds"])})
    book = _open(directory, "Fullbuffer SLS+LLS")
    rows = list(book["ConnectionDensity_500m"].iter_rows(min_row=1, max_row=12, max_col=14, values_only=True))
    row = next(r for r in rows if _text(r[1]) == "NR")
    out["connection_density"]["per_km2_in_180_khz"] = {_text(n): round(x) for n, x in zip(rows[0][6:], row[6:])
                                                       if isinstance(x, (int, float))}
    rows = list(book["UL_SINR_500m"].iter_rows(min_row=25, max_row=140, max_col=12, values_only=True))
    use = [i for i, n in enumerate(rows[0]) if "NR" in _text(n)]
    cdf = {r[0]: r for r in rows[4:] if isinstance(r[0], (int, float))}
    out["connection_density"]["sinr_db"] = {_text(rows[0][i]): [round(float(cdf[p][i]), 2) for p in range(1, 100)] for i in use}
    rows = list(book["SINR-to-SE (Link level)"].iter_rows(min_row=25, max_row=60, max_col=14, values_only=True))
    use = [i for i, n in enumerate(rows[0]) if "NR" in _text(n)]
    se = {r[0]: r for r in rows if isinstance(r[0], (int, float))}
    out["connection_density"]["link_se"] = {str(x): _numbers(se[x][i] for i in use) for x in (-5, 0, 5, 10)}
    return out


def efficiency(name: str) -> dict:
    """Uplink spectral efficiency of an IMT-2020 case."""
    from propagon.imt2030.simulate import uplink_factor
    from propagon.imt2030.uplink import UplinkMIMO
    from propagon.system import link_budget
    from propagon.system.imt2020 import bs_array_imt2020, network_imt2020, ue_array_imt2020
    from propagon.system.imt2020_se import SE_CASES, _layout
    q = EFFICIENCY[name]
    c = _layout(dict(SE_CASES[q["case"]], **{k: q[k] for k in ("bs", "txru") if k in q}))
    rng = np.random.default_rng(1)
    net = network_imt2020(c)
    lb = link_budget(net, net.drop_ues(10, rng=rng), release=18, association="coupling", rng=rng)
    r = UplinkMIMO(lb, bs_antenna=bs_array_imt2020(c)[0], ue_antenna=ue_array_imt2020(c), release=18, seed=2, snapshots=2,
                   slots=40, warmup=30, **q["settings"]).run()
    f = uplink_factor(r.dmrs_re_per_prb)
    return dict(avg=float(r.cell_bits.mean() * f), p5=float(np.percentile(r.user_bits, 5) * f), settings=q["settings"])


def mobility_check(env: str) -> dict:
    """Median SINR and data rate with the companies' antennas."""
    from propagon.imt2030 import mobility, nr_reference, uplink_sinr
    q = MOBILITY[env]
    c = nr_reference()
    c.antennas[f"{env}/A"] = q["antennas"]
    out = {}
    for v in q["speeds"]:
        x = uplink_sinr(env, "A", c, speed_kmh=v, p0_dbm=q["p0"], alpha=q["alpha"])
        out[f"{v:g}"] = dict(median_sinr_db=float(np.median(x["sinr_db"])))
        for los in (False, True):
            r = next(iter(mobility(env, v, candidate=c, los=los, max_rank=1, sinr=x).values()))
            out[f"{v:g}"]["LOS" if los else "NLOS"] = r["inputs"]["rate_over_10_mhz"]
    return out


def density_check(sinr_db: dict) -> dict:
    """Connection density with two receive chains and the companies' power
    control: from Propagon's SINR distribution, and from the companies'."""
    from propagon.imt2030 import connection_density, nr_reference, uplink_sinr
    from propagon.imt2030.simulate import MESSAGE_GRANT, _message_rates
    c = nr_reference()
    c.antennas["UMa-MC/A"] = dict(bs=(8, 1, 2), txru=(1, 1), ue=(1, 1, 1))
    x = uplink_sinr("UMa-MC", "A", c, p0_dbm=-103.0, alpha=1.0, **MESSAGE_GRANT)

    def density(x):
        r = next(iter(connection_density("A", c, sinr=x, overhead=0.0).values()))
        return r["value"] * 0.18 / r["inputs"]["bandwidth_mhz"]
    snr, rate, n = _message_rates(x["case"], dict(x, sinr_db=np.linspace(-12, 12, 200)), 15e3, 100, 0)
    return {"per_km2_in_180_khz": density(x),
            "with_their_sinr": {n: density(dict(x, sinr_db=np.array(v))) for n, v in sinr_db.items()},
            "sinr_db": [float(np.percentile(x["sinr_db"], p)) for p in range(1, 100)],
            "link_se": {str(s): float(np.interp(s, snr, rate / (n * 180e3))) for s in (-5, 0, 5, 10)}}


def _run(job):
    return globals()[job[0]](*job[1:])


def main():
    from concurrent.futures import ProcessPoolExecutor

    import propagon
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    out = sys.argv[2] if len(sys.argv) > 2 else "docs/imt2030-companies.json"
    t0 = time.time()
    theirs = companies(sys.argv[1])
    jobs = [("density_check", theirs["connection_density"]["sinr_db"]), *[("mobility_check", e) for e in MOBILITY],
            *[("efficiency", e) for e in EFFICIENCY]]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        ours = dict(zip(["density", *MOBILITY, *EFFICIENCY], pool.map(_run, jobs)))
    d = dict(source="3GPP TR 37.910 V19.0.0, attachments B.4.1, B.4.2 and B.4.5 (IMT-2020 self-evaluation of NR, channel model A)",
             propagon=propagon.__version__, companies=theirs,
             ours=dict(mobility={e: ours[e] for e in MOBILITY}, connection_density=ours["density"],
                       efficiency={e: ours[e] for e in EFFICIENCY}))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
        f.write("\n")
    for e, q in theirs["mobility"].items():
        print(e, "median SINR (dB):", sorted(q["median_sinr_db"].values()))
        for v, x in q["rate"].items():
            m = ours[e][v]
            print(f"   {v} km/h: Propagon SINR {m['median_sinr_db']:.1f} dB,",
                  ", ".join(f"{k} {m[k]:.2f} (companies {sorted(x.get(k, {}).values())})" for k in ("NLOS", "LOS")))
    c, m = theirs["connection_density"], ours["density"]
    print("connection density per km2 in 180 kHz:", f"{m['per_km2_in_180_khz']:.3g}", "companies", sorted(c["per_km2_in_180_khz"].values()))
    print("   from the companies' SINR distributions:", {k: f"{v:.3g}" for k, v in m["with_their_sinr"].items()})
    for n, v in dict(Propagon=m["sinr_db"], **c["sinr_db"]).items():
        print(f"   SINR percentiles {PERCENTILES}: {n}", [round(v[p - 1], 1) for p in PERCENTILES])
    print("   bit/s/Hz at a SINR", {k: (round(v, 3), np.round(sorted(c["link_se"][k]), 3).tolist()) for k, v in m["link_se"].items()})
    for k, x in theirs["efficiency"].items():
        print(f"uplink, {k}: {ours[k]['avg']:.2f} / {ours[k]['p5']:.3f}, companies", x)
    print(f"{out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
