"""Build propagon/hil/data/chamber.json: tests of phones in a ring of probe antennas.

Sources (from https://www.3gpp.org/ftp/Specs/archive/38_series/):

* TS 38.151 V19.1.0 (38151-j10.docx), Annex C: the channel models (Tables
  C.1-1 and C.1-2), the base station antenna (Table C.2-1 and the beam
  directions of clause C.2) and the values that a correct chamber shows
  (Tables C.3.2-3 to C.3.2-7, C.3.3-5, C.3.4-4 and C.3.4-5) with their limits
  (clause C.4);
* TR 38.827 V16.8.0 (38827-g80.docx), clause 7.2: the fixed coupling of the
  ray angles (Table 7.2-6; its rows are AoD, AoA, ZoD, ZoA), the fixed phases
  of the polarizations (Table 7.2-8) and the direction in which the phone
  travels.

Usage:  python tools/extract_38151_chamber.py <folder with the two .docx> [out.json]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from extract_38141_test_models import read, table

OUT = Path(__file__).resolve().parents[1] / "propagon" / "hil" / "data" / "chamber.json"


def clusters(rows):
    data = [[float(x) for x in r[1:]] for r in rows if r[0].isdigit()]
    names = next(r for r in rows if r[0] == "Parameter")[1:6]
    if [n.split()[0] for n in names] != ["CASD", "CASA", "CZSD", "CZSA", "XPR"]:
        raise ValueError(f"columns {names}")
    value = [float(x) for x in next(r for r in rows if r[0] == "Value")[1:6]]
    speed = next(r for r in rows if r[0] == "Channel Model Speed")[1]
    if len(data) != 24:
        raise ValueError("24 clusters expected")
    return {"delay_ns": [r[0] for r in data], "power_db": [r[1] for r in data], "aod": [r[2] for r in data],
            "aoa": [r[3] for r in data], "zod": [r[4] for r in data], "zoa": [r[5] for r in data],
            "spread": dict(zip(("aod", "aoa", "zod", "zoa"), value)), "xpr_db": value[4],
            "speed_kmh": float(speed.split()[0])}


def curves(rows):
    """``{frequency in MHz: [[azimuth, correlation], ...]}``"""
    out, now = {}, []
    for r in rows:
        if any("MHz" in x for x in r):
            now = [f"{float(x.split()[0]):g}" for x in r if "MHz" in x]
            out.update({f: [] for f in now})
        elif now and not any("Azim" in x for x in r):
            for f, a, v in zip(now, r[::2], r[1::2]):
                if a:
                    out[f].append([float(a), float(v)])
    return out


def with_limits(curves, rows, name):
    """Add the lowest and highest allowed value to every point of a curve."""
    now, left = [], {f: list(c) for f, c in curves.items()}
    for r in rows:
        if any("MHz" in x for x in r):
            now = [f"{float(x.split()[0]):g}" for x in r if "MHz" in x]
        elif now and "Lower" not in r:
            for f, low, high in zip(now, r[::2], r[1::2]):
                if low:
                    point = left[f].pop(0)
                    if not float(low) - 0.011 <= point[1] <= float(high) + 0.011:
                        raise ValueError(f"{name} {f}: {point} outside {low} to {high}")
                    point += [float(low), float(high)]
    if any(left.values()):
        raise ValueError(f"{name}: points without limits")
    return curves


def main(folder, out=OUT):
    folder = Path(folder)
    t, paras = read(folder / "38151-j10.docx", join=True)
    t7, p7 = read(folder / "38827-g80.docx")
    models = {"UMi": clusters(table(t, "Table C.1-1")), "UMa": clusters(table(t, "Table C.1-2"))}
    beams = {}
    for p in paras:
        if m := re.search(r"(Strongest|2nd strongest) beam: AoD: (-?[\d.]+)°, ZoD: (\d+)°", p):
            beams.setdefault("UMa", []).append([float(m[2]), float(m[3])])
        if m := re.search(r"For UMi CDL-C, the strongest beam direction is: AoD: (-?[\d.]+)°, ZoD: (\d+)°", p):
            beams["UMi"] = [[float(m[1]), float(m[2])]]
    for p in p7:
        if m := re.search(r"\(\[?([\d.]+)°?\]?,90o\) for (UM[ia]) CDL C channel model", p):
            models[m[2]]["travel"] = float(m[1])
    for k, v in models.items():
        v["beams"] = beams[k]
        if "travel" not in v:
            raise ValueError(f"direction of travel of {k}")
    array = {r[0]: r[-2:] for r in table(t, "Table C.2-1")}
    size = [[int(array[f"Elements per panel in {w} dimension"][i]) for w in ("vertical", "horizontal")] for i in (0, 1)]
    if [array[f"Element spacing in {w} dimension ()"] for w in ("horizontal", "vertical")] != [["0.5", "0.5"]] * 2:
        raise ValueError("element spacing")
    element = next(p for p in paras if p.startswith("Antenna element radiation patterns"))
    numbers = re.findall(r"= ?([\d.]+)", element)                # two beamwidths, Amax, SLAv, gain
    if numbers != ["65", "65", "30", "30", "8"]:
        raise ValueError(element)
    coupling = [[int(x) for x in r[1:]] for r in table(t7, "Table 7.2-6")[1:]]
    if [sorted(r) for r in coupling] != [list(range(1, 21))] * 4:
        raise ValueError("coupling")

    phases = table(t7, "Table 7.2-8")
    if [re.findall("[θϕ]", x) for x in phases[0][1:]] != [list(x) for x in ("θθ", "ϕθ", "θϕ", "ϕϕ")]:
        raise ValueError(phases[0])
    phases = [[float(x) for x in r[1:]] for r in phases[1:]]
    limits = []
    for name, power, delay in table(t, "Table C.4.2-1")[1:]:
        low, high = re.findall(r"(\d+)dB", name)
        limits.append([float(low), float(high), float(re.search(r"[\d.]+", power)[0]),
                       float(re.search(r"[\d.]+", delay)[0])])
    if len(phases) != 20 or len(limits) != 4:
        raise ValueError("phases or limits")
    if "cross-polarization ratio pass/fail limit is specified as ±1dB" not in "\n".join(paras):
        raise ValueError("limit of the cross-polarization")
    allowed = [[float(x) for x in r] for r in table(t, "Table C.4.3-1") if re.fullmatch(r"[\d.]+", r[0])]

    def profile(name):
        return [[float(r[1]), float(r[2])] for r in table(t, name)[1:]]

    c = [[float(x) for x in r] for r in table(t, "Table C.3.3-5")[1:]]
    if len(allowed) != len(c):
        raise ValueError("limits of the temporal correlation")

    def temporal(k):                                                            # [[value, lowest, highest], ...]
        out = [[r[k + 1], *q[2 * k:2 * k + 2]] for r, q in zip(c, allowed)]
        if not all(low - 1e-3 <= v <= high + 1e-3 for v, low, high in out):
            raise ValueError("a reference value outside its limits")
        return out

    space = {m: with_limits(curves(table(t, f"Table C.3.4-{i}")), table(t, f"Table C.4.4-{j}"), m)
             for m, i, j in (("UMi", 4, 1), ("UMa", 5, 2))}
    data = {
        "source": {"channel models, antenna, reference values": "3GPP TS 38.151 V19.1.0, Annex C",
                   "coupling of the rays, direction of travel": "3GPP TR 38.827 V16.8.0, clause 7.2"},
        "models": models, "coupling": dict(zip(("aod", "aoa", "zod", "zoa"), coupling)),
        "phases": dict(zip(("tt", "pt", "tp", "pp"), zip(*phases))),
        "array": {"below_2500_mhz": size[0], "above_2500_mhz": size[1], "beamwidth_deg": 65, "floor_db": 30,
                  "gain_dbi": 8},
        "limits": {"delay_profile": limits, "cross_polarization_db": 1.0},       # from dB, to dB, +- dB, +- ns
        "reference": {
            "delay_profile": {"UMa": {"low": [profile("Table C.3.2-3"), profile("Table C.3.2-4")],
                                      "high": [profile("Table C.3.2-5"), profile("Table C.3.2-6")]},
                              "UMi": {"low": [profile("Table C.3.2-7")], "high": [profile("Table C.3.2-7")]}},
            "temporal_correlation": {"wavelengths": [r[0] for r in c],
                                     "UMa": {"low": [temporal(0), temporal(1)], "high": [temporal(2), temporal(3)]},
                                     "UMi": {"low": [temporal(4)], "high": [temporal(5)]}},
            "spatial_correlation": {"radius_m": 0.1, **space}}}
    Path(out).write_text(json.dumps(data, indent=None, separators=(",", ":"), ensure_ascii=False) + "\n")
    n = sum(len(v) for m in space.values() for v in m.values())
    print(f"{len(c)} lags, {n} places -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
