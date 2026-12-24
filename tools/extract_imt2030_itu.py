"""Build propagon/data/imt2030_itu.json from the three ITU-R IMT-2030
evaluation reports (approved by Study Group 5 in November 2026):

* Report ITU-R M.2576-0, the minimum technical performance requirements;
* Report ITU-R M.2577-0, the evaluation guidelines (test environments,
  evaluation configurations, channel models);
* Report ITU-R M.2578-0, the submission and compliance templates.

Source: the Word files of https://www.itu.int/pub/R-REP-M.2576,
R-REP-M.2577 and R-REP-M.2578 (R-REP-M.<n>-2026-MSW-E.docx).

The JSON holds numbers and short labels, not the text of the reports:

* ``compliance``: one row per line of the compliance template for technical
  performance (M.2578 clause 5.2.4.3), with the required value;
* ``requirements_m2576``: the same values read from the tables and sentences
  of M.2576; the script stops if the two reports disagree;
* ``environments``: the evaluation configurations of M.2577 Table 5 a) to i),
  as numbers (``values``) next to the printed cells (``cells``);
* ``link_level``: M.2577 Tables 6 and 7;
* ``characteristics`` / ``link_budget``: item numbers and short titles of the
  description templates of M.2578, and which cells they prescribe;
* ``channel_tables``: the parameter tables A-2 to A-34 (A-30 to A-34: the clustered delay lines) of the M.2577 channel model,
  cell by cell, for the comparison with TR 38.901
  (:func:`propagon.imt2030.compare_channel_tables`).

Usage:  python tools/extract_imt2030_itu.py M2576.docx M2577.docx M2578.docx [out.json]
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys

import docx
from docx.table import Table

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def text(el):
    s = "".join((e.text or "") if e.tag in (W + "t", M + "t") else
                " " if e.tag in (W + "tab", W + "br") else
                "-" if e.tag == W + "noBreakHyphen" else "" for e in el.iter())
    s = s.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2009", " ").replace("\u2011", "-").replace("\xad", "")
    return re.sub(r"\s+", " ", s.replace("\u2212", "-")).strip()


def items(path):
    d = docx.Document(path)
    out = []
    for el in d.element.body:
        if el.tag == W + "p":
            t = text(el)
            if t:
                out.append(("p", t))
        elif el.tag == W + "tbl":
            out.append(("t", [[" ; ".join(filter(None, (text(p._p) for p in c.paragraphs))) for c in r.cells]
                              for r in Table(el, d).rows]))
    return out


def num(s):
    s = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", s)
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def nums(s):
    s = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", s)
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]


def after(its, start, n=1):
    """The first ``n`` tables after the paragraph that starts with ``start``."""
    i = max(k for k, x in enumerate(its) if x[0] == "p" and x[1].startswith(start))
    return [x[1] for x in its[i:] if x[0] == "t"][:n]


# --------------------------------------------------------------------------- #
# M.2576
# --------------------------------------------------------------------------- #

ENV = {"Indoor Hotspot-IC": "InH-IC", "Dense Urban-IC": "DU-IC", "Rural-IC": "RU-IC", "Urban Macro-MC": "UMa-MC",
       "Indoor Factory-HRLLC": "InF-HRLLC", "Indoor Factory-ISAC": "InF-ISAC", "Urban Macro-ISAC": "UMa-ISAC"}


def env_of(s):
    s = re.sub(r"\s*[\u2010-\u2015-]\s*", "-", s).split(" (")[0].strip()
    s = s.replace("Immersive Communication", "IC")
    return ENV.get(s)


def m2576(path):
    its = items(path)
    body = [x[1] for x in its if x[0] == "p"]

    def sentence(pat):
        hits = [m for p in body for m in [re.search(pat, p)] if m]
        if len(hits) != 1:
            raise SystemExit(f"M.2576: {pat!r} matches {len(hits)} paragraphs")
        return [float(g.replace(" ", "")) for g in hits[0].groups()]

    tabs = [x[1] for x in its if x[0] == "t" and len(x[1][0]) > 1]

    def table(head):
        hit = [t for t in tabs if any(head in c for r in t[:3] for c in r)]
        if not hit:
            raise SystemExit(f"M.2576: no table with {head!r}")
        return hit

    r = {}
    dl, = sentence(r"[Tt]heoretical downlink peak data rate is (\d+) Gbit/s")
    ul, = sentence(r"[Tt]heoretical uplink peak data rate is (\d+) Gbit/s")
    r["peak_data_rate"] = dict(DL=dl, UL=ul)
    dl, = sentence(r"Downlink peak spectral efficiency is (\d+) bit/s/Hz")
    ul, = sentence(r"Uplink peak spectral efficiency is (\d+) bit/s/Hz")
    r["peak_se"] = dict(DL=dl, UL=ul)
    r["peak_assumed_bandwidth_mhz"], = sentence(r"assuming (\d+) MHz aggregated bandwidth")
    t = next(t for t in tabs if t[0][0] == "Test environment" and "Mbit/s)" in t[0][1] + t[1][1])
    row = next(x for x in t if env_of(x[0]) == "DU-IC")
    r["user_data_rate"] = {"DU-IC": dict(DL=num(row[1]), UL=num(row[2]))}
    for key, unit in (("average_se", "bit/s/Hz/TRxP"), ("p5_se", "(bit/s/Hz)")):
        t = next(t for t in tabs if unit in t[0][1] and unit in t[0][-1])
        r[key] = {}
        for x in t[1:]:
            e = env_of(x[0])
            if e:
                for a, b in zip(x[1].split(" ; "), x[2].split(" ; ")):
                    r[key][e + ("-D" if "Configuration D" in a else "")] = dict(DL=num(a), UL=num(b))
    r["area_traffic_capacity"], = sentence(r"area traffic capacity in the downlink is (\d+) Mbit/s/m2")
    exp, = sentence(r"connection density is 10(\d+) devices per km2")
    r["connection_density"] = 10.0 ** exp
    t = next(t for t in tabs if any("channel link data rate" in c for c in t[0]))
    r["mobility"] = [dict(env=env_of(x[0]), link_rate=num(x[1]), speed_kmh=num(x[2])) for x in t[1:] if env_of(x[0])]
    r["interruption_ms"], = sentence(r"shall be (\d+) ms for mobility between TRxPs of a single base station")
    r["user_latency_ms"] = dict(IC=sentence(r"^\W*(\d+) ms for IC")[0], HRLLC=sentence(r"^\W*(\d+) ms for HRLLC")[0])
    r["control_latency_ms"], = sentence(r"control plane latency is (\d+) ms")
    e, size, within = sentence(r"reliability is 1-10-(\d+) success probability .* of (\d+) bytes within (\d+) ms")
    r["reliability"] = dict(success=1 - 10.0 ** -e, bytes=size, within_ms=within)
    t = next(t for t in tabs if any("Packet success" in c for c in t[0]))
    c = next(x for x in t if env_of(x[0]) == "DU-IC")
    r["composite"] = dict(rate_mbps=dict(DL=nums(c[1])[0], UL=nums(c[1])[1]),
                          latency_ms=dict(DL=nums(c[2])[0], UL=nums(c[2])[1], total=nums(c[2])[2]),
                          success=nums(c[3])[0] / 100, users_per_trxp=nums(c[4])[0], satisfied=sentence(
                              r"at least (\d+)% are satisfied")[0] / 100)
    t = next(t for t in tabs if any("Horizontal accuracy" in c for c in t[0]))
    r["positioning_m"] = {env_of(x[0]): num(x[1]) for x in t[1:]}
    r["bandwidth_mhz"], = sentence(r"requirement for bandwidth is at least (\d+) MHz")
    t = next(t for t in tabs if any(c.startswith("Detection probability") for x in t for c in x))
    names = {"Detection probability": "detection", "False alarm probability": "false_alarm",
             "Horizontal localization accuracy": "horizontal_m", "Vertical localization accuracy": "vertical_m",
             "Velocity accuracy": "velocity_ms"}
    envs = [env_of(c) for c in t[0]]
    r["sensing"] = {e: {} for e in envs if e}
    for x in t[1:]:
        k = next((v for n, v in names.items() if x[0].startswith(n)), None)
        if k:
            for e, c in zip(envs, x):
                if e:
                    v = None if "N/A" in c else num(c)
                    r["sensing"][e][k] = v / 100 if "%" in c else v
    lo = next(p for p in body if "at least the unloaded scenario" in p)
    r["energy_loads"] = dict(unloaded=0.0, loaded_max=float(re.search(r"(\d+)%\)", lo[lo.index("loaded scenario (0% <"):]).group(1)) / 100)
    return r


# --------------------------------------------------------------------------- #
# M.2578
# --------------------------------------------------------------------------- #

KEYS = {"5.2.4.3.1": "peak_data_rate", "5.2.4.3.2": "user_data_rate", "5.2.4.3.3": "peak_se",
        "5.2.4.3.4": "average_se", "5.2.4.3.5": "p5_se", "5.2.4.3.6": "area_traffic_capacity",
        "5.2.4.3.7": "connection_density", "5.2.4.3.8": "mobility", "5.2.4.3.9": "interruption",
        "5.2.4.3.10": "user_latency", "5.2.4.3.11": "control_latency", "5.2.4.3.12": "reliability",
        "5.2.4.3.13": "composite", "5.2.4.3.14": "positioning", "5.2.4.3.15": "bandwidth", "5.2.4.3.16": "sensing",
        "5.2.4.3.17": "ai", "5.2.4.3.18": "energy", "5.2.4.3.19": "resilience"}


def compliance(its, q):
    t = next(x[1] for x in its if x[0] == "t" and any("5.2.4.3.1 " in r[0] + " " for r in x[1]))
    rows = []
    for r in t:
        m = re.match(r"(5\.2\.4\.3\.\d+)\s*;?\s*(.*)", r[0])
        if not m:
            continue
        item, head = m.group(1), m.group(2)
        sec = re.search(r"\((4\.\d+)\)\s*$", head).group(1)
        head = re.sub(r"\s*;?\s*\(4\.\d+\)\s*$", "", head)
        um = re.search(r"\(([^()]*(?:/|m|s)[^()]*)\)\s*$", head)
        cells = r[1:]
        # the merged "Category" column: a sub-item only for the composite and sensing rows
        u = next(i for i, c in enumerate(cells) if re.match(r"^(IC|MC|HRLLC|ISAC|AIAC|UC|-|IC and HRLLC)$", c))
        sub = next((c for c in cells[:u] if c and not c.startswith("5.2.4")), None)
        while u + 1 < len(cells) and cells[u + 1] == cells[u] and cells[u] != "-":
            u += 1
        us, env, link, req = cells[u], cells[u + 1], cells[u + 2], cells[u + 3]
        rows.append(dict(item=item, key=KEYS[item], clause_m2576=sec,
                         name=re.sub(r"\s*;?\s*\([^()]*\)\s*$", "", head).strip() if um else head,
                         unit=um.group(1) if um else None, part=sub, usage_scenario=us, environment=env_of(env),
                         link=link if link != "N/A" else None, requirement=req,
                         assessed="N/A" not in r[-2]))
    # numbers, and the comparison with M.2576
    bad = []
    for x in rows:
        k, e, lk, s = x["key"], x["environment"], x["link"], x["requirement"]
        d = {"Downlink": "DL", "Uplink": "UL"}.get(lk)
        v, op, other = None, ">=", None
        if k in ("peak_data_rate", "peak_se"):
            v, other = num(s), q[k][d]
        elif k in ("average_se", "p5_se"):
            if s.startswith("Configuration D"):
                x["environment"], other = "RU-IC-D", q[k]["RU-IC-D"][d]
                v = other                                  # the template refers to M.2576 for it
            else:
                v, other = num(s), q[k][e][d]
        elif k == "user_data_rate":
            v, other = num(s), q[k][e][d]
        elif k in ("area_traffic_capacity", "connection_density"):
            v, other = num(s), q[k]
        elif k == "mobility":
            v, x["speed_kmh"] = nums(s)[:2]
            other = next(z["link_rate"] for z in q[k] if z["env"] == e and z["speed_kmh"] == x["speed_kmh"])
        elif k == "interruption":
            v, other, op = nums(s)[0], q["interruption_ms"], "<="
        elif k == "user_latency":
            v, other, op = num(s), q["user_latency_ms"][x["usage_scenario"]], "<="
        elif k == "control_latency":
            v, other, op = num(s), q["control_latency_ms"], "<="
        elif k == "reliability":
            v, other = 1 - 10.0 ** nums(s.replace("10-", "10 -"))[2], q["reliability"]["success"]
        elif k == "composite":
            c, z = q["composite"], nums(s)
            n = x["part"]
            if n.startswith("Data rate"):
                v, other = dict(DL=z[0], UL=z[1]), c["rate_mbps"]
            elif n.startswith("Latency"):
                v, other, op = dict(DL=z[0], UL=z[1], total=z[2]), c["latency_ms"], "<="
            elif n.startswith("Packet"):
                v, other = z[0] / 100, c["success"]
            else:
                v, other = z[0], c["users_per_trxp"]
        elif k == "positioning":
            v, other, op = num(s), q["positioning_m"][e], "<="
        elif k == "sensing":
            n = x["part"]
            kk = next(b for a, b in (("Detection", "detection"), ("False", "false_alarm"), ("Horizontal", "horizontal_m"),
                                     ("Vertical", "vertical_m"), ("Velocity", "velocity_ms")) if n.startswith(a))
            x["metric"] = kk
            v, other = num(s.split("(")[0]) / (100 if "%" in s else 1), q["sensing"][e][kk]
            op = ">=" if kk == "detection" else "<="
        elif k == "bandwidth" and "least" in s:
            v, other = num(s), q["bandwidth_mhz"]
        elif k == "energy":
            x["load"] = "unloaded" if "unloaded" in s else "loaded"
            x["load_max"] = q["energy_loads"]["unloaded" if "unloaded" in s else "loaded_max"]
        x["value"], x["op"] = v, op if v is not None else None
        if other is not None and v != other and not (isinstance(v, float) and abs(v - other) < 1e-12):
            bad.append((x["item"], e, lk, v, other))
    if bad:
        raise SystemExit(f"M.2576 and M.2578 disagree: {bad}")
    return rows


def templates(its):
    t = next(x[1] for x in its if x[0] == "t" and x[1][0][0] == "Item" and "described" in x[1][0][1])
    ch = []
    for r in t[1:]:
        s = r[1].split(" ; ")[0]
        s = s if len(s) <= 90 else s[:s.rfind(" ", 0, 87)] + " ..."
        ch.append(dict(item=r[0], title=s))
    lb, cur = {}, None
    for kind, x in its:
        if kind == "p":
            m = re.match(r"Link budget template for (.*)", x)
            if m:
                cur = env_of(m.group(1))
                lb[cur] = []
            elif x.startswith("5.2.4"):
                cur = None
        elif cur and x[0][0] == "Item":
            for r in x[1:]:
                if r[0].startswith("(1) Cell area") or r[0].startswith("(1) Cell area reliability is"):
                    continue
                m = re.match(r"\((\d+[ab]?)\)\s*(.*)", r[0])
                if len(set(r)) == 1 and not m:
                    continue
                if not m and r[0] in ("Receiver", "Transmitter") or r[0].endswith("calculation") or r[0].startswith("Calculation"):
                    continue
                lab = re.sub(r"\(\d\)", "", m.group(2) if m else r[0])
                lab = re.split(r" ; | = |\((?:The|if|based|function|enumerate|for|Please|Select|depends)", lab)[0].strip()
                row = dict(item=m.group(1) if m else None, label=lab)
                if r[1] or r[2]:
                    row["given"] = [r[1], r[2]]
                lb[cur].append(row)
    bands = [x for k, x in its if k == "p" and re.match(r"^[\d/ .-]+(MHz|GHz) \(see", x)]
    out = []
    for b in bands:
        f = b.split(" (see")[0]
        s = 1e6 if f.endswith("MHz") else 1e9
        a, z = f[:-4].split("-")
        a, z = a.split("/")[0], z.split("/")[-1]
        out.append([float(a.replace(" ", "")) * s, float(z.replace(" ", "")) * s])
    return ch, lb, out


# --------------------------------------------------------------------------- #
# M.2577
# --------------------------------------------------------------------------- #

SETS = [("a)", "InH-IC", "spectral_efficiency"), ("b)", "DU-IC", "spectral_efficiency"),
        ("c)", "RU-IC", "spectral_efficiency"), ("d)", "UMa-MC", "connection_density"),
        ("e)", "InF-HRLLC", "reliability"), ("f)", "InF-ISAC", "positioning"), ("g)", "InF-ISAC", "sensing"),
        ("h)", "UMa-ISAC", "positioning"), ("i)", "UMa-ISAC", "sensing")]


def values(p):
    """Numbers of a configuration from its printed cells."""
    v = {}

    def get(name):
        return next((c for k, c in p.items() if k.startswith(name)), None)

    c = get("Carrier frequency")
    v["fc"] = num(c) * (1e6 if "MHz" in c else 1e9)
    v["h_bs"] = num(get("BS antenna height"))
    c = get("Total transmit power")
    v["power_dbm"] = {f"{int(float(b))}": float(a) for a, b in re.findall(r"(\d+) dBm (?:per|for) (\d+) MHz", c)}
    m = re.search(r"e\.i\.r\.p\. should not exceed (\d+)", c)
    v["bs_eirp_max_dbm"] = float(m.group(1)) if m else None
    c = get("UE power class")
    v["ue_power_dbm"] = num(c)
    m = re.search(r"e\.i\.r\.p\. should not exceed (\d+)", c)
    v["ue_eirp_max_dbm"] = float(m.group(1)) if m else None
    v["isd"] = num(get("Inter-site distance"))
    v["bs_elements_max"] = int(num(get("Number of antenna elements")))
    c = get("Number of UE antenna elements")
    z = nums(c)
    v["ue_tx_max"], v["ue_rx_max"] = int(z[0]), int(z[-1])
    v["bs_nf"], v["ue_nf"] = num(get("BS noise figure")), num(get("UE noise figure"))
    v["bs_element_gain_dbi"], v["ue_element_gain_dbi"] = num(get("BS antenna element gain")), num(get("UE antenna element gain"))
    c = get("Percentage of high loss")
    if c:
        m = re.search(r"(\d+)% high", c)
        v["high_loss"] = float(m.group(1)) / 100 if m else 0.0
    c = get("UE deployment")
    if c:
        def pct(w):
            m = re.search(r"(\d+)% (?:" + w + ")", c)
            return float(m.group(1)) / 100 if m else 0.0
        v["indoor"] = pct("indoor")
        v["in_car"] = pct(r"outdoor \(in-?car")
        v["outdoor"] = pct("outdoor")
        if v["in_car"] == v["outdoor"] and "pedestrian" not in c:
            v["outdoor"] = 0.0
    c = get("UE speeds")
    if c:
        def sp(w):
            m = re.search(w + r"\)?:\s*(\d+) km/h", c)
            return float(m.group(1)) if m else None
        i, o = sp(r"Indoor users"), sp(r"\(in-?car")
        first = num(c)
        v["speed_kmh"] = [i or first, sp(r"\(pedestrian") or o or first, o or first]
    c = get("Minimum simulation bandwidth")
    if c:
        v["bandwidth_min"] = num(c) * 1e6
    c = get("Simulation bandwidth for composite")
    if c:
        v["bandwidth_composite"] = num(c) * 1e6
    c = get("Simulation bandwidth") if "Simulation bandwidth" in p else None
    if c:
        v["bandwidth_max"] = num(c) * (1e9 if "GHz" in c else 1e6)
    c = get("UE density")
    if c and num(c) is not None:
        v["ues_per_trxp"] = int(num(c if "10 UEs" not in c else c[c.index("10 UEs"):]))
    c = get("UE antenna height")
    if c:
        v["h_ue"] = 1.5 if "1.5 m" in c else num(c)
        m = re.search(r"uniform\((\d+),\s*(\d+)\)\s*$", c)
        v["floors"] = [int(m.group(1)), int(m.group(2))] if m else [1, 1]
    c = get("Indoor Factory Clutter")
    if c:
        m = re.search(r"\((\d+)%\).*dclutter\s*=\s*(\d+) m.*hc\s*=\s*(\d+) m", c)
        v["clutter"] = dict(density=float(m.group(1)) / 100, size=float(m.group(2)), height=float(m.group(3)))
    c = get("Min BS")
    if c:
        v["min_distance"] = num(c)
    c = get("Traffic model")
    if c and "FTP" in c:
        m = re.search(r"([\d.]+) MB as packet size, (\d+) ms", c)
        v["ftp3"] = dict(bytes=float(m.group(1)) * 1e6, interarrival_s=float(m.group(2)) / 1e3)
        v["xr_fps"] = float(re.search(r"(\d+) frames/s", c).group(1))
    if c and "message size" in c:
        m = re.search(r"size of (\d+) bytes.*?(\d+) message/day/device.*?(\d+) message/(\d+) hours", c)
        v["message"] = dict(bytes=float(m.group(1)), interarrival_s=[86400.0 / float(m.group(2)),
                                                                    3600.0 * float(m.group(4)) / float(m.group(3))])
    return v


def environments(its):
    out, cur = {}, None
    for kind, x in its:
        if kind == "p":
            m = re.match(r"^([a-i]\)) Evaluation configurations for", x)
            if m:
                s = next(z for z in SETS if z[0] == m.group(1))
                cur = out.setdefault(s[1], {}).setdefault(s[2], {})
            elif x.startswith("The following NOTES"):
                cur = None
        elif cur is not None and x[0][0] == "Parameters":
            head = next(r for r in x if any(c.startswith("Configuration") for c in r))
            cfg = [re.sub(r"Configuration ([A-D]).*", r"\1", c) for c in head]
            for r in x:
                if r[0] == "Parameters" or len(set(r)) == 1:
                    continue
                for c, val in zip(cfg[1:], r[1:]):
                    cur.setdefault(c, {}).setdefault(r[0], val)
    for e in out.values():
        for s in e.values():
            for c in list(s):
                s[c] = dict(values=values(s[c]), cells=s[c])
    return out


def link_level(its):
    t6 = next(x[1] for x in its if x[0] == "t" and any("Evaluated service" in r[0] for r in x[1]))
    t7 = next(x[1] for x in its if x[0] == "t" and any("Link-level channel model" in r[0] for r in x[1]))
    out = {}
    for j, h in enumerate(t6[0]):
        if not j:
            continue
        e = env_of(h)
        c = {r[0]: r[j] for r in t7}["Link-level channel model"]
        m = re.search(r"NLOS: (CDL-\w+)/(TDL-\w+).*?LOS: (CDL-\w+)/(TDL-\w+)", c)
        bw = {r[0]: r[j] for r in t6}["Simulation bandwidth"]
        out[e] = dict(bandwidth_mhz=nums(re.sub(r"\(for ISD.*?\)", "", bw)), nlos=[m.group(1), m.group(2)],
                      los=[m.group(3), m.group(4)])
    return out


def channel(its):
    out, cap = {}, None
    for kind, x in its:
        if kind == "p":
            m = re.match(r"^TABLE (A-\d+)", x)
            if m:
                cap = m.group(1)
            elif re.match(r"^A[5-7](\.\d)? ", x):
                cap = None
        elif cap and re.match(r"A-([2-9]|1\d|2[0-9]|3[0-4])$", cap) and cap not in ("A-6", "A-10"):
            out.setdefault(cap, []).append(x)
    return out


def main(a, b, c, dst):
    q = m2576(a)
    i77, i78 = items(b), items(c)
    ch, lb, bands = templates(i78)
    d = dict(source={n: dict(title=t, approved="2026-11", url=f"https://www.itu.int/pub/R-REP-M.{n[2:6]}",
                             sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
                     for n, t, p in (("M.2576-0", "Minimum requirements related to technical performance for IMT-2030 radio interface(s)", a),
                                     ("M.2577-0", "Guidelines for evaluation of radio interface technologies for IMT-2030", b),
                                     ("M.2578-0", "Requirements, evaluation criteria and submission templates for the development of IMT-2030", c))},
             requirements_m2576=q, compliance=compliance(i78, q), environments=environments(i77),
             link_level=link_level(i77), imt_bands_hz=bands, characteristics=ch, link_budget=lb,
             channel_tables=channel(i77))
    with open(dst, "w") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(dst, os.path.getsize(dst), "bytes;", len(d["compliance"]), "compliance rows,", len(ch), "characteristics items,",
          len(bands), "bands")
    return d


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    main(*sys.argv[1:4], sys.argv[4] if len(sys.argv) > 4 else
         os.path.join(here, "..", "propagon", "data", "imt2030_itu.json"))
