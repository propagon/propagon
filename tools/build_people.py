"""Build ``propagon/data/people.json``: how people walk and run, and how large they are.

Joint angles come from the Carnegie Mellon University motion capture database
(mocap.cs.cmu.edu, funded by NSF EIA-0196217, "free for use in research and
commercial projects"), in the BVH conversion by B. Hahne. Body sizes come from
the US Army survey ANSUR II (2012, 4,082 men and 1,986 women, public).
Both are read from public copies on GitHub; only the averages below are kept.

    python tools/build_people.py [--cache DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import urllib.parse
import urllib.request

import numpy as np

MOCAP = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/"
ANSUR = "https://raw.githubusercontent.com/senihberkay/US-Army-ANSUR-II/master/"
WALKS = ["07_01", "07_02", "07_03", "07_04", "07_05", "07_06", "07_07", "07_08", "07_11", "08_01", "08_02", "08_03", "08_04",
         "08_05", "08_06", "08_08", "08_09", "08_10", "16_15", "16_16", "16_31", "16_32", "35_01", "35_02", "35_03"]
RUNS = ["09_01", "09_02", "09_03", "16_35", "16_36", "35_17", "35_18", "35_22", "35_23"]
UNIT = 0.0254 / 0.45                                            # skeletons are in units of 1 / 0.45 inch
G = 9.81


def fetch(url, cache):
    path = os.path.join(cache, os.path.basename(urllib.parse.unquote(url)).replace(" ", "_"))
    if not os.path.exists(path):
        os.makedirs(cache, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r, open(path, "wb") as f:
            f.write(r.read())
    return path


def joints(path):
    """Joint positions ``{name: (T, 3)}`` in metres, those of the first frame (a T pose), and the time step."""
    lines = open(path).read().split("\n")
    name, parent, offset, channels, stack, i = [], [], [], [], [], 0
    while not lines[i].strip().startswith("MOTION"):
        t = lines[i].split()
        if t and t[0] in ("ROOT", "JOINT", "End"):
            parent.append(stack[-1] if stack else -1)
            name.append(t[1] if t[0] != "End" else name[stack[-1]] + "_end")
            offset.append(None)
            channels.append([])
        elif t and t[0] == "{":
            stack.append(len(name) - 1)
        elif t and t[0] == "}":
            stack.pop()
        elif t and t[0] == "OFFSET":
            offset[-1] = np.array(t[1:4], float)
        elif t and t[0] == "CHANNELS":
            channels[-1] = t[2:]
        i += 1
    n, dt = int(lines[i + 1].split()[1]), float(lines[i + 2].split()[2])
    M = np.array([line.split() for line in lines[i + 3:i + 3 + n]], float)
    P, R, col = {}, {}, 0
    for j, nm in enumerate(name):
        t, r = np.tile(offset[j], (n, 1)), np.tile(np.eye(3), (n, 1, 1))
        for c in channels[j]:
            v, col = M[:, col], col + 1
            ax = "XYZ".index(c[0])
            if c.endswith("position"):
                t[:, ax] += v
            else:
                a, b, q = (ax + 1) % 3, (ax + 2) % 3, np.zeros((n, 3, 3))
                q[:, ax, ax] = 1
                q[:, a, a] = q[:, b, b] = np.cos(np.radians(v))
                q[:, b, a] = np.sin(np.radians(v))
                q[:, a, b] = -q[:, b, a]
                r = r @ q
        if parent[j] >= 0:
            up = name[parent[j]]
            t, r = P[up] + np.einsum("tij,tj->ti", R[up], t), R[up] @ r
        P[nm], R[nm] = t, r
    return {k: v[1:] * UNIT for k, v in P.items()}, {k: v[0] * UNIT for k, v in P.items()}, dt


SEGMENTS = dict(thigh=("UpLeg", "Leg"), shank=("Leg", "Foot"), foot=("Foot", "ToeBase"), upper_arm=("Arm", "ForeArm"),
                forearm=("ForeArm", "Hand"))
ODD = ("trunk_side", "hips_turn", "shoulders_turn", "pelvis_side")                  # change sign from one step to the next


def cycle(path):
    """Speed, stride rate, leg length and the angles over the phase of the stride (0: left foot passes the right one)."""
    P, T0, dt = joints(path)
    h = P["Hips"]
    t = np.arange(len(h)) * dt
    mid = h[len(h) // 6:-len(h) // 6]
    fwd = (mid[-1] - mid[0]) * [1, 0, 1]
    fwd /= np.linalg.norm(fwd)
    up = np.array([0, 1.0, 0])
    left = np.cross(up, fwd)
    J = {k: np.stack([v @ fwd, v @ left, v @ up], -1) for k, v in P.items()}
    # the T pose looks along +z
    J0 = {k: np.array([v[2], v[0], v[1]]) for k, v in T0.items()}
    s = J["LeftFoot"][:, 0] - J["RightFoot"][:, 0]
    i = np.nonzero(s[:-1] * s[1:] < 0)[0]
    tz = t[i] + dt * s[i] / (s[i] - s[i + 1])
    first = 0 if s[i[0] + 1] > s[i[0]] else 1
    ph = np.interp(t, tz, np.pi * (np.arange(len(tz)) + first))
    use = (t >= tz[0]) & (t <= tz[-1])
    L = np.linalg.norm(J0["LeftUpLeg"] - J0["LeftLeg"]) + np.linalg.norm(J0["LeftLeg"] - J0["LeftFoot"])
    pc = 0.5 * (J["LeftUpLeg"] + J["RightUpLeg"])
    v = np.diff(np.interp(tz[[0, -1]], t, pc[:, 0]))[0] / (tz[-1] - tz[0])
    X = {}
    for n, (a, b) in SEGMENTS.items():
        for side, sg in (("Left", 1), ("Right", -1)):
            q = J[side + b] - J[side + a]
            q /= np.linalg.norm(q, axis=1)[:, None]
            x = np.unwrap(np.arctan2(q[:, 0], -q[:, 2]))
            if n == "foot":                                     # 0: flat on the ground
                q0 = J0[side + b] - J0[side + a]
                x = x - np.arctan2(q0[0], -q0[2])
            X[n, side] = x
            X[n + "_side", side] = np.arcsin(np.clip(sg * q[:, 1], -1, 1))
    q, q0 = J["Neck"] - pc, J0["Neck"] - 0.5 * (J0["LeftUpLeg"] + J0["RightUpLeg"])
    X["trunk"] = np.arctan2(q[:, 0], q[:, 2]) - np.arctan2(q0[0], q0[2])
    X["trunk_side"] = np.arctan2(q[:, 1], q[:, 2])
    for n, a in (("hips_turn", "UpLeg"), ("shoulders_turn", "Arm")):
        q = J["Left" + a] - J["Right" + a]
        X[n] = np.arctan2(-q[:, 0], q[:, 1])
    ground = min(J["LeftToeBase"][:, 2].min(), J["RightToeBase"][:, 2].min())
    x = pc[:, 0] - v * t
    X["pelvis_ahead"] = (x - x[use].mean()) / L
    X["pelvis_side"] = (pc[:, 1] - np.polyval(np.polyfit(t[use], pc[use, 1], 1), t)) / L
    X["pelvis_up"] = (pc[:, 2] - ground) / L
    half = np.linalg.norm(J0["LeftUpLeg"] - J0["RightUpLeg"]) / 2 / L
    return dict(v=v, f=(len(tz) - 1) / 2 / (tz[-1] - tz[0]), L=L, ph=ph[use], X={k: a[use] for k, a in X.items()}, half=half)


def basis(ph, K):
    return np.stack([np.ones_like(ph)] + [g(k * ph) for k in range(1, K + 1) for g in (np.cos, np.sin)], -1)


def fourier(c, K):
    """Fourier coefficients of every signal, left and right side together."""
    out = {}
    for n in {k[0] if isinstance(k, tuple) else k for k in c["X"]}:
        if (n, "Left") in c["X"]:
            y = np.r_[c["X"][n, "Left"], c["X"][n, "Right"]]
        else:
            y = np.r_[c["X"][n], (-1 if n in ODD else 1) * c["X"][n]]
        k = K if n in ("thigh", "shank", "foot") else 4
        A = np.r_[basis(c["ph"], k), basis(c["ph"] + np.pi, k)]
        w = np.r_[1e-3, np.repeat(1e-2 * np.arange(1, k + 1) ** 2, 2)]             # smooth where a recording has gaps
        out[n] = np.linalg.lstsq(np.r_[A, np.diag(w)], np.r_[y, np.zeros(len(w))], rcond=None)[0]
    return out


def gait(names, cache, K=6):
    C = [cycle(fetch(f"{MOCAP}0{n[:2]}/{n}.bvh", cache)) for n in names]
    who = np.array([n[:2] for n in names])
    w = np.sqrt([1 / np.sum(who == a) for a in who])            # every person counts the same
    u = np.array([c["v"] / np.sqrt(G * c["L"]) for c in C])
    rate = np.array([c["f"] * np.sqrt(c["L"] / G) for c in C])
    b, a = np.polyfit(np.log(u), np.log(rate), 1, w=w)
    u0 = float(np.average(u, weights=w ** 2))
    F = [fourier(c, K) for c in C]
    A = np.stack([np.ones_like(u), u - u0], 1) * w[:, None]
    table = {}
    for n in sorted(F[0]):
        Y = np.array([f[n] for f in F])
        fit = np.linalg.lstsq(A, Y * w[:, None], rcond=None)[0]
        table[n] = [np.round(fit[0], 4).tolist(), np.round(fit[1], 4).tolist()]
    err = {}
    for c in C:                                                 # spread of single recordings around the table
        for n in ("thigh", "shank", "foot", "upper_arm", "forearm"):
            m = np.array(table[n][0]) + (c["v"] / np.sqrt(G * c["L"]) - u0) * np.array(table[n][1])
            r = c["X"][n, "Left"] - basis(c["ph"], (len(m) - 1) // 2) @ m
            err.setdefault(n, []).append(np.degrees(np.sqrt(np.mean(r ** 2))))
    print(f"{len(C)} recordings of {len(set(who))} people, {min(c['v'] for c in C):.2f} to {max(c['v'] for c in C):.2f} m/s, "
          f"strides per second {np.exp(a):.3f} u^{b:.3f}, spread of single recordings (degrees):",
          {k: round(float(np.mean(v)), 1) for k, v in err.items()})
    return dict(froude=[round(float(u.min()), 3), round(float(u.max()), 3)], froude0=round(u0, 4),
                rate=[round(float(np.exp(a)), 4), round(float(b), 4)], angles=table), float(np.mean([c["half"] for c in C]))


def bodies(cache):
    """Body sizes as fractions of the height, average of men and women."""
    out = {}
    for name in ("ANSUR II MALE Public.csv", "ANSUR II FEMALE Public.csv"):
        with open(fetch(ANSUR + urllib.parse.quote(name), cache), encoding="latin-1") as f:
            rows = list(csv.reader(f))
        head = [x.lower() for x in rows[0]]
        col = lambda n: np.mean([float(r[head.index(n)]) for r in rows[1:]])           # noqa: B023, E731
        h = col("stature")
        for n in ("chestbreadth chestdepth chestcircumference waistbreadth waistdepth waistcircumference hipbreadth buttockdepth "
                  "buttockcircumference biacromialbreadth acromialheight suprasternaleheight tenthribheight iliocristaleheight "
                  "crotchheight trochanterionheight lateralfemoralepicondyleheight lateralmalleolusheight thighcircumference "
                  "lowerthighcircumference calfcircumference anklecircumference bicepscircumferenceflexed "
                  "forearmcircumferenceflexed wristcircumference acromionradialelength radialestylionlength handlength handbreadth "
                  "headlength headbreadth sittingheight eyeheightsitting mentonsellionlength cervicaleheight neckcircumference "
                  "footlength footbreadthhorizontal").split():
            out.setdefault(n, []).append(col(n) / h)
    return {n: round(float(np.mean(v)), 4) for n, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/propagon/people"))
    a = ap.parse_args()
    walk, half = gait(WALKS, a.cache)
    run, half2 = gait(RUNS, a.cache)
    out = dict(source="Angles: Carnegie Mellon University Graphics Lab Motion Capture Database, mocap.cs.cmu.edu, created with funding "
                      "from NSF EIA-0196217. Sizes: 2012 Anthropometric Survey of U.S. Army Personnel (ANSUR II), public data. "
                      "Built by tools/build_people.py.",
               note="angles[name] = [c0, c1]: Fourier coefficients c0 + (u - froude0) c1 over the phase of the stride (constant, cos, "
                    "sin, cos 2, sin 2, ...), u = speed / sqrt(g leg). Radians; pelvis_* in leg lengths. Limbs: 0 hangs down, positive "
                    "forward; the right side is half a stride later. rate = [a, b]: strides per second a u^b sqrt(g / leg).",
               walk=walk, run=run, hip_half_width=round((half + half2) / 2, 4), body=bodies(a.cache))
    path = os.path.join(os.path.dirname(__file__), "..", "propagon", "data", "people.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=0, separators=(",", ":"))
        f.write("\n")
    print("wrote", os.path.normpath(path), os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
