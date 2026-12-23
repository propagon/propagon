"""The AI benchmarks: frozen data, reference methods, your own predictions and the ranking, on ``propagon.benchmarks``."""
from __future__ import annotations

import importlib.util
import json
import urllib.error

import numpy as np

from propagon import benchmarks as bench

from . import bars, cdf, choice, file, fmt, heat, lines, study, table

SETS = {"test": "Same kind of data", "shift": "Other conditions"}
NAMES = {"rmse_db": "RMS error (dB)", "rmse_los_db": "RMS error in line of sight (dB)", "rmse_nlos_db": "RMS error without line of sight (dB)",
         "median_abs_db": "Median error (dB)", "bias_db": "Bias (dB)", "path_balanced_accuracy": "Coverage found (%)", "sgcs": "Similarity (SGCS)",
         "nmse_db": "Error, NMSE (dB)", "sgcs_last": "Similarity at the last instant", "top1": "Best beam found (%)", "top4": "Best beam among four (%)",
         "within_1db": "Within 1 dB of the best (%)", "rsrp_loss_db": "Power lost (dB)", "top1_last": "Best beam at the last instant (%)",
         "error_90_m": "Error of 90 % of the devices (m)", "error_50_m": "Median error (m)", "mean_m": "Mean error (m)",
         "eps_error_pct": "Permittivity error (%)", "gain_rmse_db": "Gain, RMS error (dB)", "gain_median_abs_db": "Gain, median error (dB)",
         "crps_db": "CRPS (dB)", "coverage_90": "Inside the 90 % interval (%)", **{f"sgcs_{b}": f"Similarity with {b} bits" for b in bench.PAYLOADS}}
START = '''"""{title}: a program to start from.

{question}
Score the two files that it writes in Propagon, System, AI benchmarks.
"""
from propagon import benchmarks as bench

TASK = "{task}"
train = bench.load(TASK, "train")            # train on this, choose settings with "val"
print(train.summary())


def predict(split):
    s = bench.load(TASK, split)
    # Your method goes here: use s.inputs only and return {arrays}.
    # Until then, a reference method answers.
    return bench.run_baseline(TASK, "{method}", s)


for split in ("test", "shift"):
    p = predict(split)
    print(split, bench.score(TASK, p, split))
    print("Saved", bench.save_predictions(f"{task}_{{split}}.npz", p))
'''


def _name(metric):
    return NAMES.get(metric) or (f"Error after {metric[5:-5]} ms (dB)" if metric.startswith("nmse_") else metric)


def _methods(task):
    torch = importlib.util.find_spec("torch") is not None
    return {"": "Nothing, show the published ranking"} | {k: v["title"] for k, v in bench.baselines(task).items() if torch or "PyTorch" not in v["title"]}


def _own(path, split):
    try:
        return bench.load_predictions(path)
    except Exception as e:                         # a wrong file fails in many ways
        raise ValueError(f"The predictions for {SETS[split].lower()} cannot be read: {e}") from None


def _pictures(t, s, p, who):
    """What the predictions look like next to the truth."""
    if t.name == "radio-map":
        true = s.targets["excess_db"][0]
        ax = s.meta["x0"] + s.meta["cell"] * np.arange(true.shape[0])
        guess = np.where(np.isfinite(true), p["excess_db"][0], np.nan)
        return [heat(f"Loss over free space, first map: {n}", "East (m)", "North (m)", np.clip(z, 0, s.meta["cap_db"]), ax, ax, "dB") for n, z in (("truth", true), (who, guess))]
    if t.name == "positioning":
        a, b = s.targets["position"], p["position"]
        k = np.linspace(0, len(a) - 1, 150).astype(int)
        return [lines("Where the devices are", "East (m)", "North (m)", [("True", a[k, 0], a[k, 1], "dots"), ("Predicted", b[k, 0], b[k, 1], "dots")], equal=True),
                cdf("Position error", "m", [(who, np.linalg.norm(a - b, axis=1))])]
    if t.name in ("materials", "measured-rss"):
        if t.name == "materials":
            a, b, title, unit = s.targets["eps"].ravel(), p["eps"].ravel(), "Permittivity of the walls", ""
        else:
            k = np.linspace(0, len(s) - 1, 800).astype(int)
            a, b, title, unit = s.targets["rss_dbm"][k], p["rss_dbm"][k], "Signal strength", " (dBm)"
        ends = [float(a.min()), float(a.max())]
        return [lines(title, "True" + unit, "Predicted" + unit, [(who, a, b, "dots"), ("Perfect", ends, ends, "dash")])]
    if t.name.startswith("beam"):
        r, q = s.targets["rsrp"], p["scores"]
        lost = r.max(-1) - np.take_along_axis(r, q.argmax(-1)[..., None], -1)[..., 0]
        return [cdf("Power lost with the predicted beam", "dB", [(who, lost)])]
    if t.name == "csi-prediction":
        h, g = s.targets["h"], p["h"]
        ms = 1e3 * s.meta["period_s"]
        e = [10 * np.log10(np.sum(np.abs(g[:, k] - h[:, k]) ** 2, (1, 2, 3)) / np.sum(np.abs(h[:, k]) ** 2, (1, 2, 3)) + 1e-12) for k in range(h.shape[1])]
        return [cdf("Error of every device", "dB", [(f"{ms * (k + 1):g} ms ahead", v) for k, v in enumerate(e)])]
    w = s.inputs["w"]
    norm = lambda v: np.maximum(np.sum(np.abs(v) ** 2, -1), 1e-30)  # noqa: E731
    return [cdf("Similarity of every report", "SGCS", [(f"{b} bits", np.mean(np.abs(np.sum(np.conj(p[f"w_{b}"]) * w, -1)) ** 2 / norm(p[f"w_{b}"]) / norm(w), 1)) for b in bench.PAYLOADS])]


@study("system", "benchmark", "AI benchmarks",
       "Eight tasks for AI in the radio channel with the same data and the same scoring for everyone. Run a reference method, or score the predictions of your own model and see where it ranks.",
       [choice("task", "Task", "beam-spatial", {t.name: t.title for t in bench.tasks()}),
        *(choice(f"m_{t.name}", "Run a reference method", {"beam-spatial": "knn"}.get(t.name, ""), _methods(t.name), when={"task": [t.name]}) for t in bench.tasks()),
        file("test", "Your predictions, same kind of data", "Predictions (*.npz)"), file("shift", "Your predictions, other conditions", "Predictions (*.npz)")], memory=2.0)
def benchmark(p, ctx):
    t = bench.task(p["task"])
    method = p[f"m_{t.name}"]
    paths = {k: p[k] for k in SETS if p[k]}
    if len(paths) == 1:
        raise ValueError("Choose both files of your predictions, or neither. The ranking needs both sets of data")
    runs = {}                                      # who -> split -> (predictions, scores)
    files = ["start.py"]
    train = "train" if method and bench.baselines(t.name)[method]["trained"] else None
    sets = {}
    if method or paths:
        try:
            for i, k in enumerate([*SETS, *([train] if train else [])]):
                ctx.progress(0.02 + 0.06 * i, "Getting the data")
                sets[k] = bench.load(t.name, k)
        except (urllib.error.URLError, TimeoutError) as e:
            raise ValueError(f"The data of this task could not be downloaded. Check the internet connection ({getattr(e, 'reason', e)})") from None
    for i, k in enumerate(SETS):
        if paths:
            ctx.progress(0.2, "Scoring your predictions")
            pred = _own(paths[k], k)
            try:
                runs.setdefault("Yours", {})[k] = (pred, bench.score(t.name, pred, sets[k]))
            except ValueError as e:
                raise ValueError(f"Your predictions for {SETS[k].lower()} do not fit: {e}") from None
        if method:
            ctx.progress(0.25 + 0.35 * i, "Running the method")
            pred = bench.run_baseline(t.name, method, sets[k], sets.get("train"))
            runs.setdefault("This run", {})[k] = (pred, bench.score(t.name, pred, sets[k]))
            files.append(f"{t.name}_{k}.npz")
            bench.save_predictions(ctx.file(files[-1]), pred)
    ctx.progress(0.95, "Ranking")
    title = {"This run": "This run: " + _methods(t.name).get(method, ""), "Yours": "Yours"}
    if paths:
        mine = bench.entry(t.name, "mine", paths, title="Yours")
        with open(ctx.file("entry.json"), "w", encoding="utf-8") as f:
            json.dump(mine, f, indent=1)
        files.append("entry.json")
    arrays = "{" + ", ".join(f'"{k}": (samples, {", ".join(map(str, v))})' if v else f'"{k}": (samples,)' for k, v in t.predict.items()) + "}"
    simple = next(iter(bench.baselines(t.name)))
    with open(ctx.file("start.py"), "w", encoding="utf-8") as f:
        f.write(START.format(title=t.title, question=t.question, task=t.name, arrays=arrays, method=simple))
    boards = {k: bench.leaderboard(t.name, k, [mine] if paths else []) for k in SETS}
    order = [r["title"] for r in boards["test"]]
    value = {k: {r["title"]: r["value"] for r in b} for k, b in boards.items()}
    unit = _name(t.primary)
    better = "Higher is better." if t.higher else "Lower is better."
    tables = [table(f"Ranking: {SETS[k].lower()}", ["Place", "Method", unit, "95 % interval"], [[r["rank"], r["title"], r["value"], f"{fmt(r['ci95'][0])} to {fmt(r['ci95'][1])}"] for r in b]) for k, b in boards.items()]
    if runs:
        cols = [(who, k) for who in runs for k in SETS]
        rows = [m for m, v in runs[cols[0][0]]["test"][1].items() if m not in ("primary", "n", "ci95")]
        tables.insert(0, table("All scores", ["Score", *(f"{who}, {SETS[k].lower()}" for who, k in cols)], [[_name(m), *(runs[who][k][1].get(m, "–") for who, k in cols)] for m in rows]))
    charts = [bars("Published and own results" if paths else "Published results", unit, order, [(SETS[k], [value[k][n] for n in order]) for k in SETS], note=better)]
    for who, r in runs.items():
        charts += _pictures(t, sets["test"], r["test"][0], who)
    best = boards["test"][0]
    kpis = [("Best published result" if best["method"] != "mine" else "Best result: yours", fmt(best["value"]))]
    for who, r in runs.items():
        kpis += [(f"{who}, {SETS[k].lower()}", fmt(v[1][t.primary])) for k, v in r.items()]
    if paths:
        kpis += [("Your place", f"{next(r['rank'] for r in boards['test'] if r['method'] == 'mine')} of {len(order)}")]
    return dict(kpis=kpis, charts=charts, tables=tables, files=files,
                notes=[t.question, f"The score is: {unit}. {better}", f"Other conditions: {t.shift}.",
                       title["This run"] + ". Trained networks can differ a little from the published score on another computer." if method else "",
                       "start.py is a program for your own method. Open it in Code. It writes the two files to choose here."])
