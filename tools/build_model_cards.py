"""Write propagon/data/model_cards.json: one card per trained model in Propagon.

Runs the full evaluation of each model (a few minutes on 4 cores), reads the
results stored with the weights when the training tool already measured them on
unseen data, and records each model's reproducible check value and SHA-256.

    python tools/build_model_cards.py            # all models
    python tools/build_model_cards.py --quick    # small evaluations (for tests)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import propagon  # noqa: E402
from propagon.ai import hub  # noqa: E402

warnings.simplefilter("ignore")
ROOT = Path(__file__).resolve().parent.parent
HELD_OUT = (6.0, 30.0, 70.0)        # carriers left out of the generative training
# Leaderboard entries of propagon.benchmarks made with a bundled model: card id -> [(task, method)]
BENCHMARKS = {"neural-radio-map": [("radio-map", "network-generated")]}


def benchmark_rows(model_id):
    try:
        from propagon.benchmarks import leaderboard
        from propagon.benchmarks.core import task
    except ImportError:
        return []
    rows = []
    for name, method in BENCHMARKS.get(model_id, []):
        t = task(name)
        for split in ("test", "shift"):
            lb = leaderboard(name, split)
            me = next(r for r in lb if r["method"] == method)
            rows.append(dict(task=name, method=method, split=split, metric=t.primary, value=me["value"],
                             unit=t.unit, rank=me["rank"], of=len(lb), best=lb[0]["title"], best_value=lb[0]["value"],
                             higher_is_better=t.higher))
    return rows


def count_params(obj, seen=None, depth=0) -> int:
    """Number of weights in a model: every float array reachable from it."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 10:
        return 0
    seen.add(id(obj))
    if hasattr(obj, "n_params") and not isinstance(obj, type):
        v = obj.n_params
        return int(v() if callable(v) else v)
    if isinstance(obj, np.ndarray):
        return int(obj.size) if obj.dtype.kind == "f" else 0
    if isinstance(obj, dict):
        return sum(count_params(v, seen, depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(count_params(v, seen, depth + 1) for v in obj)
    if hasattr(obj, "__dict__") and type(obj).__module__.startswith("propagon"):
        return sum(count_params(v, seen, depth + 1) for v in vars(obj).values())
    return 0


def rel(p: Path) -> str:
    return str(p.resolve().relative_to(ROOT / "propagon"))


# --------------------------------------------------------------------------- #
def card_statistics(quick):
    from propagon.ai.generative import validate_statistics, statistics_model
    m = statistics_model()
    n = 400 if quick else 2000
    rows, ks_all, mod, gen = [], [], {}, {}
    for sc in ("UMa", "UMi", "InH"):
        for f in HELD_OUT:
            v = validate_statistics(m, sc, f, n=n, seed=7)
            ks_all += [r["ks"] for r in v.values()]
            for k, r in v.items():
                if "model_vs_3gpp" in r:
                    mod.setdefault(k, []).append(r["model_vs_3gpp"])
                    gen.setdefault(k, []).append(r["generator_vs_3gpp"])
    worse = {k: float(np.max(np.subtract(mod[k], gen[k]))) for k in mod}
    rows.append(dict(name="Median KS distance to the generator", value=float(np.median(ks_all)), unit="",
                     data=f"UMa, UMi, InH at 6, 30, 70 GHz (carriers not trained on), {n} users each"))
    rows.append(dict(name="Coupling loss, median distance to the 3GPP curves", value=float(np.median(mod["coupling_loss"])),
                     unit="dB", reference=float(np.median(gen["coupling_loss"])), reference_name="generator",
                     data="5th-95th percentiles, same drops"))
    rows.append(dict(name="DS, median distance to the 3GPP curves", value=float(np.median(mod["ds"])), unit="ns",
                     reference=float(np.median(gen["ds"])), reference_name="generator", data="same drops"))
    extra = (f"At carriers it was not trained on, its percentiles are at most {worse['coupling_loss']:.1f} dB, "
             f"{worse['ds']:.1f} ns or {max(worse[k] for k in ('asd', 'asa', 'zsd', 'zsa')):.1f} deg further from "
             "the 3GPP calibration curves than the generator's own.")
    meta = m.model.meta
    return dict(
        id="channel-statistics-diffusion", name="Channel statistics diffusion model", task="channel",
        summary="Samples the network statistics of a 3GPP calibration drop (coupling loss, geometry, delay and "
                "angle spreads) for a scenario and carrier, as the TR 38.901 generator would produce them.",
        file="data/genchan_statistics.json", introduced="2.3.0",
        loader="propagon.ai.statistics_model()",
        inputs="scenario (UMa, UMi, InH), carrier frequency (GHz), number of users",
        outputs="coupling loss (dB), geometry (dB), DS (ns), ASD, ASA, ZSD, ZSA (deg) per user",
        training={"Data": "TR 38.901 Rel-18 calibration drops from Propagon's generator",
                  "Scenarios": meta["scenarios"], "Carriers (GHz)": meta["train_fcs_ghz"],
                  "Users per drop": meta["n_ue"], "Model": "conditional DDPM, NumPy"},
        valid={"Scenarios": "UMa, UMi, InH-Office-Open", "Carrier": "2 to 100 GHz"},
        metrics=rows,
        limits=["Reproduces Propagon's TR 38.901 generator, not measurements.",
                extra,
                "Diffusion tails give rare outliers: use percentiles (1st to 99th) rather than extremes.",
                "Sampling 1,000 users in the browser is slower than running the generator."],
        uses=["Fast statistics for system-level studies", "Example of training a generative channel model"],
        docs="https://propagon.github.io/docs/generative-models/",
        model=m)


def card_link(quick):
    from propagon.ai.generative import link_model, link_training_data, ks_distance, STATES, LINK_NAMES
    m = link_model()
    n = 400 if quick else 3000
    per = {k: [] for k in LINK_NAMES}
    for sc in ("UMa", "UMi", "InH"):
        for f in HELD_OUT:
            X, C = link_training_data(scenarios=(sc,), fcs_ghz=(f,), n=n, seed=11)
            G = m.model.sample(C, 5)
            st = np.argmax(C[:, 6:9], 1)
            for k in range(3):
                if (st == k).sum() < 50:
                    continue
                for j, nm in enumerate(LINK_NAMES):
                    per[nm].append(ks_distance(G[st == k, j], X[st == k, j]))
    rows = [dict(name="Median KS distance to the generator, all outputs",
                 value=float(np.median(sum(per.values(), []))), unit="",
                 data=f"UMa, UMi, InH at 6, 30, 70 GHz, LOS / NLOS / O2I, {n} links each")]
    rows += [dict(name=f"Median KS distance, {nm}", value=float(np.median(v)), unit="", data="same links")
             for nm, v in per.items()]
    meta = m.model.meta
    return dict(
        id="channel-link-diffusion", name="Link statistics diffusion model", task="channel",
        summary="Samples path loss with shadowing and the five spreads of one link, given scenario, carrier, "
                "distance, UT height and LOS, NLOS or O2I state.",
        file="data/genchan_link.json", introduced="2.3.0", loader="propagon.ai.link_model()",
        inputs="scenario, carrier (GHz), 2D distance (m), UT height (m), state",
        outputs="loss (dB), DS (ns), ASD, ASA, ZSD, ZSA (deg)",
        training={"Data": "TR 38.901 Rel-18 path loss and correlated LSPs (Sec. 7.5 steps 1-4)",
                  "Scenarios": meta["scenarios"], "States": meta["states"],
                  "Carriers (GHz)": meta["train_fcs_ghz"], "Model": "conditional DDPM, NumPy"},
        valid={"Distance": "10 m to 1 km (UMa), 500 m (UMi), 100 m (InH)", "Carrier": "2 to 100 GHz"},
        metrics=rows,
        limits=["Learns the generator's statistics, including its model limits.",
                "Links are independent: no spatial consistency between nearby users."],
        uses=["Drop-in statistics for link budgets and quick system studies"],
        docs="https://propagon.github.io/docs/generative-models/", model=m)


def card_radiomap(quick):
    from propagon.ai.radiomap import neural_radio_map
    m = neural_radio_map()
    info = json.loads((ROOT / "propagon/data/neural_radiomap.json").read_text())["info"]
    e = info["evaluation"]
    rows = [dict(name="LOS RMSE against the ray tracer", value=e["rmse_los_db"], unit="dB", data="10 unseen generated cities"),
            dict(name="NLOS RMSE", value=e["rmse_nlos_db"], unit="dB", data="same cities"),
            dict(name="NLOS median absolute error", value=e["median_abs_nlos_db"], unit="dB", data="same cities"),
            dict(name="Cells with no path flagged", value=e["nopath_recall"], unit="", data="same cities"),
            dict(name="Time per 256 x 256 m map", value=e["t_model_s"], unit="s",
                 reference=e["t_tracer_s"], reference_name="ray tracer", data="4-core CPU")]
    return dict(
        id="neural-radio-map", name="Neural radio map", task="radio map",
        summary="Predicts a 4 m coverage and path-loss map of a 256 x 256 m area from the building map and the "
                "transmitter position, about 50 times faster than the ray tracer it learned from.",
        file="data/neural_radiomap.json", introduced="2.18.0", loader="propagon.ai.neural_radio_map()",
        inputs="Scene with buildings, transmitter position (x, y, z)",
        outputs="gain (dB) per 4 m cell and a no-path flag",
        training={"Data": f"{info['n_maps']} generated cities traced by {info['tracer']}",
                  "Carrier (GHz)": info["fc_ghz"], "Receiver height (m)": info["rx_height_m"],
                  "Epochs": info["epochs"], "Model": f"dilated residual CNN, {info['channels']} channels"},
        valid={"Area": "256 x 256 m, 4 m cells", "Carrier": "3.5 GHz", "Receiver height": "1.5 m",
               "Buildings": "flat-roofed blocks"},
        metrics=rows,
        limits=["NLOS error is large, partly because traced maps jump sharply from cell to cell.",
                "Trained at 3.5 GHz only, with reflections and diffraction up to two interactions.",
                "On a regular Manhattan grid the RMSE is 6.9 dB.",
                "On the real cities of the radio-map benchmark it is 13.8 dB RMS (4th of 5); the same network "
                "trained on those cities reaches 10.4 dB. Retrain it on real maps for real sites."],
        uses=["Fast first look at coverage before tracing", "Site-planning loops that need many maps"],
        docs="https://propagon.github.io/docs/neural-radio-maps/", model=m)


def card_csi(key, model_id, quick):
    from propagon.ai.csi import csi_models
    ms = csi_models()
    info = ms["info"]
    comp = next(r for r in info["compression"]["ai"] if r["range"] == key)
    cmp_ = info["comparison"]["compression"][key]
    m = ms[key]
    rows = [dict(name="Mean SGCS (layer 1)", value=comp["sgcs"], unit="", reference=comp["etype2_same_payload"],
                 reference_name="eType II at the same payload", data=f"{info['compression']['n']} unseen users"),
            dict(name="Gain over the codebook", value=comp["gain"], unit="SGCS",
                 reference=cmp_["companies_gain"]["median"], reference_name="TR 38.843 companies' median",
                 data="same users"),
            dict(name="Payload", value=m.payload, unit="bits", data=f"{m.payload - m.bits * m.n_latent} basis bits + {m.n_latent} latents of {m.bits} bits")]
    return dict(
        id=model_id, name=f"CSI compressor, {m.payload} bits", task="CSI",
        summary="Autoencoder that compresses the Rel-16 eType II coefficients of a 32-port channel into a fixed "
                f"{m.payload}-bit report (TR 38.843 payload range {key}).",
        file="data/csi_models.json", introduced="2.24.0", loader=f"propagon.ai.csi_models()[\"{key}\"]",
        inputs="layer-1 precoders, 14 subbands x 32 ports (complex)",
        outputs="reconstructed precoders, same shape",
        training={"Data": info["dataset"], "Users": m.info.get("n_train"), "Epochs": m.info.get("epochs"),
                  "Model": f"MLP on the coefficients of {m.L} beams x {m.M} delay bases, {m.info.get('hidden')} hidden, "
                           f"{m.n_latent} latents x {m.bits} bits"},
        valid={"Antenna": "32 ports (8 x 2 x 2 pol)", "Scenario": "UMa 2 GHz, TR 38.843 Table 6.2.1-1",
               "Subbands": 14},
        metrics=rows,
        limits=["Gains are smaller than the TR 38.843 companies' median.",
                "Trained on one scenario and antenna layout only."]
               + (["Below the codebook at this payload."] if comp["gain"] < 0 else []),
        uses=["Baseline for AI CSI feedback studies", "Reference for the AI benchmarks"],
        docs="https://propagon.github.io/docs/csi-compression-prediction/", model=m)


def card_predictor(quick):
    from propagon.ai.csi import csi_models
    ms = csi_models()
    p = ms["info"]["prediction"]
    cmp_ = ms["info"]["comparison"]["prediction"]
    m = ms["predictor"]
    rows = [dict(name="Gain at 30 km/h over the last report", value=p["30.0"]["ai"]["sgcs"] - p["30.0"]["nearest"]["sgcs"],
                 unit="SGCS", reference=cmp_["30.0"]["companies_gain"]["median"],
                 reference_name="TR 38.843 companies' median", data="unseen users, 5 ms period")]
    for sp in ("10.0", "30.0", "60.0"):
        rows.append(dict(name=f"SGCS at {float(sp):.0f} km/h", value=p[sp]["ai"]["sgcs"], unit="",
                         reference=p[sp]["nearest"]["sgcs"], reference_name="last report",
                         data="unseen users, 5 ms period"))
    return dict(
        id="csi-predictor", name="CSI predictor", task="CSI",
        summary="Predicts the next CSI report (5 ms ahead) from the last four, tap by tap in the beam-delay domain.",
        file="data/csi_models.json", introduced="2.24.0", loader="propagon.ai.csi_models()[\"predictor\"]",
        inputs="past 4 subband channels (rx x 32 ports x 14 subbands)",
        outputs="next subband channel",
        training={"Data": "csi_dataset(purpose='prediction'), UMa 2 GHz", "Speeds (km/h)": m.info.get("speeds_kmh"),
                  "Windows": m.info.get("n_windows"), "Model": f"per-tap MLP, {m.info.get('hidden')} hidden"},
        valid={"Speed": "10 to 60 km/h", "Report period": "5 ms"},
        metrics=rows,
        limits=["At 10 km/h a Wiener filter is as good or better.", "One step ahead only."],
        uses=["Ageing compensation for CSI feedback studies"],
        docs="https://propagon.github.io/docs/csi-compression-prediction/", model=m)


def card_receiver(scheme, quick):
    from propagon.link.neural import load_receiver
    m = load_receiver(scheme)
    path = ROOT / f"propagon/link/data/neural_rx_{scheme}.json"
    info = json.loads(path.read_text())["info"]
    tr = info["training"]
    val = info["validation"]
    rows = []
    for r in sorted(val, key=lambda r: (r["speed_kmh"] != 120, -r["snr_db"])):
        if r["dmrs_additional"] == 0 and r["speed_kmh"] in (30, 120):
            rows.append(dict(name=f"BMD rate, 1 DM-RS, {r['speed_kmh']} km/h, {r['snr_db']} dB", value=r["neural"],
                             unit="", reference=r["lmmse"], reference_name="LMMSE", data="TDL-A (not trained on)"))
    label = {"qpsk": "QPSK", "16qam": "16QAM", "64qam": "64QAM"}[scheme]
    return dict(
        id=f"neural-receiver-{scheme}", name=f"Neural receiver, {label}", task="receiver",
        summary=f"Convolutional receiver for {label} PDSCH that replaces channel estimation, equalisation and "
                "demapping, and keeps working on fast channels with a single DM-RS symbol.",
        file=rel(path), introduced="Link 2.3.0", loader=f"propagon.link.neural.load_receiver(\"{scheme}\")",
        inputs="received resource grid on 2 antennas, LMMSE estimate, DM-RS",
        outputs="bit LLRs",
        training={"Data": "TDL-B and TDL-C slots", "Delay spread (ns)": tr["delay_spread_ns"],
                  "Speed (km/h)": tr["speed_kmh"], "SNR (dB)": tr["snr_db"], "Steps": tr["steps"],
                  "PRBs": tr["n_rb"], "SCS (kHz)": tr["scs_khz"]},
        valid={"Layers": 1, "Receive antennas": 2, "Carrier": "around 4 GHz", "Bandwidth": "any number of PRBs at 30 kHz"},
        metrics=rows,
        limits=["One layer only, no PT-RS tracking.",
                "On slow channels with two DM-RS symbols it is no better than LMMSE."],
        uses=["High-speed links with sparse pilots", "Starting point for training your own receiver"],
        docs="https://propagon.github.io/docs/link-neural/", model=m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(hub.CARDS_FILE))
    a = ap.parse_args()
    builders = [card_statistics, card_link, card_radiomap,
                lambda q: card_csi("X", "csi-compressor-80", q), lambda q: card_csi("Y", "csi-compressor-129", q),
                lambda q: card_csi("Z", "csi-compressor-234", q), card_predictor,
                lambda q: card_receiver("qpsk", q), lambda q: card_receiver("16qam", q),
                lambda q: card_receiver("64qam", q)]
    cards = []
    for b in builders:
        t = time.time()
        d = b(a.quick)
        model = d.pop("model")
        c = hub.ModelCard.from_dict(d)
        p = c.path()
        c.size_bytes = p.stat().st_size
        c.sha256 = hub.sha256(p)
        c.parameters = count_params(model)
        spec = hub.SPECS[c.id]
        c.benchmarks = benchmark_rows(c.id)
        c.check = dict(what=spec.what, value=float(spec.check(model)), tolerance=spec.tolerance)
        cards.append(c.to_dict())
        print(f"{c.id:30s} {c.parameters:>9,} params  check {c.check['value']:.4f}  {time.time() - t:.0f} s", flush=True)
    out = dict(format="propagon-model-cards", version=1, propagon=propagon.__version__,
               created_by="tools/build_model_cards.py", models=cards)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
