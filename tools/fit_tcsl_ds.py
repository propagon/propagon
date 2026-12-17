"""Fit the TCSL delay-spread calibration factors (Propagon 2.0.1).

For every temporal parameter set this draws omnidirectional channels with the
published procedure (no delay scaling, no measurement threshold), takes the
median RMS delay spread and stores published_median / model_median in
``propagon/data/tcsl_ds_factor.json``. The published
medians are ``published_sim_omni_ds_median_ns`` (each paper's own simulator).

    python tools/fit_tcsl_ds.py [draws]
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from propagon import tcsl  # noqa: E402

warnings.simplefilter("ignore")
draws = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
pub = tcsl.tables()["published_sim_omni_ds_median_ns"]
path = Path(tcsl.__file__).parent / "data" / "tcsl_ds_factor.json"
out = {"_note": f"published median / model median of the omni RMS DS, {draws} draws, seed 2001, "
                "delay_scaling='none', apply_threshold=False"}
for sc in ("UMi", "InH"):
    out[sc] = {}
    for band, st in pub[sc].items():
        out[sc][band] = {}
        for cond, target in st.items():
            m = tcsl.TCSLModel(sc, delay_scaling="none", ds_calibration=False, apply_threshold=False, seed=2001)
            ds = [m.generate(20.0, float(band) * 1e9, los=cond == "LOS").delay_spread() for _ in range(draws)]
            med = float(np.median(ds)) * 1e9
            out[sc][band][cond] = round(target / med, 4)
            print(sc, band, cond, f"model {med:.2f} ns, published {target} ns, factor {target / med:.3f}")
path.write_text(json.dumps(out, indent=2) + "\n")
