"""How warm the Moon looks at radio frequencies: writes the table ``propagon/data/moon_brightness.json``.

    python tools/make_moon_brightness.py              # about 10 s

The heat equation in the ground (``planets.lunar_temperature``) and the loss of the soil that the radiometer of Chang'E-2 saw give the brightness
temperature of the ground by frequency, latitude and local hour. The table saves this work when a link needs the noise of the Moon in a dish."""
import json
from pathlib import Path

import numpy as np

from propagon import planets as pp

GHZ = (0.3, 0.6, 1.0, 2.3, 5.0, 8.4, 12.0, 18.0, 26.0, 32.0, 43.0, 60.0, 100.0)
LATITUDE = (0, 15, 30, 45, 60, 70, 80, 85, 90)
ELEVATION = (0, 2, 5, 10, 15, 20, 30, 45, 60, 90)


def main():
    soil = pp.lunar_soil(model="radiometer")
    rows, limb = [], []
    for f in GHZ:
        rows.append([[round(pp.ground_temperature(f * 1e9, "moon", float(lat), h, soil), 1) for h in range(24)] for lat in LATITUDE])
        te, tm = soil.reflection(f * 1e9, np.maximum(np.array(ELEVATION, float), 1e-3))
        seen = 1 - 0.5 * (np.abs(te) ** 2 + np.abs(tm) ** 2)
        limb.append([round(float(q), 4) for q in seen / seen[-1]])
    out = dict(note="Brightness temperature in K of the Moon's ground seen from above, kelvin[frequency][latitude][local hour], and its share limb[frequency]"
                    "[elevation] at lower angles. Made by tools/make_moon_brightness.py.", ghz=GHZ, latitude=LATITUDE, elevation=ELEVATION, limb=limb, kelvin=rows)
    path = Path(pp.__file__).parent / "data" / "moon_brightness.json"
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
