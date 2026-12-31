"""Checks of propagon.ocean against theory, other models and published measurements.

    python tools/check_ocean.py                                 # all, about two minutes
    python tools/check_ocean.py light                           # only: sound, light, radio or sea
    python tools/check_ocean.py --json docs/ocean-benchmark.json  # and write the results down, for tools/release_checks.py

The numbers of others were read from the figures and tables of the papers named beside them."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from propagon import ocean
from propagon.itu.path_profile import spherical_earth_loss
from propagon.ocean import motion, radio


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


def modes(f, depth, c1, c2, rho, attenuation, zs, zr, far):
    """Loss from the exact modes of water with one speed over a liquid ground: coherent, and with the powers of the modes added."""
    k1, k2 = 2 * np.pi * f / c1, 2 * np.pi * f / c2 * (1 - 1j * attenuation / 54.575)

    def fn(k):
        g, b = np.sqrt(k1 ** 2 - k ** 2 + 0j), np.sqrt(k ** 2 - k2 ** 2 + 0j)
        return np.sin(g * depth) * b / rho + g * np.cos(g * depth)
    k = np.linspace(k1 * 0.999999, k2.real * 1.000001, 100001)
    v = fn(k).real
    k = k[np.nonzero(v[1:] * v[:-1] < 0)[0]] + 0j
    for _ in range(30):
        h = 1e-7 * k1
        k = k - fn(k) / ((fn(k + h) - fn(k - h)) / (2 * h))
    g, b = np.sqrt(k1 ** 2 - k ** 2), np.sqrt(k ** 2 - k2 ** 2)
    norm = depth / 2 - np.sin(2 * g * depth) / (4 * g) + np.sin(g * depth) ** 2 / (2 * b * rho)
    p = np.exp(-1j * np.outer(far, k)) * np.sin(g * zs) * np.sin(g * zr) / norm * np.sqrt(2 * np.pi / k) / np.sqrt(far)[:, None]
    return -20 * np.log10(np.abs(p.sum(1))), -10 * np.log10((np.abs(p) ** 2).sum(1))


def sound():
    print("SOUND\nwater 100 m deep with one speed over a liquid ground, against its exact modes (source at 30 m, receiver at 60 m):")
    out = {"modes_db": {}, "surface": {}, "kbit_per_s": {}, "text_right": {}}
    sea, far = ocean.Sea(1500.0, 100, ocean.Seabed(1.5, 1.1, 0.5)), np.arange(1000.0, 5001, 25)
    for f in (50.0, 100.0, 300.0):
        true = modes(f, 100, 1500, 1650, 1.5, 0.5, 30, 60, far)[0]
        mine = ocean.LowFrequency(sea, f, 30.0).loss_db(far, [60.0])[0]
        out["modes_db"][f"{f:.0f} Hz"] = np.median(np.abs(mine - true))
        print(f"   wave solution, {f:3.0f} Hz: half of the points within {np.median(np.abs(mine - true)):.2f} dB")
    some = far[::8]
    true, power = modes(500.0, 100, 1500, 1650, 1.5, 0.5, 30, 60, some)
    rays = np.array([sea.paths(30, 60, d).loss_db(500.0, coherent=True) for d in some]) - sea.columns[0].absorption(500.0, 50) * some / 1e3
    out |= {"rays_db": np.median(np.abs(rays - true)), "map_db": rms(sea.loss_map(30, some, [60.0], 500.0)[0] - power)}
    print(f"   rays, 500 Hz: half of the points within {out['rays_db']:.2f} dB\n   map of the power, 500 Hz: rms {out['map_db']:.2f} dB")
    print("sound from a moving surface, 40 m of water, wind of 5 m/s: mean strength of one reflection against exp(-2 (k s sin g)^2)")
    sea = ocean.Sea(1500.0, 40, wind=5)
    p = sea.paths(20, 15, 500, most=4)
    one = int(np.nonzero(p.tops == 1)[0][0])
    for f in (500.0, 2000.0, 6000.0):
        law = math.exp(-2 * (2 * np.pi * f / 1500 * sea.wave_height / 4 * math.sin(p.top_angles[one, 0])) ** 2)
        seen = np.mean([motion._factors(p, np.array([f]), np.arange(0, 60, 1.0), motion._waves(sea, s), 0)[:, one, 0].mean() for s in range(4)])
        out["surface"][f"{f:.0f} Hz"] = abs(seen)
        print(f"   {f / 1e3:3.1f} kHz: {abs(seen):.3f}, law {law:.3f}")
    print("data rate from the power, against the fit of Lucani, Stojanovic and Medard (arXiv:0801.0426), their dB read as over 1 kHz:")

    class Deep:
        class sea:
            wind = 0

        def __init__(self, km):
            self.km = km

        def loss_db(self, f, coherent=False):
            return 15 * np.log10(self.km * 1e3) + self.km * ocean.thorp(f)
    for km in (1, 3, 10):
        rate = []
        for c in 10 * np.log10([0.5, 1, 2]):
            level = 72.043 + 1.0117 * c + 0.01166 * c ** 2 + (2.4656 + 0.02873 * c - 0.00432 * c ** 2) * 10 * math.log10(km)
            rate.append(ocean.SoundLink(Deep(km), 10 ** ((level + 30 - 170.8) / 10), wind=0).capacity((10, 200e3), 1500)["rate"] / 1e3)
        out["kbit_per_s"][f"{km} km"] = rate
        print(f"   {km:2d} km: {rate[0]:.2f}, {rate[1]:.2f}, {rate[2]:.2f} kbit/s where they have 0.50, 1.00, 2.00")
    print("text over 500 m through a moving sea with noise (wind 5 m/s, ship at 2 m/s):")
    modem, text = ocean.HoppingModem(), b"All well."
    y = ocean.Sea(1500.0, 40, wind=5).paths(20, 15, 500, most=16).play(modem.send(text), modem.rate, source_velocity=(2.0, 0.0))
    noise = ocean.noise_samples(len(y), modem.rate, 5, 0.5, seed=7)
    for power in (1.0, 1e-3, 1e-4, 1e-5):
        got = modem.receive(y * 10 ** (ocean.source_level(power) / 20) * math.sqrt(2) + noise, len(text), stretch=2 / 1500)
        out["text_right"][f"{power * 1e3:g} mW"] = got == text
        print(f"   {power * 1e3:7.2f} mW: {got!r}")
    return out


# Li, Leeson and Li, Applied Optics 57, 4815 (2018), doi:10.1364/AO.57.004815: C1 t^a / (t + C2)^b exp(-a v t), t in ns, their fits of a photon
# simulation in harbour water (receiver of 40 cm) for 20, 40 and 180 degrees of view
HARBOUR = {5.47: ((5.244e-8, 5.015e-2, -3.681e-2, 3.019), (7.937e-7, 2.957e-2, -3.595e-2, 1.793), (1.390e-6, 2.331e-2, -1.966e-2, 1.564)),
           10.93: ((1.677e-6, .2730, .6577, 3.169), (1.320e-5, .6657, .4871, 3.216), (9.072e-6, .4374, .4798, 2.005)),
           16.40: ((2.168e-6, .6994, 1.569, 3.793), (3.207e-5, 1.463, 1.514, 4.211), (2.236e-5, 1.818, 1.255, 3.039))}


def light():
    print("LIGHT\nharbour water, share of the light and median delay for 20, 40 and 180 degrees of view, against Li, Leeson and Li (2018):")
    link = ocean.LightLink(ocean.Water(0.366, 1.829), tuple(HARBOUR), photons=1000000)
    t, out = np.geomspace(1e-5, 200, 40001), {}
    for d, fits in HARBOUR.items():
        theirs, mine = [], []
        for view, (c1, c2, a, b) in zip((20, 40, 180), fits):
            h = c1 * t ** a / (t + c2) ** b * np.exp(-0.366 * 0.2237 * t)
            area = np.concatenate([[0], np.cumsum((h[1:] + h[:-1]) / 2 * np.diff(t))])
            theirs.append((area[-1], np.interp(area[-1] / 2, area, t)))
            w, late, _ = link._seen(d, 0.4, view, 0.0)
            order = np.argsort(late)
            mine.append((w.sum(), np.interp(w.sum() / 2, np.cumsum(w[order]), late[order] * 1e9)))
        share = [(m[0] / mine[0][0], v[0] / theirs[0][0]) for m, v in zip(mine, theirs)]
        out[f"{d} m"] = {"share": [a for a, _ in share], "delay_ns": [m[1] for m in mine]}
        print(f"   {d:5.2f} m: shares " + ", ".join(f"{a:.2f} ({b:.2f})" for a, b in share) + "; delays in ns " +
              ", ".join(f"{m[1]:.2f} ({v[1]:.2f})" for m, v in zip(mine, theirs)))
    return out


# Loops with 10 turns and 22 cm radius, 3 cm above the seabed off Gran Canaria in 4 m of water, arXiv:1604.03694, figures 8 and 9:
# distance in m: (kHz, measured dB, simulated by the authors)
LOOPS = {2: ((20, -76.2, -74.7), (50, -68.9, -67.7), (100, -67.6, -66.3), (200, -72.6, -70.7), (300, -78.6, -76.1), (500, -90.0, -85.3)),
         3: ((20, -83.7, -84.7), (50, -78.0, -79.3), (100, -78.4, -80.4), (200, -86.2, -88.7), (300, -94.3, -96.8), (500, -108.9, -109.6)),
         4: ((20, -90.4, -92.5), (50, -87.9, -89.2), (80, -89.3, -91.0), (100, -91.0, -93.0), (200, -102.2, -104.8), (300, -112.7, -114.6)),
         5: ((20, -103.2, -99.3), (50, -97.5, -98.3), (80, -100.3, -101.8), (100, -102.4, -104.8), (200, -115.6, -118.7))}
# 18.2 kHz over the sea by day from the US Navy's program LWPC, arXiv:1503.05789, figure 2.21: km and dB over 1 uV/m
LWPC = ((250, 86.4), (450, 83.2), (550, 68.5), (650, 74.9), (850, 78.4), (1050, 80.8), (1250, 79.1), (1450, 76.0), (1650, 71.3), (1850, 70.9))


def under_water():
    print("RADIO UNDER WATER\nflat coil on a conductor of 4 S/m, over its closed form (Ward and Hohmann 1988, 4.56):", end=" ")
    sea, out = ocean.RadioSea(None, conductivity=4.0, permittivity=1.0), {"coil": []}
    for f, r in ((1e3, 5.0), (1e4, 5.0), (1e4, 30.0), (1e5, 20.0)):
        k = np.sqrt(-1j * 2 * np.pi * f * radio.MU0 * 4.0)
        q = (k if k.imag < 0 else -k) * r
        true = (9 - (9 + 9j * q - 4 * q ** 2 - 1j * q ** 3) * np.exp(-1j * q)) * r ** 2 / (2 * np.pi * q ** 2 * r ** 5)
        out["coil"].append(abs(sea.field(f, (0, 0, -1e-4), (r, 0, -1e-4), magnetic=(0, 0, 1))[1][2] / true))
        print(f"{out['coil'][-1]:.5f}", end=" ")
    print("\nloops on the seabed off Gran Canaria, arXiv:1604.03694:")
    sea, loop = ocean.RadioSea(depth=4, conductivity=4.5, permittivity=81, seabed=(1.0, 3.5)), ocean.Loop(radius=0.22, turns=10)
    measured, simulated = [], []
    for d, rows in LOOPS.items():
        for khz, m, s in rows:
            mine = sea.transfer_db(khz * 1e3, loop, loop, (0, 0, 3.97), (d, 0, 3.97))
            measured.append(mine - m)
            simulated.append(mine - s)
    out |= {"measured_db": rms(measured), "simulated_db": rms(simulated)}
    print(f"   2 to 5 m, 20 to 500 kHz: rms {rms(measured):.1f} dB from their measurements, {rms(simulated):.2f} dB from their simulation")
    km, theirs = np.array(LWPC).T
    mine = 20 * np.log10(ocean.long_wave(18.2e3, km * 1e3, 1000.0) * 1e6)
    level = np.median(theirs - mine)
    print(f"very low frequency by day over the sea, against the US Navy's LWPC, arXiv:1503.05789, for {10 ** (level / 10):.0f} kW: "
          f"rms {rms(mine + level - theirs):.1f} dB")
    heard = ocean.listen_below(ocean.long_wave(18.2e3, 5e6, 500e3), 18.2e3, np.array([0, 10, 12, 15, 17.0]))
    print("   signal over noise 5,000 km from a station of 500 kW, wire of 100 m, 200 Hz: " +
          ", ".join(f"{v:.0f} dB at {z} m" for v, z in zip(heard, (0, 10, 12, 15, 17))))
    print("40 to 300 Hz, against measurements of the US Navy, Bannister, IEEE J. Oceanic Eng. 9, 179 (1984):")
    far, ratio = np.array([4e6, 8e6]), []
    for night, seen in ((False, (1.03, 1.46, 3.24)), (True, (0.80, 0.95, 1.70))):                      # figures 1 and 3, read by eye
        loss = [-np.diff(20 * np.log10(ocean.deep_wave(f, far, night=night) * np.sqrt(np.sin(far / 6.371e6))))[0] / 4 for f in (45, 75, 156)]
        ratio += [a / b for a, b in zip(loss, seen)]
        print(f"   {'night' if night else 'day'}, dB per 1,000 km at 45, 75 and 156 Hz: " + ", ".join(f"{a:.2f} (measured {b:.2f})" for a, b in zip(loss, seen)))
    field = 20 * np.log10(ocean.deep_wave(76, np.array([1.6e6, 4.5e6, 11.5e6]), night=True) / 376.73)
    seen = np.array([-145.6, -153.2, -160.0])                                                           # figure 6, means of a month
    print("   field of the station in Wisconsin by night, dB over 1 A/m at 1,600, 4,500 and 11,500 km: " +
          ", ".join(f"{a:.1f} (measured {b:.1f})" for a, b in zip(field, seen)) + f", rms {rms(field - seen):.1f} dB")
    deep = ocean.listen_below(ocean.deep_wave(76, 5e6), 76, np.array([0, 100, 150, 200.0]), bandwidth=1, length=300)
    print("   signal over noise in 1 Hz, 5,000 km from it by day, wire of 300 m: " + ", ".join(f"{v:.0f} dB at {z} m" for v, z in zip(deep, (0, 100, 150, 200))))
    return out | {"long_waves_db": rms(mine + level - theirs), "listen_db": heard.tolist(), "deep_loss_ratio": ratio, "deep_field_db": rms(field - seen),
                  "deep_listen_db": deep.tolist()}


# Yellow Sea, 5.8 GHz, 25 m on land to 4 m on a ship, arXiv:2507.15969, figure 5: means of the loss over that of free space between these distances in km
YELLOW = {"day 1": (7.7, 0.75, (2, 3, 5, 8, 12, 16, 20, 24, 28), (0.9, 6.5, -4.4, -3.9, -3.5, -1.5, 2.4, 6.6)),
          "day 2": (5.6, 0.6, (2, 3, 5, 8, 12, 16, 20, 24, 28, 35), (1.4, 10.8, 2.7, 6.6, 8.0, 12.3, 15.2, 18.2, 25.8))}


def over_water():
    out = {"round_earth_db": {}, "yellow_sea": {}}
    print("RADIO OVER THE SEA\nround Earth, calm water, 25 m to 10 m: loss over free space in dB, against Recommendation ITU-R P.526")
    for f in (1e9, 5.8e9, 10e9):
        s, d = ocean.SeaRadio(f, 25, wind=0, wave_height=0), np.array([30e3, 40e3, 50e3, 70e3])
        mine = -20 * np.log10(np.abs(s.factor(d, 10.0)[:, 0]))
        out["round_earth_db"][f"{f / 1e9:g} GHz"] = mine.tolist()
        itu = [spherical_earth_loss(x / 1e3, 25, 10, f / 1e9, s.air.radius / 1e3, 1.0, "V") for x in d]
        print(f"   {f / 1e9:4.1f} GHz: " + ", ".join(f"{a:.1f} ({b:.1f}) at {x / 1e3:.0f} km" for a, b, x in zip(mine, itu, d)))
    print("a ship in the Yellow Sea, arXiv:2507.15969, nothing tuned, means between their distances:")
    for day, (wind, waves, edges, theirs) in YELLOW.items():
        s, error = ocean.SeaRadio(5.8e9, 25, wind=wind, wave_height=waves, temperature=3, salinity=30), []
        for a, b, m in zip(edges[:-1], edges[1:], theirs):
            d = np.linspace(a, b, 21)[1::2] * 1e3
            error.append(float(np.mean(s.loss_db(d, 4.0) - 20 * np.log10(4 * np.pi * d * 5.8e9 / 299792458.0))) - m)
        out["yellow_sea"][day] = {"rms_db": rms(error), "error_db": error}
        print(f"   {day}: rms {rms(error):.1f} dB, mean {np.mean(error):+.1f} dB; one by one " + ", ".join(f"{e:+.0f}" for e in error))
    return out


CHECKS = {"sound": sound, "light": light, "radio": under_water, "sea": over_water}
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="*", help=", ".join(CHECKS))
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    for name in a.part or CHECKS:
        t = time.time()
        got = CHECKS[name]()
        print(f"   ({time.time() - t:.0f} s)\n", flush=True)
        if a.json:
            old = json.loads(a.json.read_text(encoding="utf-8")) if a.json.exists() else {}
            got = json.loads(json.dumps(got, default=float), parse_float=lambda v: float(f"{float(v):.5g}"))
            a.json.write_text(json.dumps(old | {name: got}, indent=1) + "\n", encoding="utf-8")
