"""Links from Mars and the Moon against real missions and radio telescopes.

    python tools/check_missions.py links      # JPL's own link tables: MarCO, Mars Global Surveyor, Mars Odyssey, LRO
    python tools/check_missions.py noise      # the Moon and the Sun in the 34 m dish DSS-13, which JPL measured
    python tools/check_missions.py heat       # the Moon as radio telescopes see it
    python tools/check_missions.py weather    # what the air over NASA's stations takes, measured there with radiometers
    python tools/check_missions.py relays     # the data that Phoenix sent through an orbiter, and what JPL expected for Curiosity
    python tools/check_missions.py clocks     # clocks of GPS, and on and around Mars and the Moon as two studies give them
    python tools/check_missions.py rock       # the magnetic field where InSight and Zhurong landed
    python tools/check_missions.py flicker    # the theory of flicker in the ionosphere of Mars against waves sent through random screens
    python tools/check_missions.py navigation # GPS and Galileo on the Moon, as NASA's receiver LuGRE heard them in March 2025
    python tools/check_missions.py conjunction # telemetry of the spacecraft NEAR near the Sun in 1997, and where our rates are only an upper limit
    python tools/check_missions.py landing    # when the hot gas around seven landers stopped their radio on the way down to Mars
    python tools/check_missions.py laser      # the laser of NASA's spacecraft Psyche, JPL's design study for Mars, and the light of the sky
    python tools/check_missions.py lunanet    # satellites in view and accuracy with a navigation system of the Moon, against three studies
    python tools/check_missions.py farside    # how the Moon shields its far side from the waves of the Earth, against simulations and the exact ball

Each prints a table and, with ``--json FILE``, updates its entry in the file (``docs/mars-moon-missions.json``). The numbers of the missions are typed in
from the public reports that each row names; only single values are used, not their tables. All of it runs in about 40 seconds, without downloads.

What this can and cannot show: the tables of JPL are predictions which their engineers checked in flight, so a good agreement says that the two ways to
calculate agree. The noise and the heat were measured, and the clocks of GPS prove their formula every day. Near the Sun the measurements show a limit of the model.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from propagon import deepspace as ds
from propagon import laser as ls
from propagon import lunanet as net
from propagon import planets as pp
from propagon import spaceweather as sw

DESCANSO = "https://descanso.jpl.nasa.gov/DPSummary/"
IPN = "https://ipnpr.jpl.nasa.gov/progress_report/"


def _seen(body, when, km):
    """The view of that day with the distance that the table uses."""
    return dataclasses.replace(ds.view(body, when), distance=km * 1e3, light_time=km * 1e3 / ds.C)


def _dbm(x):
    return 10 ** (x / 10 - 3)


def links():
    """Received power and signal over noise. Where a table names the noise of its station, ours is told that noise without the air, and adds its own air."""
    out = []

    def row(name, source, what, theirs, ours, unit="dBm"):
        out.append(dict(link=name, what=what, unit=unit, jpl=theirs, propagon=round(float(ours), 2), difference_db=round(float(ours) - theirs, 2), source=source))
        print(f"{name:52s} {what:18s} JPL {theirs:8.2f}  Propagon {ours:8.2f} {unit}")

    marco, at = "MarCO, CubeSat at Mars, November 2018", _seen("mars", "2018-11-26T19:50", 160.1e6)
    for station, noise, level, snr in (("34 m", 18.3, -145.5, 38.2), ("70 m", 11.5, -139.5, 45.2)):
        size, gain = float(station[:2]), {"34 m": 68.3, "70 m": 74.3}[station]
        b = ds.Link(fc=8.414e9, power_w=_dbm(36.6), tx_gain_dbi=29.2, station=(gain, noise, size), losses_db=1.3 + 2.8 + 0.11 + 0.2, elevation=21, weather=0.9).budget(None, at)
        row(f"{marco}, {station}", DESCANSO + "DESCANSO18_MarCO.pdf", "received", level, b["received_dbm"])
        row(f"{marco}, {station}", DESCANSO + "DESCANSO18_MarCO.pdf", "over noise", snr, b["pr_n0_db"], "dB-Hz")
    b = ds.Uplink(fc=7.161e9, rx_gain_dbi=8.9, noise_k=480.9, losses_db=0.1 + 0.31 + 1.4 + 1.6, elevation=21, weather=0.9).budget(None, at)
    row("MarCO, commands from a 34 m station", DESCANSO + "DESCANSO18_MarCO.pdf", "received", -129.0, b["received_dbm"])
    row("MarCO, commands from a 34 m station", DESCANSO + "DESCANSO18_MarCO.pdf", "over noise", 42.8, b["pr_n0_db"], "dB-Hz")
    b = ds.Link("a spacecraft", 8.417e9, _dbm(44.23), 7.10, (68.1, 26.65 + 1.44 - 2.725, 34), 1.37 + 1.13 + 0.10 + 0.18, elevation=9.23).budget(
        "1997-04-10T15:00", _seen("mars", "1997-04-10T15:00", 67.119e6))
    row("Mars Global Surveyor on its way, 1997, 34 m", DESCANSO + "MGS_07Aug01.pdf", "received", -151.10, b["received_dbm"])
    row("Mars Global Surveyor on its way, 1997, 34 m", DESCANSO + "MGS_07Aug01.pdf", "over noise", 31.11, b["pr_n0_db"], "dB-Hz")
    b = ds.Link("a spacecraft", 8.407e9, _dbm(15.96), 0.0, (68.02, 26.65 + 1.67 - 2.725, 34), 0.17, elevation=7.47, weather=0.9).budget(
        "2001-04-07T15:53", _seen("mars", "2001-04-07T15:53", 11024.0))
    row("Mars Odyssey just after launch, 2001, 34 m", DESCANSO + "odyssey_telecom.pdf", "received", -108.43, b["received_dbm"])
    row("Mars Odyssey just after launch, 2001, 34 m", DESCANSO + "odyssey_telecom.pdf", "over noise", 72.71, b["pr_n0_db"], "dB-Hz")
    first = [r["difference_db"] for r in out]
    # Lunar Reconnaissance Orbiter at 25.65 GHz into the 18 m dish at White Sands. The losses of its radio are not published, so only the way from the best case
    # (nearest, average weather, the beam at the edge of the Moon) to the worst (farthest, 95 % weather, middle of a warm Moon) is compared. The dish: a gain
    # over noise of 46 to 47.5 dB/K, that is about 300 K without the Moon.
    for e, best, worst in ((10, 12.65, 8.5), (20, 13.4, 10.15), (30, 13.65, 10.7), (80, 13.9, 11.35)):
        near, far = (ds.Link("moon", 25.65e9, 40, 43.9, (71.6, 300, 18.3), elevation=e, weather=w, place=q).budget(t, _seen("moon", t, km))
                     for w, q, t, km in ((0.5, (0, 88), "2017-05-25T20:00", 352716.0), (0.95, None, "2017-05-13T00:00", 412754.0)))
        row(f"LRO at the Moon, 26 GHz, {e} degrees high", IPN + "42-222/42-222B.pdf", "best - worst case", round(best - worst, 2), near["pr_n0_db"] - far["pr_n0_db"], "dB")
    return dict(rows=out, rms_db=round(float(np.sqrt(np.mean(np.square(first)))), 2), largest_db=max(abs(q) for q in first))


def noise():
    """What the Moon and the Sun add in a 34 m dish: 33 days at the station DSS-13 for the Moon, and an envelope of scans past the quiet Sun."""
    out, phase = [], np.arange(0, 360, 10.0)                                              # 0 new Moon, 180 full Moon
    for ghz, gain, kelvin, limb in ((2.295, 56.8, 135.9, 0.445), (8.42, 68.3, 189.1, 0.395), (32.0, 79.0, 165.7, 0.394)):
        fc = ghz * 1e9
        clear = 10 ** (-float(ds._clear_air_db(fc, 45, "goldstone")) / 10)                 # the values were not corrected for the air
        middle = clear * sw.moon_noise(fc, gain, phase / 15, diameter=34).mean()
        edge = clear * np.mean([sw.moon_noise(fc, gain, phase / 15, (0, q), diameter=34).mean() for q in (-90, 90)])
        out.append(dict(body="Moon", ghz=ghz, measured_k=kelvin, propagon_k=round(float(middle), 1), measured_limb_over_middle=limb,
                        propagon_limb_over_middle=round(float(edge / middle), 3), source=IPN + "42-166/166C.pdf"))
        print(f"Moon, {ghz:6.3f} GHz: measured {kelvin:6.1f} K, Propagon {middle:6.1f} K; edge over middle: measured {limb:.2f}, Propagon {edge / middle:.2f}")
    ratio = {}
    for ghz, gain, near, far in ((8.42, 68.3, (5000, 6.6), (100, 1.4)), (32.0, 79.0, (1400, 5.1), (86, 1.4))):
        r = []
        for q in (0.35, 0.5, 0.75, 1, 1.5, 2, 3):
            c, k = near if q <= 0.75 else far
            r.append(10 * np.log10(sw.sun_noise(ghz * 1e9, gain, q, diameter=34) / (c * np.exp(-k * q))))
        ratio[f"{ghz:g} GHz"] = dict(rms_db=round(float(np.sqrt(np.mean(np.square(r)))), 2), largest_db=round(float(max(r, key=abs)), 2))
        print(f"Sun, 0.35 to 3 degrees beside the beam, {ghz:g} GHz: rms {ratio[f'{ghz:g} GHz']['rms_db']} dB, largest {ratio[f'{ghz:g} GHz']['largest_db']} dB")
    return dict(moon=out, sun=dict(ratio, source="DSN handbook 810-005, module 105, eqs. 10 and 11"))


def heat():
    """The whole disc of the Moon over a month, as radio telescopes measured it and as the layers of its ground give it."""
    r, turn = np.sqrt((np.arange(20) + 0.5) / 20)[:, None], (np.arange(40) + 0.5) / 40 * 2 * np.pi
    x, y = r * np.cos(turn), r * np.sin(turn)
    lat, out = np.arcsin(y), []
    lon, up = np.degrees(np.arcsin(np.clip(x / np.cos(lat), -1, 1))), 90 - np.degrees(np.arcsin(r)) * np.ones(40)
    krotikov, zhang = "Krotikov and Pelyushenko 1987, in Table 2 of arXiv:1312.5956", "Zhang et al. 2012, in arXiv:1312.5956"
    for ghz, kelvin, source in ((100, 210, krotikov), (75, 211, krotikov), (37, 214, krotikov), (19, 215, krotikov), (9.4, 217, krotikov), (3.1, 221, krotikov),
                                (1.5, 224, krotikov), (1.4, 233, zhang), (1.0, 226, krotikov)):
        ours = float(np.mean([pp.moon_brightness(ghz * 1e9, np.degrees(lat), h + lon / 15, up).mean() for h in range(0, 24, 2)]))
        out.append(dict(ghz=ghz, measured_k=kelvin, propagon_k=round(ours, 1), source=source))
        print(f"Moon, {ghz:5.1f} GHz: measured {kelvin} K, Propagon {ours:5.1f} K")
    return dict(moon=out, largest_percent=round(max(100 * abs(q["propagon_k"] / q["measured_k"] - 1) for q in out), 1))


def weather():
    """Loss of the air straight up over NASA's three stations that is not passed in 50, 90, 95 and 99 % of the time."""
    out = []
    for site, ghz, elevation, row in (("goldstone", 8.4, 90, (0.040, 0.045, 0.048, 0.070)), ("madrid", 8.4, 90, (0.045, 0.058, 0.075, 0.132)),
                                      ("canberra", 8.4, 90, (0.047, 0.057, 0.069, 0.132)), ("goldstone", 26, 90, (0.150, 0.232, 0.284, 0.623)),
                                      ("madrid", 26, 90, (0.186, 0.385, 0.616, 1.132)), ("canberra", 26, 90, (0.212, 0.387, 0.548, 1.213)),
                                      ("goldstone", 32, 90, (0.171, 0.239, 0.281, 0.602)), ("madrid", 32, 90, (0.221, 0.407, 0.657, 1.478)),
                                      ("canberra", 32, 90, (0.238, 0.384, 0.555, 1.471))):
        ours = [round(float(ds._clear_air_db(ghz * 1e9, elevation, site) + ds.weather_loss_db(ghz * 1e9, p, site) / np.sin(np.radians(elevation))), 3)
                for p in (0.5, 0.9, 0.95, 0.99)]
        out.append(dict(site=site, ghz=ghz, elevation=elevation, measured_db=list(row), propagon_db=ours))
        print(f"{site:10s} {ghz:4.1f} GHz, {elevation} degrees: measured {row}, Propagon {tuple(ours)} dB")
    return dict(rows=out, source="https://deepspace.jpl.nasa.gov/dsndocs/810-005/105/105E.pdf")


def relays():
    """Data that landers sent through relay satellites, against passes over the same place with the radio of the orbiter."""
    mro, gale = ds.mars_orbiters("Mars Reconnaissance Orbiter"), ds.places("mars")["gale"]
    phoenix = ds.RelayLink(power_w=10 ** 1.2, radio={128e3: ds.ELECTRA[128000]}).per_day(mro, 68.22, 234.25, days=40)       # 42 dBm EIRP, 128 kbit/s
    rover = ds.RelayLink(power_w=8.5, tx_gain_dbi=3, losses_db=0.5, radio=ds.ELECTRA).per_day(mro, gale["lat"], gale["lon"], skyline=gale["skyline"], days=34)
    out = dict(phoenix=dict(actual_mbit_per_pass=58.9, propagon_mbit_per_pass=round(phoenix["per_pass"] / 1e6, 1), source=DESCANSO + "PhxArticle_--RC101013DocX_COMPRESSED_AcronFixBU.pdf",
                            note="actual: 6.84 Mbit or 13.13 % above the prediction for a mask of 15 degrees; the passes were chosen, at most two a day"),
               curiosity=dict(expected_mbit_per_pass=[30, 600], propagon_mbit_per_pass=[round(rover["per_pass"] / 1e6), round(rover["best_pass"] / 1e6)],
                              expected_mbit_per_day=[100, 1150], propagon_mbit_per_day=round(rover["volume"] / 1e6), source=DESCANSO + "Descanso14_MSL_Telecom.pdf",
                              note="Propagon: mean and best pass, antennas of 3 and 0 dBi"))
    for k, v in out.items():
        print(k, {a: b for a, b in v.items() if a not in ("source", "note")})
    return out


def clocks():
    """Microseconds a day that a clock gains."""
    out, up = [], 3396.19e3 - pp.MARS.radius
    nist, jpl = "Ashby and Patla, arXiv:2507.21388", "Turyshev, arXiv:2606.13726"
    t = [f"{y}-{m:02d}-01" for y in range(2000, 2079) for m in range(1, 13)]                  # 42 years of Mars
    for what, source, theirs, ours in (
            ("GPS satellite against the ground of the Earth", "4.4647e-10, built into the clocks of all GPS satellites", 4.4647e-10 * 86400e6,
             ds.clock_rate("earth", "2026-01-01", orbit=26561.75e3 - pp.EARTH.radius)),
            ("Moon against the Earth, mean", nist, 56.05, ds.clock_gain("moon", "2000-01-01", "2019-01-01") / 6940),
            ("Mars against the Earth, mean, round orbits", nist + ", eq. 12", 488.08, np.mean(ds.clock_rate("mars", t))),
            ("Mars against the Earth, mean, round orbits", jpl + ", eq. 46", 487.9, np.mean(ds.clock_rate("mars", t))),
            ("Mars against the Earth, middle of highest and lowest", nist + ", printed as the mean", 477.60,
             (np.max(ds.clock_rate("mars", t)) + np.min(ds.clock_rate("mars", t))) / 2),
            ("300 km over Mars against its ground", jpl, -4.56, ds.clock_rate("mars", "2027-01-01", "mars", 300e3 + up)),
            ("300 to 17,000 km over Mars against its ground", jpl, 7.02, ds.clock_rate("mars", "2027-01-01", "mars", (300e3 + up, 17000e3 + up))),
            ("stationary over Mars against its ground", jpl, 9.13, ds.clock_rate("mars", "2027-01-01", "mars", 17031.5e3 + up))):
        out.append(dict(clock=what, published_us_per_day=round(theirs, 3), propagon_us_per_day=round(float(ours), 3), source=source))
        print(f"{what:55s} published {theirs:8.2f}  Propagon {ours:8.2f}")
    return dict(rows=out)


def rock():
    """The field of magnetic rock at two landing sites: what the same model gave in the papers of the missions, and what the landers measured."""
    out = []
    paper = "Du et al., Nature Astronomy 7, 2023, doi 10.1038/s41550-023-02008-7"
    for site, lat, lon, model, measured in (("InSight", 4.502, 135.623, 300, "about 2000"), ("Zhurong", 25.066, 109.925, 81, "10 to 30")):
        ground = 3393.5e3 - (3396.19e3 - 19.99e3 * np.sin(np.radians(lat)) ** 2)                # the reference sphere of the model
        ours = 1e9 * float(np.linalg.norm(pp.mars_field(lat, lon, ground)))
        out.append(dict(site=site, model_in_paper_nt=model, propagon_nt=round(ours, 1), measured_nt=measured, source=paper))
        print(f"{site}: model in the paper about {model} nT, Propagon {ours:.0f} nT, measured {measured} nT")
    b = 1e9 * np.linalg.norm(pp.mars_field(np.arange(-89, 90, 2.0)[:, None], np.arange(0, 360, 2.0), 150e3), axis=-1)
    print(f"150 km high: at most {b.max():.0f} nT, in the middle {np.median(b):.0f} nT")
    return dict(sites=out, largest_nt_at_150_km=round(float(b.max())), note="the map shows nothing smaller than about 160 km: at the ground it can be far off")


def flicker():
    """Scintillation index of a wave through one layer: the theory in ``Ionosphere.flicker`` and waves sent through random screens."""
    n, out, rng = 1024, [], np.random.default_rng(1)
    thick, clouds, far, density = 30e3, 20e3, 88e3, 1.5e11
    h = np.arange(0.0, 300e3 + 1, 250.0)
    layer = sw.Ionosphere(h, np.where(np.abs(h - far) < thick / 2, density, 0.0), np.zeros(len(h)), 1e13)
    for mhz, spread, slope, dx in ((400, 0.25, 2.0, 50.0), (150, 0.25, 2.0, 60.0), (100, 0.1, 1.5, 60.0), (100, 0.25, 3.0, 60.0), (50, 0.1, 2.0, 80.0), (50, 0.3, 2.0, 50.0)):
        lam, big = ds.C / (mhz * 1e6), 2 * np.pi / clouds
        k = 2 * np.pi * np.fft.fftfreq(n, dx)
        k2 = k[:, None] ** 2 + k ** 2
        shape = (big ** 2 + k2) ** (-slope / 2 - 1)
        r = np.linspace(0, 400 * big, 400001)                                                  # share of the clouds that has no change along the way
        whole = np.sum(4 * np.pi * r ** 2 * (big ** 2 + r ** 2) ** (-slope / 2 - 1)) * (r[1] - r[0]) + 4 * np.pi * r[-1] ** (1 - slope) / (slope - 1)
        size = 2 * np.pi * (sw._RE * lam) ** 2 * thick * (spread * density) ** 2 * shape / whole
        lens, first, second = np.exp(-1j * k2 * far * lam / (4 * np.pi)), [], []
        for _ in range(8):
            q = np.fft.ifft2((rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * np.sqrt(size) * (2 * np.pi / (n * dx))) * n * n
            for phase in (q.real, q.imag):
                power = np.abs(np.fft.ifft2(np.fft.fft2(np.exp(1j * phase)) * lens)) ** 2
                first.append(power.mean()), second.append(np.mean(power ** 2))
        wave = float(np.sqrt(np.mean(second) / np.mean(first) ** 2 - 1))
        ours = layer.flicker(mhz * 1e6, 90, spread, clouds, slope, satellite=1e12)
        out.append(dict(mhz=mhz, spread=spread, slope=slope, simulated=round(wave, 3), propagon=round(ours, 3)))
        print(f"{mhz} MHz, spread {spread}, slope {slope}: simulated {wave:.3f}, Propagon {ours:.3f}")
    return dict(rows=out, note="a layer 30 km thick with 1.5e11 electrons per m3, clouds up to 20 km, 88 km from the receiver; above 0.5 the theory is only a guide")


def navigation():
    """GPS and Galileo on the Moon: level against the angle off the satellite, and how many are heard, on the days of LuGRE that had no part in the fit of the beams."""
    lander, gain, loss = (18.5623, 61.8103), (15.35, 14.9, 15.35, 14.9), (5.2, -0.6, 4.1, 3.3)          # losses: from the first two days
    source = "own evaluation of the LuGRE data, doi 10.5281/zenodo.16411687 (CC BY 4.0)"
    # C/N0 plus the spreading loss in dB-Hz, medians over 1 degree of satellites that move out of the beam, 14 to 16 March 2025
    heard = {"L1": (14.5, (241.7, 240.9, 241.2, 239.6, 238.0, 236.1, 233.8)),
             "L5": (14.5, (241.8, 242.7, 243.5, 243.0, 242.2, 241.6, 240.8, 239.9, 238.7, 237.7, 236.4, 235.1, 233.4, 231.9, 229.7)),
             "E1": (13.5, (242.1, 240.9, 238.9, 237.5, 237.4, 234.6, 232.4)),
             "E5a": (13.5, (242.0, 241.5, 240.5, 239.9, 239.3, 238.1, 236.9, 235.5, 233.9, 232.2, 230.3))}
    beams, runs = [], []
    for k, (name, (start, level)) in enumerate(heard.items()):
        system, _, peak, bend, power = ds.SIGNALS[name]
        off, edge = start + np.arange(len(level)), np.degrees(np.arcsin(6371e3 * np.cos(np.radians(5)) / (26560e3 if system == "GPS" else 29600e3)))
        ours = power - bend * ((off - peak) ** 2 - (edge - peak) ** 2) + gain[k] - loss[k] - 10 * np.log10(290 * 1.380649e-23)
        d = np.array(level) - ours
        beams.append(dict(signal=name, angles_deg=[float(off[0]), float(off[-1])], level_db=round(float(d.mean()), 2), shape_rms_db=round(float(d.std()), 2)))
        print(f"{name:3s} {off[0]:.1f} to {off[-1]:.1f} degrees: later days {d.mean():+.1f} dB, shape within {d.std():.2f} dB rms (largest {np.abs(d - d.mean()).max():.1f})")
    ours_all, theirs_all, minutes = 0, 0, 0
    for start, end, mean, shares in (("2025-03-14T13:51", "2025-03-15T12:44", 1.645, (0.875, 0.509, 0.226, 0.033)), ("2025-03-15T13:22", "2025-03-16T15:04", 1.535, (0.856, 0.489, 0.156, 0.033)),
                                     ("2025-03-16T15:18", "2025-03-16T17:58", 2.100, (1.0, 0.782, 0.277, 0.040)), ("2025-03-16T20:22", "2025-03-16T21:58", 2.619, (1.0, 0.814, 0.515, 0.289)),
                                     ("2025-03-16T22:17", "2025-03-16T22:50", 2.924, (1.0, 0.894, 0.818, 0.212))):
        t = np.arange(np.datetime64(start), np.datetime64(end), np.timedelta64(1, "m"))
        q = ds.navigation(*lander, t, gain_dbi=gain, loss_db=loss)
        ours, theirs = np.r_[q["satellites"].mean(), q["share"][:4]], np.array([mean, *shares])
        ours_all, theirs_all, minutes = ours_all + len(t) * ours, theirs_all + len(t) * theirs, minutes + len(t)
        runs.append(dict(start=start, end=end, followed=mean, propagon=round(float(ours[0]), 2)))
        print(f"{start} to {end}: LuGRE followed {mean:.2f} satellites, Propagon expects {ours[0]:.2f}")
    ours_all, theirs_all = ours_all / minutes, theirs_all / minutes
    print(f"all: followed {theirs_all[0]:.2f}, expected {ours_all[0]:.2f}; at least 1, 2, 3, 4 at a time: followed {theirs_all[1:].round(2)}, expected {ours_all[1:].round(2)}")
    # four satellites, each with both signals: the receiver counts eight distances
    fleet = ds.navigation_satellites()
    used = [next(i for i, n in enumerate(fleet.names) if n.startswith(s)) for s in ("GPS 18", "GPS 25", "Galileo A5", "Galileo B2")]
    q = ds.navigation(*lander, "2025-03-03T06:52:02", satellites=fleet.subset(used), limit=-300)
    pdop = float(np.sqrt((q["dilution_along"] ** 2 + 2 * q["dilution_across"] ** 2) / 2))
    print(f"dilution of the position on 3 March, 06:52: written by the receiver 8529, Propagon {pdop:.0f}")
    return dict(beams=beams, runs=runs, all=dict(followed=[round(float(v), 3) for v in theirs_all], propagon=[round(float(v), 3) for v in ours_all]),
                dilution=dict(receiver=8529, propagon=round(pdop)), source=source,
                note="mean number of satellites, then the share of the time with at least 1, 2, 3 and 4; beams and losses fitted to 3 and 4 March 2025, tested on 14 to 16 March")


# Frames lost in %, by degrees from the Sun, at 8.4 GHz: read from chart (a) of JPL's research poster R21271p (2021), within about 0.03 degrees and 0.5 %. Its values of NEAR are in `conjunction`
FRAMES = {"Cassini 2001": ((0.75, 98.4), (1.32, 83.4), (1.44, 0.5), (1.82, 18.2), (2.02, 1.0), (2.81, 1.9), (3.52, 2.1), (4.29, 2.7)),
          "Cassini 2003": ((1.09, 92.2), (1.51, 38.2), (1.87, 1.5), (2.3, 23.7), (2.7, 0.5), (2.99, 0.4), (3.11, 1.2), (3.19, 4.2), (3.58, 3.4), (3.72, 2.9), (3.92, 1.5), (3.98, 1.1), (4.27, 0.8),
                           (4.51, 2.7), (4.71, 1.0), (4.82, 1.7)),
          "Cassini 2004": ((0.53, 100.0), (0.95, 87.9), (0.99, 61.1), (1.01, 71.3), (1.02, 78.2), (1.02, 0.2), (1.03, 86.1), (1.29, 84.3), (1.48, 94.5), (1.54, 96.1), (1.56, 27.7), (1.56, 32.4),
                           (1.56, 100.0), (1.58, 97.7), (1.6, 68.9), (1.62, 41.8), (1.65, 87.9), (1.66, 9.2), (1.68, 78.6), (1.69, 1.7), (1.69, 3.2), (1.69, 76.3), (1.73, 51.1), (1.75, 44.2),
                           (1.79, 0.3), (2.02, 43.4), (2.19, 0.0), (2.3, 0.0), (2.4, 8.8), (2.41, 12.2), (2.43, 17.4), (2.44, 2.8), (2.47, 0.0), (2.49, 3.3)),
          "Dawn 2014": ((1.31, 81.4), (1.79, 21.3), (3.5, 0.0), (3.57, 6.5))}


def conjunction():
    """Telemetry near the Sun at 8.4 GHz. NEAR in 1997: the frames that came through against the share that the level alone would let through. Then the frames lost in five conjunctions."""
    out, source = [], IPN + "42-147/147C.pdf"
    # degrees from the Sun, bit/s, dB more than the link needs without fading, share of the frames received
    for angle, rate, margin, got in ((3.4, 1104.0, 6.0, 1.0), (3.0, 1104.0, 6.0, 1.0), (2.3, 1104.0, 6.0, 0.997), (1.3, 39.4, 19.0, 0.54), (1.1, 1104.0, 6.0, 0.03), (1.1, 39.4, 19.0, 0.0)):
        m = float(sw.scintillation(8.44e9, angle))
        lost = np.geomspace(0.001, 0.5, 61)
        need = np.array([sw.fade_margin(m, q, 8920 / rate * sw.spectral_broadening(8.44e9, angle)) for q in lost])
        level = 1 - (float(np.interp(-margin, -need, lost)) if margin < need[0] else 0.001)
        out.append(dict(angle_deg=angle, bit_per_s=rate, margin_db=margin, received=got, index=round(m, 2), level_allows=round(level, 3), proven=m < ds._PROVEN))
        print(f"{angle} degrees, {rate:6.1f} bit/s, {margin:.0f} dB in reserve: {got:.1%} of the frames came through; index {m:.2f}, the level allows at least {level:.1%}; "
              + ("proven" if m < ds._PROVEN else "upper limit only"))
    every = np.array([q for row in FRAMES.values() for q in row] + [(r["angle_deg"], 100 * (1 - r["received"])) for r in out])
    bands = []
    for a, b in ((0.5, 1.35), (1.35, 2.27), (2.27, 2.6), (2.6, 5.0)):
        q = every[(every[:, 0] >= a) & (every[:, 0] < b), 1]
        bands.append(dict(from_deg=a, to_deg=b, values=len(q), lost_percent=dict(lowest=round(q.min(), 1), median=round(float(np.median(q)), 1), highest=round(q.max(), 1)),
                          index=[round(float(sw.scintillation(8.42e9, x)), 2) for x in (a, b)]))
        print(f"{a} to {b} degrees: {len(q)} values, frames lost {q.min():.1f} to {q.max():.1f} %, median {np.median(q):.1f} %; index {bands[-1]['index'][0]} to {bands[-1]['index'][1]}")
    return dict(rows=out, source=source, frames_lost=dict(bands=bands, points=FRAMES, source="https://www.jpl.nasa.gov/site/research/media/posters/2021/R21271p.pdf"),
                note="below an index of 0.27 the level decides. Above it the receivers lost the phase of the carrier, whatever the level, and our rates are an upper limit")


def landing():
    """The radio of seven landers in the air of Mars: when it faded or broke off, in seconds after the entry, and when the gas around them should stop it."""
    out, relay = [], 401.6e6
    for name, fc, seen, lasted, what, source in (
            ("Pathfinder", 8.43e9, (49, 80), 31, "lost", "42-150/150C.pdf"), ("Opportunity", 8.43e9, None, 0, "nothing lost", "42-233/42-233B.pdf"),
            ("Phoenix", relay, (60, 110), 50, "10 to 22 dB weaker, never lost", "42-179/179A.pdf"), ("Curiosity", relay, (30, 95), 65, "lost from 40 to 80 s", "42-197/197A.pdf"),
            ("Curiosity", 8.43e9, None, 0, "nothing lost", "42-197/197A.pdf"), ("Schiaparelli", relay, None, 57, "lost", "42-233/42-233B.pdf"),
            ("InSight", relay, None, 52, "weaker, then lost", "42-233/42-233B.pdf"), ("Perseverance", relay, (48, 110), 62, "lost from about 60 to 90 s", "42-233/42-233B.pdf")):
        way = ds.landing(name)
        ours = {k: None if v is None else [round(x) for x in v] for k, v in way.silence(fc).items()}
        out.append(dict(lander=name, ghz=round(fc / 1e9, 2), measured_s=seen, lasted_s=lasted, signal=what, back_s=ours["back"], side_s=ours["side"],
                        critical_ghz={k: round(way.critical_frequency(k) / 1e9, 1) for k in ("back", "side")}, braking_g=round(float(way.braking.max()), 1), source=IPN + source))
        text = {k: "passes" if v is None else f"{v[0]} to {v[1]} s ({v[1] - v[0]} s)" for k, v in ours.items()}
        print(f"{name:13s} {fc / 1e9:4.1f} GHz  measured {'' if seen is None else f'{seen[0]} to {seen[1]} s, '}{lasted} s, {what};  Propagon: to the back {text['back']}, to the side {text['side']}")
    return dict(rows=out, note="entry data from NASA's Planetary Mission Entry Vehicles Quick Reference Guide 4.1; the formula for the electrons is JPL's, and nothing was fitted to these landings")


def _far(au, sun_angle, phase=30.0):
    """The view of a spacecraft ``au`` times as far away as the Sun, near the orbit of Mars."""
    r = au * ds.AU
    return ds.View(distance=r, light_time=r / ds.C, speed=0.0, sun_angle=sun_angle, far_sun_angle=phase, sun_distance=ds.AU, receiver_to_sun=ds.AU, far_to_sun=1.524 * ds.AU)


def laser():
    """Laser links: the rates that NASA reached with Psyche, JPL's design study of 2010, the limit of the code, the light of the sky and the counts at night."""
    psyche, wollman = [], "https://arxiv.org/abs/2409.02356"
    # distance (Earth to Sun = 1), telescope, format in use: rate, order, slot, code rate; half the power of the laser in this first year
    for au, telescope, rate, m, slot, code in ((0.37, "hale", 267e6, 16, 0.5e-9, 2 / 3), (1.5, "hale", 25e6, 16, 4e-9, 1 / 2), (2.68, "hale", 8.33e6, 16, 8e-9, 1 / 3), (0.13, "octl", 61.25e6, 32, 1e-9, 1 / 2)):
        link = ls.LaserLink("a spacecraft", power_w=2.0, telescope=telescope, elevation=45, margin_db=0.0)
        b = link.budget(None, _far(au, 90))
        left = 10 * np.log10(b["signal"] * 1.25 * m * slot / ls.photons_needed(m, code, b["noise"] * slot)) - link.gap_db
        psyche.append(dict(distance_au=au, telescope=telescope, mbit_s=rate / 1e6, margin_db=round(float(left), 1), counted_per_s=round(b["signal"]), source=wollman))
        print(f"Psyche at {au} au, {telescope:4s}: NASA reached {rate / 1e6:6.2f} Mbit/s; with the losses planned in 2016 our link has {left:+.1f} dB in reserve for it")
    study = []
    for au, rate in ((0.42, 267), (0.48, 200), (0.54, 175), (0.65, 125), (0.73, 100), (0.85, 77), (0.96, 45), (1.2, 30), (1.5, 22), (1.65, 15), (2.0, 10), (2.25, 5), (2.5, 3.7), (2.67, 0.95)):
        angle = max(5.0, float(np.degrees(np.arccos(np.clip((au ** 2 + 1 - 1.524 ** 2) / (2 * au), -1, 1)))))
        link = ls.LaserLink("mars", telescope=(32.70, -109.89, 3200.0, 11.8, 0.0), send_db=5.47, pointing_db=0.0, receive_db=5.27 + 5.71, efficiency=1 / 0.913, dark_counts=2.25e5, saturation=np.inf,
                            fried=(0.154, 0.03), gap_db=0.0, min_sun_angle=3)
        ours = [dataclasses.replace(link, dark=dark, air=air, elevation=up).budget(None, _far(au, angle, min(180 - angle, 40)))["data_rate"] / 1e6 for dark, air, up in ((True, 0.97, 30), (False, 0.93, 50))]
        study.append(dict(distance_au=au, sun_angle_deg=round(angle), jpl_mbit_s=rate, night_mbit_s=round(ours[0], 1), day_mbit_s=round(ours[1], 1)))
        print(f"JPL's study, Mars at {au:4.2f} au, 11.8 m telescope: {rate:6.2f} Mbit/s; Propagon {ours[0]:6.1f} at night, {ours[1]:6.1f} by day")
    b = dataclasses.replace(link, elevation=30, air=0.97, margin_db=4.0).budget(None, _far(0.42, 150))
    table = dict(signal_jpl=1.22e8, signal=round(b["signal"] / 10 ** 0.4, -5), capacity_jpl=2.96e8, capacity=round(ls.ppm_capacity(16, 1.22e8 * 8e-9, 1.21e7 * 0.5e-9) / 8e-9, -5), source=IPN + "42-183/183A.pdf")
    print(f"the same study, table 8: {table['signal_jpl']:.3g} photons a second counted, Propagon {table['signal']:.3g}; limit of the channel {table['capacity_jpl'] / 1e6:.0f} Mbit/s, Propagon {table['capacity'] / 1e6:.0f}")
    limit = []
    for m, signal, noise, bits in ((256, 0.03, 0.9, 0.01103), (64, 0.08, 0.2, 0.0444), (64, 0.13, 0.05, 0.07905)):
        ours = ls.ppm_capacity(m, m * signal / 10 ** 0.475, noise) / m
        limit.append(dict(order=m, signal=signal, noise=noise, jpl=bits, propagon=round(ours, 5)))
        print(f"limit of the channel, {m}-PPM, {signal} and {noise} photons per slot: JPL {bits} bit per slot, Propagon {ours:.5f}")
    sky = [dict(where=f"1550 nm, 5 degrees from the Sun, {90 - up} degrees from straight up, {name}", jpl=want, propagon=round(float(ls.sky_light(5, up, 45, haze=haze)), 1))
           for name, up, haze, want in (("nominal", 50, 0.04, 19), ("worst", 20, 0.08, 85))]
    sky += [dict(where=f"1064 nm, {a} degrees from the Sun, air of 23 km visibility", jpl=want, propagon=round(float(ls.sky_light(a, 90 - abs(57 - a), 33, 1064e-9, 0.05)), 1))
            for a, want in ((5, 80), (10, 50), (20, 27), (40, 10), (60, 5))]
    for r in sky:
        print(f"light of the sky, {r['where']}: JPL {r['jpl']}, Propagon {r['propagon']} W/m2/sr/um")
    night = ls.LaserLink("a spacecraft", telescope="hale", elevation=60, filter_nm=1.8)
    glow = [night.budget(None, _far(1, 90))["sky_noise"] * (50e-6 / ls.field_of_view(5.08, 0.11, 60)) ** 2 + dark for dark in (3.7e3, 22e3)]
    print(f"counts at night at the Hale telescope, filter of 1.8 nm, whole field: measured 10,000 to 50,000 a second, Propagon {glow[0]:.0f} to {glow[1]:.0f}")
    return dict(psyche=psyche, study=study, table=table, limit=limit, sky=sky, night=dict(measured=[10000, 50000], propagon=[round(q, -2) for q in glow], source=wollman),
                sources=[IPN + "42-205/205D.pdf", IPN + "42-183/183A.pdf", IPN + "42-154/154L.pdf"],
                note="a rate that was reached is a lower limit of what the link could carry. The rates of the study are read from its figure 14, the light of the sky at 1064 nm from figure 23 of 42-154L; "
                     "the haze was chosen to meet them. JPL's team reports that Psyche's link carried more than predicted because the losses planned for the sender were careful (Biswas et al., SPIE 12877, 2024)")


def lunanet():
    """Navigation satellites of the Moon: four in view and good geometry (PDOP at most 6) in three studies by others, and the error of a place near the south pole."""
    def places(n, south=False):
        z = -1 + (np.arange(n) + 0.5) / n * (2 if not south else 1 - np.sin(np.radians(70)))
        return np.degrees(np.arcsin(z)), np.degrees(np.pi * (1 + 5 ** 0.5) * (np.arange(n) + 0.5)) % 360

    def shares(c, at, step=300.0):
        d = c.dilution(*at, np.arange(0, c.orbit_period()[0], step))
        return round(100 * float(np.mean(d["satellites"] >= 4)), 1), round(100 * float(np.mean(d["position"] <= 6)), 1)

    whole, south, pole, stanford = [], [], [], "https://arxiv.org/abs/2510.16030"
    # circles of 48 hours, Table 4: planes, satellites, share of the time and of the whole Moon with four in view, and with a PDOP of 6 or less
    for planes, n, four, good in ((2, 8, 38.05, 23.98), (3, 9, 54.89, 31.96), (5, 10, 78.58, 58.74), (3, 12, 93.78, 84.65), (4, 12, 96.91, 27.85), (6, 12, 91.31, 39.39), (4, 16, 99.58, 89.44), (5, 20, 100.0, 91.32)):
        ours = shares(net.frozen_orbits(planes, n // planes, 15478e3, 39.232), places(400))
        whole.append(dict(planes=planes, satellites=n, four_in_view=four, propagon_four=ours[0], pdop_6=good, propagon_pdop_6=ours[1]))
        print(f"whole Moon, {n:2d} satellites on {planes} planes: four in view {four:6.2f} % of the time, Propagon {ours[0]:5.1f}; good geometry {good:5.2f} %, Propagon {ours[1]:5.1f}")
    # long orbits, Figure 3: planes, satellites in each, km, degrees, share of the time with four in view south of 70 degrees
    for planes, each, km, tilt, four in ((2, 3, 6000, 50, 67.47), (2, 3, 10000, 55, 80.36), (2, 3, 16000, 60, 85.73), (2, 4, 6000, 50, 79.41), (2, 4, 10000, 55, 90.66), (3, 3, 6000, 50, 84.56), (3, 3, 10000, 55, 93.51),
                                         (3, 4, 5000, 45, 91.90), (3, 4, 8000, 50, 99.83)):
        c = net.frozen_orbits(planes, each, km * 1e3, tilt)
        even = shares(c, places(150, True))[0]
        c.true_anomaly = net._spread(planes, each)[1] % 360
        ours = shares(c, places(150, True))[0]
        south.append(dict(planes=planes, each=each, km=km, tilt=tilt, four_in_view=four, propagon=ours, propagon_equal_times=even))
        print(f"south of 70 degrees, {planes} x {each} satellites, {km} km, {tilt} degrees: four in view {four:5.2f} % of the time; Propagon {ours:5.1f} with equal angles between them, {even:5.1f} with equal times")
    # one satellite on each plane, 6142 km, eccentricity 0.6, 57.7 degrees, seen from the pole: median GDOP and share of the time below 6 (its Table 1)
    for n, median, below in ((5, 9.6, 21), (6, 21.5, 16), (8, 7.3, 40), (10, 8.9, 45), (12, 5.2, 80), (16, 4.3, 96), (24, 3.4, 100)):
        rows = []
        for planes in (n,) if n % 2 else (n, 2):
            node, mean = net._spread(planes, n // planes)
            d = net._fleet(6142e3, 0.6, 57.7, node, 90.0, mean, [""] * len(node)).dilution(-90, 0, np.arange(0, 43194, 60.0))
            rows.append((round(float(np.median(d["total"][d["satellites"] >= 4])), 1), round(100 * float(np.mean(d["total"] < 6)))))
        pole.append(dict(satellites=n, gdop=median, below_6=below, propagon_gdop=rows[0][0], propagon_below_6=rows[0][1], **{k: q for r in rows[1:] for k, q in zip(("two_planes_gdop", "two_planes_below_6"), r)}))
        print(f"at the pole, {n:2d} satellites on {n:2d} planes: GDOP {median:4.1f}, below 6 in {below:3d} % of the time; Propagon {rows[0][0]:4.1f}, {rows[0][1]:3d} %" + "".join(f"; on two planes {a:4.1f}, {b:3d} %" for a, b in rows[1:]))
    # NASA's five satellites and a rover near the pole, hills of 15 degrees: second round after 18 March 2027, 6 h
    five = net.satellites("LCRNS")
    t = 17.25 * 86400 + np.arange(3600, 7200) * 30.0
    d, v = five.dilution(-89.45, 221.56, t, 15.0), five.ue_perspective(-89.45, 221.56, 0.0, t, 15.0)
    level = 23.0 - 20 * np.log10(4 * np.pi * v["range"][v["visible"]] * 2.2e9 / net.C)
    ok, draw = d["vertical"] < 6, np.random.default_rng(1)
    rover = [dict(what="noise of the receiver", study=0.34, propagon=round(float(np.percentile(np.abs(draw.normal(0, net.distance_noise(level + 204, 1 / 977.5e-9, 0.1, 0.01))), 68)), 2))]
    for name, station, high, flat in (("alone", False, 14.2, 10.6), ("with a station", True, 1.3, 2.8)):
        e = net.position(-89.45, 221.56, t, five, station=station, min_elevation=15)
        up = np.percentile(np.abs(draw.normal(0, e["vertical"][ok], (100, ok.sum()))), 68)
        out = np.percentile(np.hypot(*draw.normal(0, e["horizontal"][ok] / 2 ** 0.5, (2, 100, ok.sum()))), 68)
        rover += [dict(what=f"height, {name}", study=high, propagon=round(float(up), 1)), dict(what=f"horizontal, {name}", study=flat, propagon=round(float(out), 1))]
    for r in rover:
        print(f"rover near the pole, five satellites of NASA, 68 % of the time: {r['what']:28s} {r['study']:5.2f} m in the study, Propagon {r['propagon']:5.2f} m")
    return dict(whole_moon=whole, south=south, pole=pole, rover=rover, sources=[stanford, "https://arxiv.org/abs/2607.06212", "https://arxiv.org/abs/2610.25720"],
                note="all of it is calculation against calculation. The first study says that its satellites start with equal steps of the mean anomaly, which are equal times; its numbers fit equal angles (our reading). With the "
                     "tilt of its frame against the equator, 1,439 values of its Figure 3 meet ours with a typical difference of 0.3 points. The second puts each satellite on a plane of its own; two planes do much better. "
                     "The third also uses the speed of the rover and its wheels, which bridge the gaps between two fixes, and our numbers do not")


def farside():
    """The quiet far side of the Moon: how wide the zone is where the Moon takes 80 dB from the waves of the Earth."""
    from propagon.fullwave.mie import sphere_dipole
    a, away, ground = pp.MOON.radius, 384400e3, 8.82 - 0.297j                                    # ground of the study: solid rock of 3.34 g/cm3

    def exact(fc, height, guess):
        """The same from the exact field around a ball, for a small antenna as far away as the Earth."""
        b = guess + np.linspace(-6, 6, 9)
        at = np.radians(b + np.degrees(np.arccos(a / away)))
        P, S, up = (a + max(height, 1.0)) * np.stack([np.cos(at), np.sin(at), 0 * at], 1), np.array([away, 0.0, 0.0]), np.array([0, 1.0, 0])
        v = P - S
        d = np.linalg.norm(v, axis=1)
        free = np.linalg.norm(up - (v @ up / d ** 2)[:, None] * v, axis=1) / d
        lost = -20 * np.log10(np.linalg.norm(sphere_dipole(a, fc, S, P, up, ground, most=10 ** 6), axis=1) / free)
        return float(np.interp(80, lost, b))

    rows = []
    # Tables 1 and 2. The study simulated up to 100 kHz and extended that to higher frequencies with a power law
    for fc, height, study in ((10e3, 0, 58.7), (100e3, 0, 135.7), (100e3, 50e3, 111.6), (100e3, 100e3, 101.6), (1e6, 0, 162.6), (1e6, 50e3, 136.8), (1e6, 100e3, 126.6), (10e6, 0, 172.1), (10e6, 50e3, 146.0),
                              (10e6, 100e3, 135.6), (100e6, 0, 175.4), (100e6, 50e3, 149.4), (100e6, 100e3, 138.8)):
        edge = float(pp.quiet_from(fc, 80, height, permittivity=ground))
        ball = round(180 - 2 * exact(fc, height, edge), 1) if fc <= 1e6 else None
        rows.append(dict(khz=fc / 1e3, height_km=height / 1e3, study=study, propagon=round(180 - 2 * edge, 1), exact=ball))
        print(f"{fc / 1e3:7.0f} kHz, {height / 1e3:3.0f} km over the ground: {study:5.1f} degrees wide in the study, Propagon {180 - 2 * edge:5.1f}" + (f", exact ball {ball:5.1f}" if ball else ""))
    return dict(rows=rows, largest_difference_deg=round(max(abs(r["study"] - r["propagon"]) for r in rows), 1), source="https://arxiv.org/abs/2003.03468",
                note="calculation against calculation. Three ways: the ITU's formula for smooth ground (P.526-16) in Propagon, the exact series for a ball, and simulations by Bassett et al. up to 100 kHz")


def main():
    parts = {f.__name__: f for f in (links, noise, heat, weather, relays, clocks, rock, flicker, navigation, conjunction, landing, laser, lunanet, farside)}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", nargs="*", default=[], help=", ".join(parts))
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    for name in a.part or parts:
        print(f"\n== {name}: {(parts[name].__doc__ or '').strip().splitlines()[0]}")
        r = parts[name]()
        if a.json:
            old = json.loads(a.json.read_text(encoding="utf-8")) if a.json.exists() else {}
            a.json.write_text(json.dumps({**old, name: r}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
