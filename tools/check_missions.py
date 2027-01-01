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

Each prints a table and, with ``--json FILE``, updates its entry in the file (``docs/mars-moon-missions.json``). The numbers of the missions are typed in
from the public reports that each row names; only single values are used, not their tables. All of it runs in about half a minute, without downloads.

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


def main():
    parts = {f.__name__: f for f in (links, noise, heat, weather, relays, clocks, rock, flicker, navigation, conjunction, landing)}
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
