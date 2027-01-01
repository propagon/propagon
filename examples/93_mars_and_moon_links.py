"""Links from Mars and the Moon to the Earth, and what the Sun does to them.

When does the Sun stand in the way, how fast is a link on a bad day, what helps, and
which radios does a solar storm on Mars stop? What does a laser carry, and how well does
a rover on the Moon find its place? Runs in seconds, without downloads.
python examples/93_mars_and_moon_links.py
"""
import numpy as np

from propagon import deepspace as ds
from propagon import spaceweather as sw

# 1. Mars as seen from the Earth ------------------------------------------------
for day in ("2026-01-09", "2027-02-19"):
    v = ds.view("mars", day)
    print(f"{day}: {v.distance / 1e9:5.0f} million km, {v.light_time / 60:4.1f} minutes one way, {v.sun_angle:5.1f} degrees from the Sun")
for c in ds.conjunctions("2026-01-01", "2032-01-01"):
    print(f"   Sun in the way for {c['days']:.0f} days around {c['closest']:%d %B %Y}, closest {c['angle']:.2f} degrees")

# 2. The data rate, and what helps near the Sun ----------------------------------
orbiter = ds.Link("mars", fc=8.42e9, power_w=100, tx_gain_dbi=46.7, station="34 m")
print(f"far from the Sun: {orbiter.budget('2026-02-15')['data_rate'] / 1e6:.1f} Mbit/s; on 9 January 2026:")
for r in ds.remedies(orbiter, "2026-01-09"):
    print(f"   {r['name']:32s} {r['data_rate'] / 1e3:8.1f} kbit/s")

# 3. The flickering signal itself, for a receiver of your own --------------------
h = sw.conjunction_fading(8.42e9, sun_angle=1.8, seconds=60, seed=1)
print(f"1.8 degrees from the Sun: index {sw.scintillation(8.42e9, 1.8):.2f}, the signal falls {-20 * np.log10(np.abs(h).min()):.0f} dB in one minute")

# 4. A solar storm on Mars -------------------------------------------------------
quiet, storm = sw.mars_ionosphere(zenith_angle=150), sw.mars_ionosphere(zenith_angle=150, storm=1)
for f in (5e6, 20e6, 400e6):
    print(f"   night, {f / 1e6:3.0f} MHz: {quiet.loss_db(f):6.3f} dB on a quiet night, {storm.loss_db(f):6.3f} dB in a storm like September 2017")

# 5. A burst of the Sun in a small antenna ---------------------------------------
flux, fc = sw.BURSTS["2006-12-06"]
print(f"antenna of 3 dBi at {fc / 1e9:.1f} GHz on the Moon: {sw.sun_noise(fc, 3, flux=flux):.0f} K more noise in the burst of 6 December 2006")

# 6. The Earth and relays in the sky of a place ----------------------------------
times = np.datetime64("2027-01-01") + np.arange(0, 365 * 24, 6).astype("timedelta64[h]")
for key in ("apollo17", "malapert", "southridge", "change4"):
    p = ds.places("moon")[key]
    s = ds.sky("moon", p["lat"], p["lon"], list(times), skyline=p["skyline"])
    print(f"   {p['name']:26s} sees the Earth {100 * s['visible'].mean():3.0f} % of the year")

# 7. Relays around Mars, behind the hills of Gale crater --------------------------
from propagon.orbit import Constellation  # noqa: E402

gale = ds.places("mars")["gale"]
low = Constellation.custom(altitude_m=400e3, inclination=93.0, body="mars")
for name, hills in (("smooth ground", None), ("real skyline", gale["skyline"])):
    c = ds.contact(low, gale["lat"], gale["lon"], skyline=hills)
    print(f"   {name}: one relay is in view {c['minutes']:.0f} minutes a day, with gaps of up to {c['longest_gap'] / 60:.0f} hours")
for name, link in (("rover radio to a low relay", ds.RelayLink()), ("same radio to a stationary relay, 25 dBi", ds.RelayLink(height="stationary", rx_gain_dbi=25))):
    b = link.budget(30)
    print(f"   {name}: {b['distance'] / 1e3:.0f} km, {b['data_rate'] / 1e6:.1f} Mbit/s")
rover = ds.RelayLink(power_w=8.5, tx_gain_dbi=3, losses_db=0.5, radio=ds.ELECTRA)
d = rover.per_day(ds.mars_orbiters("Mars Reconnaissance Orbiter"), gale["lat"], gale["lon"], skyline=gale["skyline"])
print(f"   with the radio that flies there: {d['passes']:.1f} passes and {d['volume'] / 1e6:.0f} Mbit a day through one relay")

# 8. One day of a lander at the south pole of the Moon ------------------------------
day = np.datetime64("2027-01-15T00") + np.arange(24).astype("timedelta64[h]")
for site in ("goldstone", "any"):
    b = ds.Link("moon", power_w=5, tx_gain_dbi=30, site=site, weather=0.95, place=(-89.45, -137.3)).budget(day)
    ok = b["data_rate"] > 0
    print(f"   {site}: contact {ok.sum()} hours, {b['data_rate'][ok].mean() / 1e6:.0f} Mbit/s, the Moon adds {b['body_noise_k'][ok].mean():.0f} K")
u = ds.Uplink("mars", rx_gain_dbi=20.2).budget("2027-08-01")
print(f"   commands to a rover on Mars, {u['distance'] / 1e9:.0f} million km away: {u['data_rate'] / 1e3:.1f} kbit/s")

# 9. Eleven years of the Sun ---------------------------------------------------------
for f107 in (69, 200):
    print(f"   F10.7 = {f107}: {sw.solar_flux(2.2e9, activity=f107):.0f} units of radio noise at 2.2 GHz, "
          f"{sw.mars_ionosphere(30, activity=f107).delay(400e6) * 1e9:.0f} ns delay through the ionosphere of Mars at 400 MHz")

# 10. A laser instead of radio ---------------------------------------------------------
from propagon import laser, lunanet  # noqa: E402

light = laser.LaserLink("mars", telescope="hale")                    # the terminal of NASA's spacecraft Psyche, put at Mars
b = light.budget("2027-02-19T08:00")
print(f"   {b['data_rate'] / 1e6:.0f} Mbit/s from {b['distance'] / 1e9:.0f} million km with 4 W: {b['signal'] / 1e6:.0f} million photons a second, "
      f"in a spot {b['spot'] / 1e3:.0f} km wide")
print(f"   the same day with clouds: {light.day('2027-02-19')['expected'] / 1e12:.1f} Tbit on average")

# 11. The own place on the Moon, from satellites -------------------------------------------
t = np.arange(0, 30 * 3600, 300)
for name, fleet in (("NASA's five planned satellites", None), ("with ESA's and Japan's", lunanet.satellites(("LCRNS", "LCNS", "LNSS"))),
                    ("six of your own, 24 hours", lunanet.frozen_orbits(2, 3))):
    p = lunanet.position(-89.45, -137.3, t, fleet)
    fix = np.isfinite(p["vertical"])
    print(f"   {name}: a place for {100 * fix.mean():.0f} % of the time, {np.median(p['horizontal'][fix]):.0f} m along the ground and {np.median(p['vertical'][fix]):.0f} m in height")
