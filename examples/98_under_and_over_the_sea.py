"""Communication under water and over the sea: sound, light and radio between submarines, ships, vehicles and sensors.

What reaches how far, what does a text message sound like after 3 km of moving water, how deep can a submarine still
listen, and how does the air over the sea carry radio past the horizon? Runs in under a minute, without downloads.
python examples/98_under_and_over_the_sea.py
"""
import math

import numpy as np

from propagon import ocean

# 1. A real place: depths of GEBCO, temperature and salt of the World Ocean Database ------------
place = ocean.place("cartagena")
print(f"{place.name}: {place.depths.min():.0f} to {place.depths.max():.0f} m deep, {place.seabed}, water of {place.water.source}")
print("   speed of sound at 0, 50 and 100 m:", np.round(place.water.sound_speed(np.array([0, 50, 100.0])), 1), "m/s")

# 2. Every path of the sound from a submarine to a buoy ----------------------------------------
sea = place.sound(wind=6)
paths = sea.paths(source=60, receiver=20, distance=3000)
print(f"{len(paths)} paths over 3 km, the first after {paths.delay[0]:.3f} s, spread {paths.delay_spread(10e3) * 1e3:.1f} ms")
print(f"   loss at 10 kHz {paths.loss_db(10e3):.1f} dB, of the first path alone {paths._pick(np.array([0])).loss_db(10e3):.1f} dB")
link = ocean.SoundLink(paths, power=1.0, wind=6)                                   # 1 W of sound against waves and ships
best = link.capacity(band=(1e3, 200e3))
print(f"   Shannon's limit {best['rate'] / 1e3:.0f} kbit/s between {best['low'] / 1e3:.0f} and {best['high'] / 1e3:.0f} kHz")

# 3. A text message through the moving sea -----------------------------------------------------
modem, text = ocean.HoppingModem(), b"Diver 2 up in 5 min"
near = sea.paths(20, 15, 800, most=16)
heard = near.play(modem.send(text), modem.rate, source_velocity=(1.5, 0.0))        # the ship comes closer at 1.5 m/s
heard = heard * 10 ** (ocean.source_level(0.1) / 20) * math.sqrt(2)                # 0.1 W
heard = heard + ocean.noise_samples(len(heard), modem.rate, wind=6, ships=0.5, seed=1)
print(f"sent {text!r}, {len(text) * 8} bits in {len(heard) / modem.rate:.1f} s, received {modem.receive(heard, len(text), stretch=1.5 / 1500)!r}")

# 4. Low frequency: the whole wave instead of rays ---------------------------------------------
low = ocean.LowFrequency(ocean.Sea(place.water, 80.0, "fine sand"), fc=100, source=30)
print("100 Hz in 80 m of water, loss at 1, 2 and 5 km:", low.loss_db([1000, 2000, 5000], [40])[0].round(1), "dB")

# 5. Light, photon by photon -------------------------------------------------------------------
for water, far in (("clear ocean", (20, 60, 100)), ("harbour", (3, 6, 10))):
    beam = ocean.LightLink(water, far, divergence=2, photons=50000)
    print(f"light in {water} water: " + ", ".join(f"{beam.loss_db(d):.0f} dB at {d} m" for d in far))

# 6. Coils: the sea stops radio, magnetic fields get some metres far ----------------------------
sea_radio, coil = place.radio(depth=10), ocean.Loop(radius=0.25, turns=20)
print("skin depth at 1 kHz and 1 MHz:", np.round(ocean.skin_depth(np.array([1e3, 1e6])), 2), "m; coils 10 m apart at 1, 10 and 100 kHz:",
      np.round([sea_radio.transfer_db(f, coil, coil, (0, 0, 10), (10, 0, 10)) for f in (1e3, 1e4, 1e5)], 0), "dB")

# 7. From a station on land to a submarine -----------------------------------------------------
field = ocean.long_wave(20e3, 4000e3, power=300e3)                                 # 300 kW, 4,000 km away, by day
depth = np.arange(0, 30.0, 0.5)
heard = ocean.listen_below(field, 20e3, depth, bandwidth=200)
print(f"20 kHz, 300 kW, 4,000 km away: {field * 1e3:.1f} mV/m, a wire of 100 m can listen down to {depth[heard > 0][-1]:.0f} m")
deep = ocean.listen_below(ocean.deep_wave(76, 4000e3), 76, np.array([0.0, 100, 200]), bandwidth=1, length=300)
print("76 Hz, 300 A in 22.5 km of wire: signal over noise in 1 Hz", ", ".join(f"{v:.0f} dB at {z} m" for v, z in zip(deep, (0, 100, 200))) +
      f"; at most {60 * 1.44 * 10 ** (deep[1] / 10):.0f} bits per minute at 100 m depth")

# 8. Radio over the waves, past the horizon ----------------------------------------------------
duct = ocean.duct_height(air=28, humidity=75, water=29, wind=8)                    # damp air right over warm water
for name, air in (("usual air", 0.0), (f"evaporation duct of {duct:.0f} m", duct)):
    ship = ocean.SeaRadio(10e9, height=15, wind=8, air=air)
    print(f"10 GHz from 15 m to 10 m height, 60 km, {name}: {ship.loss_db(60e3, 10.0):.0f} dB")
level = ocean.SeaRadio(5.8e9, 25, wind=8).on_ship(8e3, 5.0, np.arange(0, 60, 0.5), length=25, beam=7, beamwidth=20)
print(f"on a ship of 25 m that rolls in these waves the level swings by {level.std():.1f} dB (rms)")

# 9. Every way at one place --------------------------------------------------------------------
far = [10, 100, 1000, 10000]
print("from 40 m to 20 m depth over " + ", ".join(f"{d:,} m" for d in far) + ", Mbit/s:")
for way, rate in place.ways(source=40, receiver=20, distance=far).items():
    if way not in ("distance", "radio"):
        print(f"   {way:9s}" + " ".join(f"{r / 1e6:10.3g}" for r in rate))
