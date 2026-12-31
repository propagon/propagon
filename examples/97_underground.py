"""Radio under the ground: tunnels, mines, lava tubes on other worlds, buried sensors and a call through rock.

How far does a signal get in a tunnel, what does a bend or a train cost, how fast does a colony on Mars talk around
the corner, and can a trapped miner be heard through 700 m of rock? Runs in about half a minute, without downloads.
python examples/97_underground.py
"""
import numpy as np

from propagon import underground as ug

# 1. A metro tunnel with a bend and a train -------------------------------------------------------------
bored = ug.circle(5.6, floor=0.9)
train = ug.Box(0.0, 2.8, 3.6)
straight = ug.Line([ug.Piece(300, bored)])
bend = ug.Line([ug.Piece(100, bored), ug.Piece(100, bored, radius=250), ug.Piece(100, bored)])
busy = ug.Line([ug.Piece(100, bored), ug.Piece(120, bored, boxes=[train]), ug.Piece(80, bored)])
print("Metro tunnel at 900 MHz, mean path loss 280 m from the antenna:")
for name, line in (("straight", straight), ("with a bend of 250 m radius", bend), ("behind a train", busy)):
    print(f"   {name:28s} {float(line.solve(900e6, tx=(1.9, 3.0)).mean_loss(280, 0.5, 1.5)):5.1f} dB")
print(f"   free space over that way     {20 * np.log10(4 * np.pi * 280 * 900e6 / 299792458):5.1f} dB")

# 2. Low frequencies die in a tunnel, high ones do not ---------------------------------------------------
print("Loss of the strongest wave per 100 m:", ", ".join(f"{f / 1e9:g} GHz {100 * ug.attenuation(bored, f):.1f} dB" for f in (0.2e9, 0.45e9, 0.9e9, 2.4e9)))

# 3. Around the corner in a mine -------------------------------------------------------------------------
mine = ug.rectangle(5.0, 3.0)
field = ug.Line([ug.Piece(60, mine), ug.Crossing(5.0), ug.Piece(60, mine)], walls=10 - 0.5j, rough=ug.Rough(0.05, 1.0)).solve(900e6, tx=(1.0, 2.0))
side = field.branch(0, "left")
print("Mine at 900 MHz: 30 m past a junction ", f"{float(field.mean_loss(95, 0, 1.5)):.0f} dB straight on, {float(side.mean_loss(30, 0, 1.5)):.0f} dB around the corner")

# 4. Lava tubes and settlements on the Moon and Mars ------------------------------------------------------
for name, p in {**ug.places("moon"), **ug.places("mars")}.items():
    f = p.line().solve(p.fc, tx=p.tx)
    print(f"{p.name}: {float(f.mean_loss(150, *p.rx)):.0f} dB over 150 m at {p.fc / 1e9:g} GHz; "
          f"through the roof of {p.roof:g} m {ug.roof_loss(p.fc, p.rock, p.roof):.0f} dB on top of free space")

# 5. Sensors in the soil of a field -----------------------------------------------------------------------
for wet in (0.05, 0.20, 0.35):
    ground = ug.Earth([(ug.soil(wet, "loam"), None)])
    print(f"Sensor 40 cm deep, {100 * wet:.0f} % water, 30 m to a mast of 3 m at 868 MHz: {ground.loss(868e6, (0, 0, -0.4), [(30, 0, 3)])[0]:.0f} dB")

# 6. A call through rock ----------------------------------------------------------------------------------
for name in ("rescue-mine", "cave-rescue"):
    p = ug.place(name)
    deep = [n for n in p.points if n != "surface"][0]
    c = ug.call(p.earth(), p.coil("surface"), p.points[deep], power=p.data["power"])
    print(f"{p.name}: best near {c.best:.0f} Hz, {c.quality.max():.0f} dB above the noise in 1 Hz (voice needs about 45)")
