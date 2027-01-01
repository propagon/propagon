"""How far does a radio reach on Mars where nobody has a fine map?

The maps of the whole planet show no hills narrower than about 1.5 km, and on them a radio
seems to reach too far. propagon.small_hills adds typical ones, drawn by chance. The middle of
several drawings is the estimate, and their range says how sure it is. Tried here where a 1 m
map exists: in Oxia Planum, the landing place of the European rover Rosalind Franklin.
Reads some MB from public archives: about a minute the first time, later 20 seconds.
python examples/101_mars_without_a_fine_map.py
"""
import numpy as np

from propagon.picture_maps import average_maps
from propagon.small_hills import add_small_hills
from propagon.surface import ground_lines

HERE = (18.199, 335.476)
FINE = ("https://astrogeo-ard.s3.us-west-2.amazonaws.com/mars/mro/hirise/controlled/dtm/"
        "PSP_009880_1985_PSP_009735_1985/DTEEC_009880_1985_009735_1985_L01.tif")


def reach(ground):
    """Share (%) of the ground within 2 km that sees a mast of 10 m, and where the hills cost less than 20 dB at 450 MHz."""
    q = ground_lines("mars", *HERE, 450e6, length=2040, azimuths=24, spacing=20, source=ground, detail=0.2)
    weight = q.distance / q.distance.sum()                                 # a ring holds more ground the wider it is
    return 100 * np.array([(q.visible.mean(0) * weight).sum(), ((q.loss_db[:, 0] < 20).mean(0) * weight).sum()])


def show(name, value):
    print(f"{name:50s} {value[0]:5.0f} % {value[1]:20.0f} %")


print("Ground within 2 km that                            sees the mast   loses less than 20 dB")

# 1. The map of the whole planet, and the same with typical small hills ------------------
show("map of the whole planet", reach(None))
drawn = np.array([reach(add_small_hills("mars", *HERE, 4500, seed)) for seed in range(12)])
show("with typical small hills: middle of 12 drawings", np.median(drawn, 0))
show("   lowest drawing", drawn.min(0))
show("   highest drawing", drawn.max(0))

# 2. The mean of the public 20 m maps, which cover 21 % of Mars ----------------------------
mean = average_maps("mars", *HERE, 4700)
show(f"mean of {len(mean.maps)} maps with a height every 20 m", reach(mean))
drawn = np.array([reach(add_small_hills("mars", *HERE, 4500, seed, source=mean)) for seed in range(12)])
show("with the hills that are missing there", np.median(drawn, 0))

# 3. The truth: a map with a height every meter ---------------------------------------------
show("1 m map", reach(FINE))

# 4. What was added -------------------------------------------------------------------------
m = add_small_hills("mars", *HERE, 4500, seed=1)
print(f"One drawing has small hills of {m.hills.std():.1f} m (rms) between larger ones of {m.relief:.0f} m.")
print("It also works as source= of planets.fetch_heights, fetch_profile and skyline.")
