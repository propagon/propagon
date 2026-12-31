"""Communication in and over the sea: sound, light and radio between submarines, ships, underwater vehicles and sensors.

Sound carries furthest under water, light carries the most data over some tens of metres, and radio fades within metres unless its frequency is
very low. Every module names its sources, its checks and its limits:

* :mod:`~propagon.ocean.water`: sea water and how it changes with depth;
* :mod:`~propagon.ocean.sound`: rays of sound between two places, :mod:`~propagon.ocean.lowfreq`: wave solution for low frequencies;
* :mod:`~propagon.ocean.waves` and :mod:`~propagon.ocean.motion`: waves, moving ships and a sound played through the moving water;
* :mod:`~propagon.ocean.message`: noise, data rate and a modem that sends text.
"""
from .light import *  # noqa: F401,F403
from .lowfreq import *  # noqa: F401,F403
from .message import *  # noqa: F401,F403
from .motion import *  # noqa: F401,F403
from .overwater import *  # noqa: F401,F403
from .places import *  # noqa: F401,F403
from .radio import *  # noqa: F401,F403
from .sound import *  # noqa: F401,F403
from .water import *  # noqa: F401,F403
from .waves import *  # noqa: F401,F403
