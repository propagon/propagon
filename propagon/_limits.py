"""Plain messages for input that cannot be meant, such as a latitude of 120 degrees or a frequency in GHz instead of Hz. Without them
a formula gives some number for it and nobody notices."""
import numpy as np


def between(what: str, value, least=-np.inf, most=np.inf):
    """Raises a ValueError that names the value, unless each of ``value`` is a number from ``least`` to ``most``. None passes."""
    if value is None:
        return
    v = np.asarray(value, float)
    good = (v >= least) & (v <= most)                                  # not a number is not good
    if not good.all():
        room = f"from {least:g} to {most:g}" if np.isfinite(least) and np.isfinite(most) else f"at least {least:g}" if np.isfinite(least) else f"at most {most:g}"
        raise ValueError(f"{what} is {np.atleast_1d(v)[~np.atleast_1d(good)][0]:g}, it must be {room if np.isfinite([least, most]).any() else 'a number'}")


def place(lat, lon=None):
    """Latitude from -90 to 90 and longitude from -360 to 360 degrees."""
    between("the latitude in degrees", lat, -90 - 1e-9, 90 + 1e-9)
    between("the longitude in degrees", lon, -360 - 1e-9, 360 + 1e-9)


def frequency(fc, least: float = 1e5):
    """A frequency in Hz: numbers below ``least`` were given in MHz or GHz."""
    v = np.atleast_1d(np.asarray(fc, float))
    good = (v >= least) & (v < 1e16)
    if not good.all():
        f = v[~good][0]
        raise ValueError(f"the frequency is {f:g}, it must be given in Hz" + (f": {f:g} GHz is {f:g}e9" if 0 < f < 120 else f": {f:g} MHz is {f:g}e6" if 0 < f < least else ""))


def above(what: str, value, least: float = 0.0):
    """Each of ``value`` must be more than ``least``. None passes."""
    if value is not None and not np.all(np.asarray(value, float) > least):
        raise ValueError(f"{what} is {np.atleast_1d(np.asarray(value, float))[~(np.atleast_1d(np.asarray(value, float)) > least)][0]:g}, it must be more than {least:g}")
