"""Runs the simulations of Propagon Cloud."""
import re

NEEDS = (9, 1, 1)                                  # from this one on, the time of a large grid grows only as fast as the grid


def check_version():
    import propagon
    have = tuple(int(n) for n in re.findall(r"\d+", propagon.__version__)[:3])
    if have < NEEDS:
        raise SystemExit(f"This is Propagon {propagon.__version__}, and Propagon {'.'.join(map(str, NEEDS))} or newer is needed: pip install --upgrade propagon")
