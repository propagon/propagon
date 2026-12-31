"""The one place where studies turn repeated simulations into a number with its uncertainty.

A study repeats whole simulations with independent seeds and keeps one value per
repeat. :func:`mean` and :func:`difference` hand these values to
:mod:`propagon.uncertainty`. The interval is the spread between random runs. It says
nothing about the error of the models against the real world.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:
    from .. import uncertainty as _uncertainty
except ImportError:                                 # this Propagon has no propagon.uncertainty yet: values without intervals
    _uncertainty = None


@dataclass(frozen=True)
class Value:
    """A mean over repeats: ``value``, and ``low`` to ``high`` (NaN when unknown)."""

    value: float
    low: float = math.nan
    high: float = math.nan

    @property
    def known(self) -> bool:
        return math.isfinite(self.low) and math.isfinite(self.high)

    def within(self, lo=-math.inf, hi=math.inf) -> "Value":
        """The same value with the interval cut to what is possible, such as 0 to 100 %."""
        return Value(self.value, *(min(max(v, lo), hi) if math.isfinite(v) else v for v in (self.low, self.high)))

    def text(self, unit: str = "") -> str:
        from .core import fmt
        u = f" {unit}" if unit else ""
        if not self.known or fmt(self.low) == fmt(self.high):
            return fmt(self.value) + u
        return f"{fmt(self.value)}{u} ({fmt(self.low)} to {fmt(self.high)})"


def _wrap(e) -> Value:
    return Value(float(e.value), float(e.low), float(e.high))


def mean(per_repeat) -> Value:
    """The mean of one value per repeat."""
    v = np.asarray(per_repeat, float).ravel()
    if _uncertainty is None or not np.all(np.isfinite(v)):
        return Value(float(np.mean(v)))
    return _wrap(_uncertainty.mean_interval(v))


def difference(a, b) -> Value:
    """The mean of ``a - b``, where ``a[k]`` and ``b[k]`` come from the same seed."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if _uncertainty is None or not np.all(np.isfinite(a - b)):
        return Value(float(np.mean(a - b)))
    return _wrap(_uncertainty.paired_difference(a, b))
