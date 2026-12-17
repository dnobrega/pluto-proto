"""Warnings about the physical assumptions behind derived quantities."""

import sys
import warnings

# Below this temperature (K) hydrogen and helium may not be fully ionized.
IONIZED_TEMPERATURE = 2.0e4


class PlutoWarning(UserWarning):
    """An assumption of PLUTO Proto may not hold for the requested data."""


def warn(message):
    """Warn at the line of the user's code, however deep the call is."""
    level, frame = 2, sys._getframe(1)
    while frame.f_back and frame.f_globals.get("__name__", "").startswith(__package__):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, PlutoWarning, stacklevel=level)
