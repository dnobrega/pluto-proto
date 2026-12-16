"""Bifrost Proto display ranges expressed in PLUTO's plotting units."""

from matplotlib.colors import CenteredNorm, LogNorm, Normalize, SymLogNorm, TwoSlopeNorm

from ._plot_preset_data import PLOT_PRESETS
from .labels import reference_name
from .registry import ABSOLUTE_SOURCES

_DIVERGENT = frozenset(
    {
        "RdBu",
        "BrBG",
        "PiYG",
        "PRGn",
        "PuOr",
        "RdGy",
        "RdYlBu",
        "RdYlGn",
        "Spectral",
        "bwr",
        "seismic",
        "coolwarm",
        "divergent_terrain",
    }
)
_INSTRUMENT_LOS = {"aia": (1.0, 2e4), "eui": (1.0, 2e4), "xrt": (0.1, 100.0)}


def _entry(name):
    if name in ABSOLUTE_SOURCES:
        source = PLOT_PRESETS.get(reference_name(ABSOLUTE_SOURCES[name]))
        if source is not None:
            _, low, high, threshold, _, _ = source
            maximum = max(abs(low), abs(high))
            return "LogNorm", threshold or maximum * 1e-3, maximum, None, None, "jet"
    return PLOT_PRESETS.get(reference_name(name))


def get_plot_preset(data, name, spec, *, units, los=None):
    """Return a palette and a fresh norm, without loading the variable."""
    units = units.lower()
    entry = _entry(name)
    if entry is None or spec.unit is None:
        return None, None
    style, low, high, threshold, center, cmap = entry
    if los is not None:
        if spec.unit == "emissivity":
            low, high = _INSTRUMENT_LOS[name[:3]]
            return cmap, LogNorm(vmin=low, vmax=high)
        if name in ABSOLUTE_SOURCES or name in ("keparb", "taurec3d", "taudif3d"):
            return cmap, LogNorm()
        if low < 0 < high and cmap.removesuffix("_r") in _DIVERGENT:
            return cmap, CenteredNorm(vcenter=0)
        return cmap, None

    try:
        ratio = data.config.units.convert(spec.unit, "solar", units)
    except ValueError:
        if units != "code":
            raise
        # A run without CGS scales can still be displayed in native units.
        return cmap, LogNorm() if style == "LogNorm" else None
    limits = {"vmin": low * ratio, "vmax": high * ratio}
    if style == "LogNorm":
        return cmap, LogNorm(**limits)
    if style == "SymLogNorm":
        return cmap, SymLogNorm(linthresh=threshold * ratio, **limits)
    if style == "TwoSlopeNorm":
        return cmap, TwoSlopeNorm(vcenter=center * ratio, **limits)
    return cmap, Normalize(**limits)


def resolve_style(data, name, spec, values, units, los, options):
    """Apply the preset only to the options that the caller did not supply."""
    import numpy as np

    from .colormaps import register_colormaps

    register_colormaps()
    cmap, norm = get_plot_preset(data, name, spec, units=units, los=los)
    if options.get("cmap") is None and cmap is not None:
        options["cmap"] = cmap
    if options.get("norm") is not None or norm is None:
        return
    limits = {key: options.pop(key) for key in ("vmin", "vmax") if key in options}
    if limits and isinstance(norm, CenteredNorm):
        norm = Normalize()
    for key, value in limits.items():
        setattr(norm, key, value)
    if isinstance(norm, LogNorm) and not np.any(np.isfinite(values) & (values > 0)):
        if norm.vmin is None:
            norm.vmin = min(0.1, norm.vmax / 10) if norm.vmax else 0.1
        if norm.vmax is None:
            norm.vmax = max(1.0, 10 * norm.vmin)
    options["norm"] = norm
