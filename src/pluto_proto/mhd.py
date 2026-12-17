"""Cell-centred recipes matching the Bifrost Proto diagnostics."""

from functools import partial

import numpy as np

from .mesh import AXES
from .operators import derivative
from .selection import box_shape


def _component(ctx, vector, axis, box):
    if vector in ("u", "b"):
        return ctx._component(vector, axis, box)
    return ctx.value(f"{vector}_{AXES[axis]}", box)


def _norm(ctx, box, vector, dimensions=3):
    result = np.zeros(box_shape(box), dtype=np.float64, order="F")
    for i in range(dimensions):
        np.hypot(result, _component(ctx, vector, i, box), out=result)
    return result


def _quotient(numerator, denominator):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(numerator, denominator, dtype=np.float64)


def _ratio(ctx, box, numerator, denominator, absolute=False):
    divisor = ctx.value(denominator, box)
    return _quotient(
        ctx.value(numerator, box), np.abs(divisor) if absolute else divisor
    )


def _timescale(ctx, box, source):
    return _ratio(ctx, box, "e", source, absolute=True)


def _dot(ctx, box, left, right):
    result = np.zeros(box_shape(box), dtype=np.float64, order="F")
    for i in range(3):
        result += np.multiply(
            _component(ctx, left, i, box),
            _component(ctx, right, i, box),
            dtype=np.float64,
        )
    return result


def _cross(ctx, box, left, right, axis):
    j, k = (axis + 1) % 3, (axis + 2) % 3
    result = np.multiply(
        _component(ctx, left, j, box), _component(ctx, right, k, box), dtype=np.float64
    )
    result -= np.multiply(
        _component(ctx, left, k, box), _component(ctx, right, j, box), dtype=np.float64
    )
    return result


def _aligned(ctx, box, vector):
    result = np.zeros(box_shape(box), dtype=np.float64, order="F")
    magnitude = ctx.value("modb", box)
    for i in range(3):
        direction = _quotient(_component(ctx, "b", i, box), magnitude)
        result += _component(ctx, vector, i, box) * direction
    return result


def _projected(ctx, box, vector, axis, perpendicular=False):
    parallel = ctx.value("uparb" if vector == "u" else "eparb", box)
    result = parallel * ctx.value(f"bhat_{AXES[axis]}", box)
    if perpendicular:
        return _component(ctx, vector, axis, box) - result
    return result


def _bhat(ctx, box, axis):
    return _quotient(_component(ctx, "b", axis, box), ctx.value("modb", box))


def _theta(ctx, box):
    # The angle needs the three components of J at the same point.
    current = _norm(ctx, box, "j")
    cosine = np.zeros_like(current)
    for i in range(3):
        cosine += _quotient(_component(ctx, "j", i, box), current) * ctx.value(
            f"bhat_{AXES[i]}", box
        )
    return np.arccos(np.clip(np.abs(cosine), 0.0, 1.0))


def _ideal_e(ctx, box, axis):
    return -_cross(ctx, box, "u", "b", axis)


def ideal_poynting(ctx, box, axis):
    return ctx.mhd_vector(f"sp_ideal_{AXES[axis]}", box)


def total_poynting(ctx, box, axis):
    return _cross(ctx, box, "e", "b", axis)


def _vertical_ideal(ctx, box, emergence):
    result = np.zeros(box_shape(box), dtype=np.float64, order="F")
    for i in (0, 1):
        b = _component(ctx, "b", i, box)
        other = b if emergence else _component(ctx, "u", i, box)
        result += np.multiply(b, other, dtype=np.float64)
    result *= _component(ctx, "u" if emergence else "b", 2, box)
    return result if emergence else -result


def _pressure_gradient(ctx, box, axis):
    if axis >= ctx.data.mesh.dimensions:
        return np.zeros(box_shape(box), dtype=np.float64, order="F")
    # Subtracting from zero avoids -0.0, which would flip the sign of infinite heights.
    return 0.0 - derivative(
        lambda roi: ctx.value("pg", roi), box, axis, ctx.data._stencils[axis]
    )


def _pressure_scale(ctx, box):
    return _quotient(ctx.value("pg", box), _pressure_gradient(ctx, box, 2))


def _hydrostatic_scale(ctx, box):
    if ctx.config.gravity is None:
        raise ValueError("hpg_hydro requires gravity in cm/s² in the run configuration")
    acceleration = ctx.config.gravity * ctx.config.units.convert(
        "acceleration", "cgs", "code"
    )
    return _quotient(ctx.value("pg", box), ctx.value("r", box) * acceleration)


def _magnetic_pressure(ctx, box):
    return 0.5 * np.square(ctx.value("modb", box))


def _total_pressure(ctx, box):
    return ctx.value("pg", box) + ctx.value("pb", box)


def _kinetic(ctx, box):
    return 0.5 * ctx.value("r", box) * np.square(ctx.value("modu", box))


def _compression(ctx, box):
    return -np.multiply(ctx.value("pg", box), ctx.value("divu", box), dtype=np.float64)


def _gamma(ctx, box):
    ctx.config.require_ideal("gamma")
    return np.broadcast_to(ctx.config.gamma, box_shape(box))


def _ideal_temperature(ctx, box):
    return ctx.temperature(box)


def _ideal_pressure(ctx, box):
    ctx.config.require_ideal()
    return ctx.value("pg", box)


def _parallel_e_curl(ctx, box, axis):
    j, k = (axis + 1) % 3, (axis + 2) % 3

    def partial_e(component, direction):
        if direction >= ctx.data.mesh.dimensions:
            return np.zeros(box_shape(box), dtype=np.float64, order="F")
        return derivative(
            lambda roi: ctx.value(f"eparb_{AXES[component]}", roi),
            box,
            direction,
            ctx.data._stencils[direction],
        )

    return partial_e(k, j) - partial_e(j, k)


def _induction_criterion(ctx, box, perpendicular):
    b = tuple(_component(ctx, "b", i, box) for i in range(3))
    curl = tuple(_parallel_e_curl(ctx, box, i) for i in range(3))
    if not perpendicular:
        return np.abs(sum(left * right for left, right in zip(b, curl)))
    result = np.zeros(box_shape(box), dtype=np.float64, order="F")
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        np.hypot(result, b[j] * curl[k] - b[k] * curl[j], out=result)
    return result


def _induction_time(ctx, box, perpendicular):
    rate = (
        ctx.value("keparb", box)
        if perpendicular
        else _induction_criterion(ctx, box, False)
    )
    return _quotient(np.square(ctx.value("modb", box)), rate)


def _momentum(ctx, box, axis):
    return np.multiply(
        ctx.value("r", box), _component(ctx, "u", axis, box), dtype=np.float64
    )


def _identity(ctx, box, source):
    return ctx.value(source, box)


MHD_RECIPES = {
    "ee": (
        "specific_energy",
        "Specific internal energy per unit mass, e/r.",
        partial(_ratio, numerator="e", denominator="r"),
    ),
    "theta_jb": ("angle", "Acute angle between current and magnetic field", _theta),
    "uparb": (
        "speed",
        "Signed velocity along the magnetic field",
        partial(_aligned, vector="u"),
    ),
    "eparb": (
        "electric_field",
        "Signed total electric field along the magnetic field",
        partial(_aligned, vector="e"),
    ),
    "ldivb": (
        "length",
        "Characteristic magnetic divergence length, |B|/|div(B)|.",
        partial(_ratio, numerator="modb", denominator="divb", absolute=True),
    ),
    "lcurlb": (
        "length",
        "Characteristic magnetic curl length, |B|/|curl(B)|.",
        partial(_ratio, numerator="modb", denominator="modcurlb"),
    ),
    "ldivu": (
        "length",
        "Characteristic velocity divergence length, |u|/|div(u)|.",
        partial(_ratio, numerator="modu", denominator="divu", absolute=True),
    ),
    "lcurlu": (
        "length",
        "Characteristic velocity curl length, |u|/|curl(u)|.",
        partial(_ratio, numerator="modu", denominator="modcurlu"),
    ),
    "pb": ("pressure", "Magnetic pressure", _magnetic_pressure),
    "pt": ("pressure", "Gas plus magnetic pressure", _total_pressure),
    "eb": ("energy_density", "Magnetic energy density", _magnetic_pressure),
    "ek": ("energy_density", "Kinetic energy density", _kinetic),
    "mach_a": (
        "dimensionless",
        "Alfvén Mach number",
        partial(_ratio, numerator="modu", denominator="va"),
    ),
    "mach_s": (
        "dimensionless",
        "Sonic Mach number",
        partial(_ratio, numerator="modu", denominator="cs"),
    ),
    "hpg_grad": (
        "length",
        "Signed gas-pressure scale height from the vertical gradient",
        _pressure_scale,
    ),
    "hpg_hydro": (
        "length",
        "Hydrostatic gas-pressure scale height",
        _hydrostatic_scale,
    ),
    "qpdv": ("energy_rate_density", "Compression or expansion work", _compression),
    "qlf": (
        "energy_rate_density",
        "Work by the Lorentz force",
        partial(_dot, left="u", right="lf"),
    ),
    "sp_ideal_emerg_z": (
        "energy_flux",
        "Emergence contribution to vertical ideal Poynting flux",
        partial(_vertical_ideal, emergence=True),
    ),
    "sp_ideal_shear_z": (
        "energy_flux",
        "Shear contribution to vertical ideal Poynting flux",
        partial(_vertical_ideal, emergence=False),
    ),
    "keparb": (
        "magnetic_electric_gradient",
        "K criterion, magnitude of B crossed with curl of E parallel.",
        partial(_induction_criterion, perpendicular=True),
    ),
    "taurec3d": (
        "time",
        "Characteristic reconnection time from the perpendicular curl of E parallel.",
        partial(_induction_time, perpendicular=True),
    ),
    "taudif3d": (
        "time",
        "Characteristic diffusion time from the parallel curl of E parallel.",
        partial(_induction_time, perpendicular=False),
    ),
    "gamma1": (
        "dimensionless",
        "Adiabatic exponent of the configured ideal EOS",
        _gamma,
    ),
    "tg_eos": (
        "temperature",
        "Temperature reconstructed from the ideal EOS",
        _ideal_temperature,
    ),
    "pg_eos": ("pressure", "Gas pressure for the ideal EOS", _ideal_pressure),
}

for _vector, _unit, _label, _horizontal, _total in (
    ("u", "speed", "velocity", "u_h", None),
    ("b", "magnetic", "magnetic field", "b_h", None),
    ("curlb", "magnetic_gradient", "magnetic-field curl", None, "modcurlb"),
    ("j", "current_density", "electric current density", None, "modj"),
    ("e", "electric_field", "total electric field", None, "mode"),
    ("uperpb", "speed", "velocity perpendicular to B", None, "uperpb"),
    (
        "eperpb",
        "electric_field",
        "total electric field perpendicular to B",
        None,
        "eperpb",
    ),
    ("sp", "energy_flux", "Poynting flux", "sp_h", "modsp"),
    ("sp_ideal", "energy_flux", "ideal-MHD Poynting flux", "sp_ideal_h", "modsp_ideal"),
    (
        "gradpg",
        "force_density",
        "pressure-gradient force density",
        "gradpg_h",
        "modgradpg",
    ),
    (
        "gradpgor",
        "acceleration",
        "acceleration due to the pressure-gradient force",
        "gradpgor_h",
        "modgradpgor",
    ),
    ("lf", "force_density", "Lorentz force density", "lf_h", "modlf"),
    ("lfor", "acceleration", "Lorentz-force acceleration", "lfor_h", "modlfor"),
):
    for _name, _dimensions, _prefix in (
        (_horizontal, 2, "Horizontal magnitude"),
        (_total, 3, "Magnitude"),
    ):
        if _name is not None:
            MHD_RECIPES[_name] = (
                _unit,
                f"{_prefix} of the {_label}.",
                partial(_norm, vector=_vector, dimensions=_dimensions),
            )

for _name, _vector in (("modcurlb", "curlb"), ("modj", "j")):
    _unit, _text, _ = MHD_RECIPES[_name]
    MHD_RECIPES[_name] = (
        _unit,
        _text,
        lambda ctx, box, vector=_vector: ctx.curl_b_magnitude(vector, box),
    )

for _axis, _direction in enumerate(AXES):
    MHD_RECIPES.update(
        {
            f"p_{_direction}": (
                "momentum_density",
                f"Momentum density along {_direction}",
                partial(_momentum, axis=_axis),
            ),
            f"bhat_{_direction}": (
                "dimensionless",
                f"Magnetic unit vector along {_direction}",
                partial(_bhat, axis=_axis),
            ),
            f"uparb_{_direction}": (
                "speed",
                f"Parallel velocity component along {_direction}",
                partial(_projected, vector="u", axis=_axis),
            ),
            f"uperpb_{_direction}": (
                "speed",
                f"Perpendicular velocity component along {_direction}",
                partial(_projected, vector="u", axis=_axis, perpendicular=True),
            ),
            f"eparb_{_direction}": (
                "electric_field",
                f"Parallel electric component along {_direction}",
                partial(_projected, vector="e", axis=_axis),
            ),
            f"eperpb_{_direction}": (
                "electric_field",
                f"Perpendicular electric component along {_direction}",
                partial(_projected, vector="e", axis=_axis, perpendicular=True),
            ),
            f"e_ideal_{_direction}": (
                "electric_field",
                f"Ideal electric component along {_direction}",
                partial(_ideal_e, axis=_axis),
            ),
            f"sp_ideal_{_direction}": (
                "energy_flux",
                f"Ideal Poynting flux along {_direction}",
                partial(ideal_poynting, axis=_axis),
            ),
            f"gradpg_{_direction}": (
                "force_density",
                f"Pressure-gradient force along {_direction}",
                partial(_pressure_gradient, axis=_axis),
            ),
            f"gradpgor_{_direction}": (
                "acceleration",
                f"Pressure-gradient acceleration along {_direction}",
                partial(_ratio, numerator=f"gradpg_{_direction}", denominator="r"),
            ),
            f"lfor_{_direction}": (
                "acceleration",
                f"Lorentz acceleration along {_direction}",
                partial(_ratio, numerator=f"lf_{_direction}", denominator="r"),
            ),
        }
    )

for _source, _label in (
    ("qjoule", "Joule heating"),
    ("qvisc", "viscous heating"),
    ("qthin", "optically thin radiative cooling"),
    ("qspitz", "Spitzer thermal conduction"),
    ("qrad", "full radiative-transfer heating/cooling"),
    ("qgenrad", "generalized-radiation heating/cooling"),
    ("qpdv", "compression/expansion work"),
    ("qlf", "Lorentz-force work"),
):
    MHD_RECIPES[_source + "or"] = (
        "specific_energy_rate",
        f"{_label[0].upper()}{_label[1:]} per unit mass.",
        partial(_ratio, numerator=_source, denominator="r"),
    )
    if _source != "qlf":
        MHD_RECIPES["tau" + _source] = (
            "time",
            f"Internal-energy timescale for {_label}, e/|{_source}|.",
            partial(_timescale, source=_source),
        )

for _name, _source, _unit in (
    ("cs_gamma", "cs", "speed"),
    ("mach_s_gamma", "mach_s", "dimensionless"),
):
    MHD_RECIPES[_name] = (
        _unit,
        f"Constant-gamma {_source}",
        partial(_identity, source=_source),
    )

# These take Z as the vertical direction.
VERTICAL_RECIPES = {
    "hpg_grad",
    "sp_ideal_emerg_z",
    "sp_ideal_shear_z",
    *(name for name in MHD_RECIPES if name.endswith("_h")),
}
