"""Canonical quantities and a subset of the Bifrost Proto aliases."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Quantity:
    description: str
    unit: str | None
    location: str = "center"
    raw: tuple[str, ...] = ()


QUANTITIES = {
    "r": Quantity("Mass density", "density", raw=("rho",)),
    "pg": Quantity("Thermal gas pressure", "pressure", raw=("prs",)),
    "tg": Quantity("Gas temperature", "temperature", raw=("tg", "temperature")),
    "ne": Quantity("Electron number density", "number_density", raw=("ne",)),
    "nh": Quantity("Hydrogen number density", "number_density", raw=("nh",)),
    "eint": Quantity("Thermal internal energy density", "energy_density"),
    "cs": Quantity("Ideal-gas sound speed", "speed"),
    "va": Quantity("Alfvén speed", "speed"),
    "beta": Quantity("Ratio of gas pressure to magnetic pressure", "dimensionless"),
    "modb": Quantity("Magnetic field magnitude", "magnetic"),
    "modu": Quantity("Velocity magnitude", "speed"),
    "divb_ct": Quantity(
        "Finite-volume divergence of the native CT face field", "magnetic_gradient"
    ),
    "divb_center": Quantity(
        "Pointwise divergence of the cell-centered magnetic field", "magnetic_gradient"
    ),
    "divu": Quantity(
        "Pointwise divergence of the cell-centered velocity", "velocity_gradient"
    ),
    "vorticity": Quantity("Pointwise vorticity magnitude", "velocity_gradient"),
}
ALIASES = {
    "rho": "r",
    "prs": "pg",
    "p": "pg",
    "temperature": "tg",
    "divb": "divb_ct",
}
_COMPAT_ALIASES = {"e": "eint", "modcurlu": "vorticity"}

for _i, _axis in enumerate("xyz", 1):
    QUANTITIES.update(
        {
            f"u_{_axis}": Quantity(
                f"{_axis.upper()} velocity component", "speed", raw=(f"vx{_i}",)
            ),
            f"b_{_axis}": Quantity(
                f"{_axis.upper()} magnetic field in centers",
                "magnetic",
                raw=(f"bx{_i}",),
            ),
            f"b_{_axis}_face": Quantity(
                f"{_axis.upper()} native CT face field",
                "magnetic",
                f"{_axis}face",
                (f"bx{_i}s",),
            ),
            f"curlb_{_axis}": Quantity(
                f"{_axis.upper()} component of curl B", "magnetic_gradient"
            ),
            f"vort_{_axis}": Quantity(
                f"{_axis.upper()} vorticity component", "velocity_gradient"
            ),
            f"j_{_axis}": Quantity(
                f"{_axis.upper()} electric current density", "current_density"
            ),
            f"jxb_{_axis}": Quantity(
                f"{_axis.upper()} Lorentz force density", "force_density"
            ),
            f"sp_{_axis}": Quantity(
                f"{_axis.upper()} ideal Poynting flux", "energy_flux"
            ),
        }
    )
    ALIASES.update(
        {
            f"vx{_i}": f"u_{_axis}",
            f"u{_axis}": f"u_{_axis}",
            f"bx{_i}": f"b_{_axis}",
            f"b{_axis}": f"b_{_axis}",
            f"bx{_i}s": f"b_{_axis}_face",
            f"j{_axis}": f"j_{_axis}",
        }
    )
    _COMPAT_ALIASES.update(
        {
            f"curlu_{_axis}": f"vort_{_axis}",
            f"lf_{_axis}": f"jxb_{_axis}",
            f"sp_ideal_{_axis}": f"sp_{_axis}",
        }
    )


def canonical(name, stored=()):
    name = name.lower()
    if name in _COMPAT_ALIASES and name not in stored:
        return _COMPAT_ALIASES[name]
    return ALIASES.get(name, name)
