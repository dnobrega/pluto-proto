"""Quantities under their Bifrost Proto names, with PLUTO-specific aliases."""

from collections.abc import Callable
from dataclasses import dataclass

from .mhd import MHD_RECIPES


class UnknownVariableError(ValueError, KeyError):
    """A name that is neither registered nor stored in the snapshot."""

    __str__ = ValueError.__str__


@dataclass(frozen=True)
class Quantity:
    description: str
    unit: str | None
    location: str = "center"
    raw: tuple[str, ...] = ()
    stored_only: bool = False
    getter: Callable | None = None  # Recipe registered by the user, if any.
    units: str = "code"  # Unit system of that recipe.


QUANTITIES = {
    "r": Quantity("Mass density", "density", raw=("rho",)),
    "pg": Quantity("Thermal gas pressure", "pressure", raw=("prs",)),
    "tg": Quantity("Gas temperature", "temperature", raw=("tg", "temperature")),
    "ne": Quantity("Electron number density", "number_density", raw=("ne",)),
    "nh": Quantity("Hydrogen number density", "number_density", raw=("nh",)),
    "e": Quantity("Thermal internal energy density", "energy_density", raw=("e",)),
    "cs": Quantity("Ideal-gas sound speed", "speed"),
    "va": Quantity("Alfvén speed", "speed"),
    "beta": Quantity("Ratio of gas pressure to magnetic pressure", "dimensionless"),
    "modb": Quantity("Magnetic field magnitude", "magnetic"),
    "modu": Quantity("Velocity magnitude", "speed"),
    "divb": Quantity(
        "Magnetic-field divergence, div(B), computed from the native CT face fluxes.",
        "magnetic_gradient",
    ),
    "divb_center": Quantity(
        "Magnetic-field divergence, div(B), computed with cell-centered differences.",
        "magnetic_gradient",
    ),
    "divu": Quantity("Velocity divergence, div(u).", "velocity_gradient"),
    "modcurlu": Quantity(
        "Magnitude of the velocity curl (vorticity).",
        "velocity_gradient",
        raw=("modcurlu",),
    ),
}
ALIASES = {
    "rho": "r",
    "prs": "pg",
    "p": "pg",
    "temperature": "tg",
    "divb_ct": "divb",
}
_COMPAT_ALIASES = {"eint": "e", "vorticity": "modcurlu"}
INSTRUMENTS = (
    *(f"aia{channel}" for channel in (94, 131, 171, 193, 211, 304, 335)),
    "eui174",
    *(
        "xrt_" + name
        for name in (
            "almed",
            "almesh",
            "alpoly",
            "althick",
            "bemed",
            "bethick",
            "bethin",
            "cpoly",
            "tipoly",
        )
    ),
)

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
            f"curlu_{_axis}": Quantity(
                f"{_axis.upper()} component of the velocity curl, curl(u).",
                "velocity_gradient",
                raw=(f"curlu_{_axis}",),
            ),
            f"j_{_axis}": Quantity(
                f"{_axis.upper()} electric current density", "current_density"
            ),
            f"lf_{_axis}": Quantity(
                f"{_axis.upper()} Lorentz force density",
                "force_density",
                raw=(f"lf_{_axis}",),
            ),
            f"sp_{_axis}": Quantity(
                f"{_axis.upper()} component of the total Poynting flux.",
                "energy_flux",
            ),
            f"e_{_axis}": Quantity(
                f"{_axis.upper()} total electric field",
                "electric_field",
                raw=(f"e_{_axis}", f"e{_axis}"),
                stored_only=True,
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
            f"vort_{_axis}": f"curlu_{_axis}",
            f"jxb_{_axis}": f"lf_{_axis}",
            f"p{_axis}": f"p_{_axis}",
            f"e{_axis}": f"e_{_axis}",
            f"e{_axis}_ideal": f"e_ideal_{_axis}",
            f"b{_axis}ob": f"bhat_{_axis}",
        }
    )

_COMPAT_ALIASES.update(
    {
        "uh": "u_h",
        "bh": "b_h",
        "man": "mach_a",
        "mn": "mach_s",
        "cs_eos": "cs",
        "hpg": "hpg_hydro",
    }
)

for _name, (_unit, _description, _recipe) in MHD_RECIPES.items():
    QUANTITIES[_name] = Quantity(_description, _unit, raw=(_name,))

_STORED = {
    "qjoule": ("energy_rate_density", "Joule heating due to Ohmic dissipation."),
    "qvisc": ("energy_rate_density", "Heating due to viscous dissipation."),
    "qthin": ("energy_rate_density", "Cooling due to optically thin radiation."),
    "qspitz": (
        "energy_rate_density",
        "Heating/cooling due to Spitzer thermal conduction.",
    ),
    "qrad": ("energy_rate_density", "Full radiative heating or cooling"),
    "qgenrad": ("energy_rate_density", "Generalized radiative heating or cooling"),
    "hiontg": ("temperature", "Non-equilibrium hydrogen temperature"),
    "hionne": ("number_density", "Non-equilibrium electron density"),
    "nh2": ("number_density", "Molecular hydrogen density"),
    "ne_eos": ("number_density", "Electron density from the run EOS"),
    "kr": ("opacity", "Rosseland mean opacity"),
    "kr_eos": ("opacity", "Rosseland mean opacity from the run EOS"),
    "tau500": ("dimensionless", "Continuum optical depth at 500 nm"),
    **{
        f"n{i}": ("number_density", f"Non-equilibrium hydrogen level {i}")
        for i in range(1, 7)
    },
    **{
        f"nhe{i}": ("number_density", f"Non-equilibrium helium stage {i}")
        for i in range(1, 4)
    },
}
for _name, (_unit, _description) in _STORED.items():
    QUANTITIES[_name] = Quantity(_description, _unit, raw=(_name,), stored_only=True)


def canonical(name, stored=()):
    """Resolve an alias. A stored field keeps its name unless it backs the alias."""
    name = name.lower()
    target = _COMPAT_ALIASES.get(name)
    if target is not None and (name not in stored or name in QUANTITIES[target].raw):
        return target
    return ALIASES.get(name, name)


_SIGNED_COMPONENTS = (
    "p",
    "b",
    "e",
    "u",
    "bhat",
    "curlb",
    "j",
    "uparb",
    "uperpb",
    "curlu",
    "e_ideal",
    "sp",
    "sp_ideal",
    "eparb",
    "eperpb",
    "gradpg",
    "gradpgor",
    "lf",
    "lfor",
)
_SIGNED_SCALARS = (
    "qthin",
    "qspitz",
    "qrad",
    "qgenrad",
    "divb",
    "uparb",
    "divu",
    "sp_ideal_emerg_z",
    "sp_ideal_shear_z",
    "eparb",
    "hpg_grad",
    "qthinor",
    "qspitzor",
    "qrador",
    "qgenrador",
    "qpdv",
    "qpdvor",
    "qlf",
    "qlfor",
)
ABSOLUTE_SOURCES = {
    f"abs{name}": name
    for name in (
        *_SIGNED_SCALARS,
        *(f"{stem}_{axis}" for stem in _SIGNED_COMPONENTS for axis in "xyz"),
    )
}
for _name, _source in ABSOLUTE_SOURCES.items():
    _spec = QUANTITIES[canonical(_source)]
    QUANTITIES[_name] = Quantity(
        f"Absolute value of {_source}. {_spec.description.rstrip('.')}.",
        _spec.unit,
        _spec.location,
        raw=(_name,),
    )
for _alias, _target in (*ALIASES.items(), *_COMPAT_ALIASES.items()):
    if f"abs{_target}" in ABSOLUTE_SOURCES:
        _COMPAT_ALIASES[f"abs{_alias}"] = f"abs{_target}"


def aliases():
    return ALIASES.keys() | _COMPAT_ALIASES.keys()
