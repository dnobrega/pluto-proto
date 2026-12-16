"""Nonrelativistic PLUTO normalization and run metadata."""

import re
import tomllib
from dataclasses import dataclass, field
from math import isfinite, pi, sqrt
from pathlib import Path

# Match PLUTO 4.4's KELVIN and the mass convention used by the ISWAT run.
ATOMIC_MASS = 1.66053886e-24  # g
PROTON_MASS = 1.67262171e-24  # g
BOLTZMANN = 1.3806505e-16  # erg/K
LIGHT_SPEED = 2.99792458e10  # cm/s


# Each entry gives the conversion from CGS and the corresponding label.
_UNITS = {
    "length": ((1.0, "cm"), (1e-8, "Mm"), (1e-2, "m")),
    "inverse_length": ((1.0, "cm⁻¹"), (1e8, "Mm⁻¹"), (1e2, "m⁻¹")),
    "time": ((1.0, "s"), (1.0, "s"), (1.0, "s")),
    "temperature": ((1.0, "K"), (1.0, "K"), (1.0, "K")),
    "density": ((1.0, "g/cm³"), (1.0, "g/cm³"), (1e3, "kg/m³")),
    "momentum_density": ((1.0, "g/cm²/s"), (1.0, "g/cm²/s"), (10.0, "kg/m²/s")),
    "pressure": ((1.0, "dyn/cm²"), (1.0, "dyn/cm²"), (0.1, "Pa")),
    "speed": ((1.0, "cm/s"), (1e-5, "km/s"), (1e-2, "m/s")),
    "magnetic": ((1.0, "G"), (1.0, "G"), (1e-4, "T")),
    "magnetic_gradient": ((1.0, "G/cm"), (1e8, "G/Mm"), (1e-2, "T/m")),
    "velocity_gradient": ((1.0, "s⁻¹"), (1.0, "s⁻¹"), (1.0, "s⁻¹")),
    "number_density": ((1.0, "cm⁻³"), (1.0, "cm⁻³"), (1e6, "m⁻³")),
    "energy_density": ((1.0, "erg/cm³"), (1.0, "erg/cm³"), (0.1, "J/m³")),
    "specific_energy": ((1.0, "erg/g"), (1.0, "erg/g"), (1e-4, "J/kg")),
    "energy_rate_density": ((1.0, "erg/cm³/s"), (1.0, "erg/cm³/s"), (0.1, "W/m³")),
    "specific_energy_rate": ((1.0, "erg/g/s"), (1.0, "erg/g/s"), (1e-4, "W/kg")),
    "force_density": ((1.0, "dyn/cm³"), (1.0, "dyn/cm³"), (10.0, "N/m³")),
    "energy_flux": ((1.0, "erg/cm²/s"), (1.0, "erg/cm²/s"), (1e-3, "W/m²")),
    "acceleration": ((1.0, "cm/s²"), (1e-5, "km/s²"), (1e-2, "m/s²")),
    "angle": ((1.0, "rad"), (180.0 / pi, "deg"), (1.0, "rad")),
    "electric_field": (
        (1.0, "statV/cm"),
        (1.0, "statV/cm"),
        (LIGHT_SPEED * 1e-6, "V/m"),
    ),
    "magnetic_electric_gradient": (
        (1.0, "G statV/cm²"),
        (1e8, "G statV/cm/Mm"),
        (LIGHT_SPEED * 1e-8, "T V/m²"),
    ),
    "opacity": ((1.0, "cm²/g"), (1.0, "cm²/g"), (0.1, "m²/kg")),
    "current_density": (
        (1.0, "statA/cm²"),
        (1.0, "statA/cm²"),
        (1e5 / LIGHT_SPEED, "A/m²"),
    ),
    "emissivity": ((1.0, "DN/cm/s/pix"), (1.0, "DN/cm/s/pix"), (100.0, "DN/m/s/pix")),
    "dimensionless": ((1.0, "1"), (1.0, "1"), (1.0, "1")),
}
_SYSTEMS = ("cgs", "solar", "si")
_UNIT_TYPES = {
    "speed": "velocity",
    "velocity_gradient": "inverse_time",
    "magnetic": "magnetic_field",
    "emissivity": "instrument_emissivity",
}


def unit_kind(category):
    """Return the conversion key of a public unit category."""
    kinds = {unit_type(kind): kind for kind in _UNITS}
    if category not in kinds:
        raise ValueError(
            f"Unknown unit_type {category!r}; choose one of {', '.join(sorted(kinds))}"
        )
    return kinds[category]


def unit_type(kind):
    """Return the public Bifrost unit category for a conversion key."""
    return _UNIT_TYPES.get(kind, kind)


def _plain_unit(kind, system):
    system = system.lower()
    if system == "code":
        return (
            "K"
            if kind == "temperature"
            else "cm⁻³"
            if kind == "number_density"
            else "DN/cm/s/pix"
            if kind == "emissivity"
            else "rad"
            if kind == "angle"
            else "1"
            if kind == "dimensionless"
            else "code"
        )
    if system not in _SYSTEMS:
        raise ValueError(f"Unknown unit system {system!r}")
    return _UNITS[kind][_SYSTEMS.index(system)][1]


def _unit_powers(plain):
    """Parse a registered unit into its symbols and integer powers."""
    denominator = False
    powers = {}
    superscripts = "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"
    digits = str.maketrans(superscripts, "-0123456789")
    for token in plain.replace("/", " / ").split():
        if token == "/":
            denominator = True
            continue
        if token == "1":
            continue
        symbol = token.rstrip(superscripts)
        exponent = int(token[len(symbol) :].translate(digits) or "1")
        powers[symbol] = powers.get(symbol, 0) + (
            -exponent if denominator else exponent
        )
    return powers


def integration_factor(kind, system):
    """Convert the Mm powers of a solar unit to cm, the LOS length in solar units."""
    if system.lower() != "solar" or kind is None:
        return 1.0
    return 1e8 ** _unit_powers(_plain_unit(kind, system)).get("Mm", 0)


def unit_label(kind, system, *, latex=False, integrated=False):
    """Format local and LOS-integrated units using the same conversion metadata.

    As in Bifrost Proto, solar integrals run over cm and keep the other solar units.
    """
    system = system.lower()
    plain = system if kind is None else _plain_unit(kind, system)
    if integrated and kind == "emissivity":
        plain = "DN/s/pix"
    powers = _unit_powers(plain)
    if integrated and kind != "emissivity":
        length = _plain_unit("length", system)
        if system == "solar":
            length = "cm"
            if "Mm" in powers:
                powers["cm"] = powers.get("cm", 0) + powers.pop("Mm")
        if length == "code":
            powers[length] = 1  # Code units are a system, not a unit with powers.
        else:
            powers[length] = powers.get(length, 0) + 1
    # Bifrost uses ordinary text spacing and MathText only for exponents.
    exponent = "$^{{{}}}$" if latex else "^{}"
    parts = [
        symbol + (exponent.format(power) if power != 1 else "")
        for symbol, power in powers.items()
        if power
    ]
    return " ".join(parts)


@dataclass(frozen=True)
class PlutoUnits:
    length: float | None = None
    density: float | None = None
    velocity: float | None = None

    def __post_init__(self):
        for key in ("length", "density", "velocity"):
            value = getattr(self, key)
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError(f"Unit scale {key!r} must be finite and positive")

    def _need(self, key):
        value = getattr(self, key)
        if value is None:
            raise ValueError(
                f"Missing CGS unit scale {key!r}; set it in [units] or use units='code'"
            )
        return value

    def convert(self, kind, source, target):
        source, target = source.lower(), target.lower()
        for system in (source, target):
            if system != "code" and system not in _SYSTEMS:
                raise ValueError(f"Unknown unit system {system!r}")
        if source == target:
            return 1.0
        if kind is None:
            raise ValueError(
                f"Field units are unregistered; request the stored units ({source!r}) "
                "or give the field a unit_type with register_variable()"
            )
        code = self._code_to_cgs(kind) if "code" in (source, target) else None
        from_cgs = (
            code**-1 if target == "code" else _UNITS[kind][_SYSTEMS.index(target)][0]
        )
        from_source = (
            code if source == "code" else 1.0 / _UNITS[kind][_SYSTEMS.index(source)][0]
        )
        return from_cgs * from_source

    def _code_to_cgs(self, kind):
        need = self._need
        if kind in (
            "dimensionless",
            "temperature",
            "number_density",
            "emissivity",
            "angle",
        ):
            return 1.0
        if kind in ("length", "density", "speed"):
            return need("velocity" if kind == "speed" else kind)
        if kind == "inverse_length":
            return 1.0 / need("length")
        if kind in ("velocity_gradient", "time"):
            ratio = need("velocity") / need("length")
            return ratio if kind == "velocity_gradient" else 1.0 / ratio
        if kind == "momentum_density":
            return need("density") * need("velocity")
        if kind in ("acceleration", "specific_energy", "specific_energy_rate"):
            velocity = need("velocity")
            if kind == "specific_energy":
                return velocity**2
            return (velocity**2 if kind == "acceleration" else velocity**3) / need(
                "length"
            )
        if kind == "opacity":
            return 1.0 / (need("density") * need("length"))
        if kind in ("electric_field", "magnetic_electric_gradient"):
            magnetic = self._code_to_cgs("magnetic")
            electric = need("velocity") * magnetic / LIGHT_SPEED
            return (
                electric
                if kind == "electric_field"
                else electric * magnetic / need("length")
            )
        if kind in ("magnetic", "magnetic_gradient", "current_density"):
            field = need("velocity") * sqrt(4.0 * pi * need("density"))
            if kind == "magnetic":
                return field
            gradient = field / need("length")
            return (
                gradient
                if kind == "magnetic_gradient"
                else LIGHT_SPEED / (4.0 * pi) * gradient
            )
        pressure = need("density") * need("velocity") ** 2
        if kind in ("pressure", "energy_density"):
            return pressure
        if kind == "force_density":
            return pressure / need("length")
        if kind == "energy_flux":
            return pressure * need("velocity")
        if kind == "energy_rate_density":
            return pressure * need("velocity") / need("length")
        raise ValueError(f"Unknown quantity type {kind!r}")


@dataclass(frozen=True)
class RunConfig:
    """Explicit physical metadata; base scale values are in CGS."""

    units: PlutoUnits = PlutoUnits()
    eos: str | None = None
    mu: float | None = None
    gamma: float | None = None
    hydrogen_fraction: float | None = None
    helium_fraction: float | None = None
    periodic: tuple[bool, bool, bool] = (False, False, False)
    storage_units: dict[str, str] = field(default_factory=dict)
    response_dir: Path | None = None
    # Bifrost Proto's synthesis mask. None disables either limit.
    response_temperature_min: float | None = 1.0e4  # K
    gravity: float | None = None
    response_height_min: float | None = 0.0  # Mm relative to the run's Z origin.

    def __post_init__(self):
        if len(self.periodic) != 3 or any(
            type(value) is not bool for value in self.periodic
        ):
            raise ValueError("periodic expects three booleans for x, y and z")
        if any(
            fmt not in ("dbl", "flt") or units not in ("code", "cgs")
            for fmt, units in self.storage_units.items()
        ):
            raise ValueError(
                "storage_units accepts dbl/flt with values 'code' or 'cgs'"
            )
        for name, minimum in (
            ("mu", 0.0),
            ("gamma", 1.0),
            ("response_temperature_min", 0.0),
            ("gravity", 0.0),
        ):
            value = getattr(self, name)
            if value is not None and (not isfinite(value) or value <= minimum):
                raise ValueError(f"{name} must be finite and greater than {minimum:g}")
        if self.response_height_min is not None and not isfinite(
            self.response_height_min
        ):
            raise ValueError("response_height_min must be finite")
        fractions = (self.hydrogen_fraction, self.helium_fraction)
        if any(
            x is not None and (not isfinite(x) or not 0 <= x <= 1) for x in fractions
        ):
            raise ValueError("Mass fractions must be finite and in [0, 1]")
        if all(x is not None for x in fractions) and sum(fractions) > 1.0 + 1e-12:
            raise ValueError("Hydrogen and helium mass fractions exceed one")

    def require_ideal(self, *parameters):
        if self.eos is None or self.eos.lower() != "ideal":
            raise ValueError(
                "This quantity requires eos='ideal' in the run configuration"
            )
        for parameter in parameters:
            if getattr(self, parameter) is None:
                raise ValueError(f"The run configuration must specify {parameter!r}")

    def ionized_factors(self):
        if self.hydrogen_fraction is None or self.helium_fraction is None:
            raise ValueError(
                "Define hydrogen_fraction and helium_fraction for fully ionized H/He"
            )
        x, y = self.hydrogen_fraction, self.helium_fraction
        return (x + 0.5 * y) / PROTON_MASS, x / PROTON_MASS

    @classmethod
    def load(cls, folder, config):
        if isinstance(config, cls):
            return config
        explicit = config is not None

        def locate(name):
            # output/ can be opened directly while the metadata stay in the run directory.
            parent = folder.parent / name
            use_parent = (
                folder.name == "output"
                and not (folder / name).is_file()
                and parent.is_file()
            )
            return parent if use_parent else folder / name

        path = (
            Path(config).expanduser().resolve()
            if explicit
            else locate("pluto-proto.toml")
        )
        if explicit or path.is_file():
            with path.open("rb") as file:
                values = tomllib.load(file)
        else:
            values = {}
        definitions = _definitions(locate("definitions.h"))
        unit_values = {}
        for key in ("length", "density", "velocity"):
            value = definitions.get(f"UNIT_{key.upper()}")
            if value is not None:
                try:
                    unit_values[key] = float(value.strip("()"))
                except ValueError:
                    pass  # The compiled macro may be an expression. Use explicit metadata.
        unit_values.update(values.pop("units", {}))
        if "eos" not in values and "EOS" in definitions:
            values["eos"] = definitions["EOS"].lower()
        if "periodic" not in values:
            values["periodic"] = _periodicity(locate("pluto.ini"))
        for key in ("response_temperature_min", "response_height_min"):
            if values.get(key) is False:  # TOML has no null value.
                values[key] = None
        if "response_dir" in values:
            values["response_dir"] = (
                path.parent / Path(values["response_dir"]).expanduser()
            ).resolve()
        return cls(units=PlutoUnits(**unit_values), **values)


def _definitions(path):
    """Return whole macro values, leaving out comments and macros with several values."""
    if not path.is_file():
        return {}
    source = path.read_text(encoding="utf-8", errors="replace")
    source = re.sub(r"/\*.*?\*/|//[^\n]*", " ", source, flags=re.DOTALL)
    macros = {}
    for name, value in re.findall(
        r"^[ \t]*#[ \t]*define[ \t]+(\w+)[ \t]+(\S.*?)[ \t]*$", source, re.MULTILINE
    ):
        macros.setdefault(name, set()).add(value)
    return {name: values.pop() for name, values in macros.items() if len(values) == 1}


def _periodicity(path):
    if not path.is_file():
        return False, False, False
    sides = {}
    in_boundary = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.partition("#")[0].strip().lower()
        if line.startswith("["):
            in_boundary = line == "[boundary]"
        elif in_boundary and line:
            key, *rest = line.split()
            if rest:
                sides[key] = rest[0]
    axes = []
    for axis in (1, 2, 3):
        start = sides.get(f"x{axis}-beg") == "periodic"
        end = sides.get(f"x{axis}-end") == "periodic"
        if start != end:
            raise ValueError(f"{path}: both x{axis} boundaries must be periodic")
        axes.append(start)
    return tuple(axes)
