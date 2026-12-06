"""
Rocket specification: part catalog, live spec derivation, validation & file I/O.

Core inputs are required and must be finite and >= 0 (or > 0 for structural
dimensions/dry mass/Isp). Derived quantities (reference area, cylinder inertia,
launch TWR, Tsiolkovsky delta-v) are computed automatically unless overridden.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    try:
        import tomli as tomllib  # type: ignore
    except ModuleNotFoundError:
        tomllib = None  # type: ignore


class RocketSpecError(ValueError):
    """Raised for any invalid or unreadable rocket specification."""


STD_G0: float = 9.80665

_CORE_POSITIVE = ("dry_mass_kg", "length_m", "diameter_m", "isp_s")
_CORE_NONNEG = ("propellant_mass_kg", "max_thrust_n")
_CORE_NUMERIC = (
    "dry_mass_kg",
    "propellant_mass_kg",
    "length_m",
    "diameter_m",
    "max_thrust_n",
    "isp_s",
)
_OPTIONAL_NUMERIC = ("isp_sl_s", "ref_area_m2", "cd", "max_gimbal_deg")
_VISUAL_STR_KEYS = (
    "visual_style",
    "hull_theme",
    "nose_part",
    "tank_part",
    "engine_part",
    "booster_part",
    "fins_part",
)
_ALL_KEYS = {"name", "inertia_diag_kgm2", *_CORE_NUMERIC, *_OPTIONAL_NUMERIC, *_VISUAL_STR_KEYS}

VALID_VISUAL_STYLES: Tuple[str, ...] = ("triangle", "spacex", "nasa")
VISUAL_STYLE_LABELS: Dict[str, str] = {
    "triangle": "Default White Triangle",
    "spacex": "SpaceX / Falcon Style",
    "nasa": "NASA / SLS Style",
}

DEFAULT_SL_ISP_FRACTION = 0.85   # sea-level Isp as a fraction of vacuum Isp
DEFAULT_CD = 0.3
DEFAULT_MAX_GIMBAL_DEG = 5.0


# ---------------------------------------------------------------------------
# Kerbal / KSA-style Part Catalog
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RocketPart:
    """Single modular rocket component in the v2.1.0 builder catalog."""
    name: str
    category: str
    dry_mass_kg: float
    propellant_mass_kg: float = 0.0
    length_m: float = 0.0
    diameter_m: float = 0.0
    thrust_vac_n: float = 0.0
    isp_vac_s: float = 0.0
    isp_sl_s: float = 0.0
    description: str = ""


PART_CATALOG: Dict[str, Tuple[RocketPart, ...]] = {
    "nose": (
        RocketPart("Probe Core", "nose", dry_mass_kg=650.0, length_m=2.2, diameter_m=2.2,
                   description="Lightweight autonomous avionics bus"),
        RocketPart("Crew Capsule", "nose", dry_mass_kg=5_500.0, length_m=5.0, diameter_m=3.8,
                   description="Pressurised crew command module"),
        RocketPart("Payload Fairing", "nose", dry_mass_kg=2_200.0, length_m=11.0, diameter_m=5.2,
                   description="Aerodynamic composite payload shroud"),
    ),
    "tank": (
        RocketPart("Light Sounding Tank", "tank", dry_mass_kg=2_500.0, propellant_mass_kg=28_000.0,
                   length_m=14.0, diameter_m=2.4, description="Compact suborbital / smallsat stage"),
        RocketPart("Medium Orbital Tank", "tank", dry_mass_kg=18_000.0, propellant_mass_kg=360_000.0,
                   length_m=42.0, diameter_m=3.7, description="Orbital-class cryo/kerolox core"),
        RocketPart("Heavy Lift Tank", "tank", dry_mass_kg=68_000.0, propellant_mass_kg=1_150_000.0,
                   length_m=62.0, diameter_m=8.4, description="Super-heavy deep-space core stage"),
    ),
    "engine": (
        RocketPart("High-Isp Vacuum Engine", "engine", dry_mass_kg=1_400.0, length_m=3.4, diameter_m=2.2,
                   thrust_vac_n=980_000.0, isp_vac_s=380.0, isp_sl_s=260.0,
                   description="High efficiency hydrolox/methalox upper bell"),
        RocketPart("Medium Kerolox Lifter", "engine", dry_mass_kg=5_200.0, length_m=4.5, diameter_m=3.7,
                   thrust_vac_n=7_600_000.0, isp_vac_s=312.0, isp_sl_s=282.0,
                   description="9-nozzle sea-level kerolox booster cluster"),
        RocketPart("Heavy Booster Cluster", "engine", dry_mass_kg=14_500.0, length_m=6.0, diameter_m=8.4,
                   thrust_vac_n=24_000_000.0, isp_vac_s=330.0, isp_sl_s=295.0,
                   description="Sustained heavy-lift main propulsion array"),
    ),
    "booster": (
        RocketPart("None", "booster", dry_mass_kg=0.0, propellant_mass_kg=0.0,
                   thrust_vac_n=0.0, isp_vac_s=0.0, isp_sl_s=0.0,
                   description="Single-stick core only"),
        RocketPart("2x Solid Strap-On Boosters", "booster", dry_mass_kg=64_000.0,
                   propellant_mass_kg=540_000.0, length_m=36.0, diameter_m=3.1,
                   thrust_vac_n=14_200_000.0, isp_vac_s=268.0, isp_sl_s=242.0,
                   description="Twin high-thrust solid rocket strap-ons"),
        RocketPart("2x Liquid Side Boosters", "booster", dry_mass_kg=42_000.0,
                   propellant_mass_kg=760_000.0, length_m=44.0, diameter_m=3.7,
                   thrust_vac_n=15_200_000.0, isp_vac_s=310.0, isp_sl_s=282.0,
                   description="Twin reusable liquid-propellant side cores"),
    ),
    "fins": (
        RocketPart("None", "fins", dry_mass_kg=0.0, description="Clean hull (gimbal-only control)"),
        RocketPart("Delta Fins", "fins", dry_mass_kg=650.0, description="Swept aerodynamic tail fins"),
        RocketPart("Grid Fins", "fins", dry_mass_kg=950.0, description="Upper-stage titanium grid control fins"),
    ),
}


def get_part(category: str, name: str) -> RocketPart:
    """Look up a RocketPart by category and name (case-insensitive fallback)."""
    if category not in PART_CATALOG:
        raise RocketSpecError(f"unknown part category: {category!r}")
    parts = PART_CATALOG[category]
    for p in parts:
        if p.name == name:
            return p
    low = str(name).strip().lower()
    for p in parts:
        if p.name.lower() == low:
            return p
    valid = ", ".join(p.name for p in parts)
    raise RocketSpecError(f"unknown {category} part {name!r} (valid: {valid})")


def _num(key: str, value: Any, allow_zero: bool = False) -> float:
    """Coerce to a finite float (> 0, or >= 0 when allow_zero=True), else raise."""
    if isinstance(value, bool) or value is None:
        raise RocketSpecError(f"{key}: expected a number, got {value!r}")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise RocketSpecError(f"{key}: {value!r} is not a number") from None
    if not math.isfinite(x):
        raise RocketSpecError(f"{key}: must be finite (no NaN/inf)")
    if allow_zero:
        if x < 0.0:
            raise RocketSpecError(f"{key}: must be >= 0 (got {x:g})")
    else:
        if x <= 0.0:
            raise RocketSpecError(f"{key}: must be > 0 (got {x:g})")
    return x


def _derive_ref_area(diameter_m: float) -> float:
    return math.pi * (diameter_m / 2.0) ** 2


def _derive_inertia(wet_mass: float, length_m: float, diameter_m: float
                    ) -> Tuple[float, float, float]:
    """Solid uniform cylinder, axis along body-x (roll axis), at launch mass."""
    r = diameter_m / 2.0
    ixx = 0.5 * wet_mass * r * r
    iyy = wet_mass * (3.0 * r * r + length_m ** 2) / 12.0
    return (ixx, iyy, iyy)


@dataclass
class RocketSpec:
    name: str
    dry_mass_kg: float
    propellant_mass_kg: float
    length_m: float
    diameter_m: float
    max_thrust_n: float
    isp_s: float                                   # vacuum Isp
    # Optional / derived (None -> auto-filled in __post_init__)
    isp_sl_s: Optional[float] = None
    ref_area_m2: Optional[float] = None
    inertia_diag_kgm2: Optional[Tuple[float, float, float]] = None
    cd: float = DEFAULT_CD
    max_gimbal_deg: float = DEFAULT_MAX_GIMBAL_DEG
    # Visual & modular part metadata (default cleanly to "triangle")
    visual_style: str = "triangle"
    hull_theme: Optional[str] = None
    nose_part: Optional[str] = None
    tank_part: Optional[str] = None
    engine_part: Optional[str] = None
    booster_part: Optional[str] = None
    fins_part: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise RocketSpecError("name: must be a non-empty string")
        self.name = self.name.strip()
        for k in _CORE_POSITIVE:
            setattr(self, k, _num(k, getattr(self, k), allow_zero=False))
        for k in _CORE_NONNEG:
            setattr(self, k, _num(k, getattr(self, k), allow_zero=True))
        self.cd = _num("cd", self.cd)
        self.max_gimbal_deg = _num("max_gimbal_deg", self.max_gimbal_deg)

        self.isp_sl_s = (_num("isp_sl_s", self.isp_sl_s) if self.isp_sl_s is not None
                         else self.isp_s * DEFAULT_SL_ISP_FRACTION)
        self.ref_area_m2 = (_num("ref_area_m2", self.ref_area_m2)
                            if self.ref_area_m2 is not None
                            else _derive_ref_area(self.diameter_m))

        if self.inertia_diag_kgm2 is None:
            self.inertia_diag_kgm2 = _derive_inertia(
                self.wet_mass_kg, self.length_m, self.diameter_m)
        else:
            try:
                vals = list(self.inertia_diag_kgm2)
            except TypeError:
                raise RocketSpecError("inertia_diag_kgm2: expected 3 numbers") from None
            if len(vals) != 3:
                raise RocketSpecError("inertia_diag_kgm2: expected exactly 3 numbers")
            self.inertia_diag_kgm2 = tuple(
                _num(f"inertia_diag_kgm2[{i}]", v) for i, v in enumerate(vals))

        # Normalize visual style / hull theme
        style = (self.visual_style or self.hull_theme or "triangle").strip().lower()
        if style not in VALID_VISUAL_STYLES:
            raise RocketSpecError(
                f"visual_style: expected one of {VALID_VISUAL_STYLES}, got {self.visual_style!r}"
            )
        self.visual_style = style
        if self.hull_theme is None:
            self.hull_theme = style
        else:
            ht = str(self.hull_theme).strip().lower()
            if ht not in VALID_VISUAL_STYLES:
                raise RocketSpecError(
                    f"hull_theme: expected one of {VALID_VISUAL_STYLES}, got {self.hull_theme!r}"
                )
            self.hull_theme = ht

        for pk in ("nose_part", "tank_part", "engine_part", "booster_part", "fins_part"):
            val = getattr(self, pk)
            if val is not None:
                sval = str(val).strip()
                setattr(self, pk, sval if sval else None)

    # ---- performance metrics ---------------------------------------------
    @property
    def wet_mass_kg(self) -> float:
        return self.dry_mass_kg + self.propellant_mass_kg

    @property
    def thrust_to_weight(self) -> float:
        return self.max_thrust_n / (self.wet_mass_kg * STD_G0)

    @property
    def delta_v_m_s(self) -> float:
        """Ideal Tsiolkovsky delta-v [m/s]: Isp * g0 * ln(m_wet / m_dry)."""
        if self.propellant_mass_kg <= 0.0 or self.dry_mass_kg <= 0.0:
            return 0.0
        return self.isp_s * STD_G0 * math.log(self.wet_mass_kg / self.dry_mass_kg)

    @property
    def is_launchable(self) -> bool:
        return self.propellant_mass_kg > 0.0 and self.max_thrust_n > 0.0 and self.thrust_to_weight > 1.0

    # ---- part builder ----------------------------------------------------
    @classmethod
    def from_parts(
        cls,
        nose_part: str = "Payload Fairing",
        tank_part: str = "Medium Orbital Tank",
        engine_part: str = "Medium Kerolox Lifter",
        booster_part: str = "None",
        fins_part: str = "None",
        *,
        name: str = "Custom Rocket",
        visual_style: str = "spacex",
        hull_theme: Optional[str] = None,
    ) -> "RocketSpec":
        """Assemble a validated RocketSpec from modular catalog parts."""
        nose = get_part("nose", nose_part)
        tank = get_part("tank", tank_part)
        engine = get_part("engine", engine_part)
        booster = get_part("booster", booster_part)
        fins = get_part("fins", fins_part)

        dry_mass = nose.dry_mass_kg + tank.dry_mass_kg + engine.dry_mass_kg + booster.dry_mass_kg + fins.dry_mass_kg
        prop_mass = tank.propellant_mass_kg + booster.propellant_mass_kg
        length = nose.length_m + tank.length_m + engine.length_m
        diameter = max(nose.diameter_m, tank.diameter_m, engine.diameter_m)
        thrust_vac = engine.thrust_vac_n + booster.thrust_vac_n

        # Thrust-weighted effective Isp (exact mass-flow combination)
        mdot_vac = (engine.thrust_vac_n / engine.isp_vac_s if engine.isp_vac_s > 0 else 0.0) + (
            booster.thrust_vac_n / booster.isp_vac_s if booster.isp_vac_s > 0 else 0.0
        )
        isp_vac = (thrust_vac / mdot_vac) if mdot_vac > 0 else max(engine.isp_vac_s, 1.0)

        mdot_sl = (engine.thrust_vac_n / engine.isp_sl_s if engine.isp_sl_s > 0 else 0.0) + (
            booster.thrust_vac_n / booster.isp_sl_s if booster.isp_sl_s > 0 else 0.0
        )
        isp_sl = (thrust_vac / mdot_sl) if mdot_sl > 0 else max(engine.isp_sl_s, 1.0)

        eff_style = (hull_theme or visual_style or "spacex").strip().lower()
        return cls(
            name=name,
            dry_mass_kg=dry_mass,
            propellant_mass_kg=prop_mass,
            length_m=length,
            diameter_m=diameter,
            max_thrust_n=thrust_vac,
            isp_s=isp_vac,
            isp_sl_s=isp_sl,
            visual_style=eff_style,
            hull_theme=eff_style,
            nose_part=nose.name,
            tank_part=tank.name,
            engine_part=engine.name,
            booster_part=booster.name,
            fins_part=fins.name,
        )

    # ---- construction ----------------------------------------------------
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RocketSpec":
        if not isinstance(data, dict):
            raise RocketSpecError("spec must be a key/value table")
        unknown = set(data) - _ALL_KEYS
        if unknown:
            raise RocketSpecError(f"unknown field(s): {', '.join(sorted(unknown))}")
        missing = [k for k in ("name", *_CORE_NUMERIC) if k not in data]
        if missing:
            raise RocketSpecError(f"missing required field(s): {', '.join(missing)}")
        return cls(**data)

    @classmethod
    def from_file(cls, path) -> "RocketSpec":
        """Load a .json or .toml spec. Raises RocketSpecError on any problem."""
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix not in (".json", ".toml"):
            raise RocketSpecError(f"{p.name}: unsupported type (use .json or .toml)")
        try:
            if suffix == ".json":
                data = json.loads(p.read_text(encoding="utf-8"))
            else:
                if tomllib is None:
                    raise RocketSpecError("TOML needs Python 3.11+ (or `pip install tomli`)")
                data = tomllib.loads(p.read_text(encoding="utf-8"))
        except RocketSpecError:
            raise
        except (OSError, UnicodeDecodeError) as e:
            raise RocketSpecError(f"{p.name}: cannot read file ({e})") from None
        except ValueError as e:  # JSONDecodeError and TOMLDecodeError subclass ValueError
            raise RocketSpecError(f"{p.name}: malformed file ({e})") from None

        if isinstance(data, dict) and isinstance(data.get("rocket"), dict):
            data = data["rocket"]
        try:
            return cls.from_dict(data)
        except RocketSpecError as e:
            raise RocketSpecError(f"{p.name}: {e}") from None

    # ---- persistence -----------------------------------------------------
    def _export_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"name": self.name}
        out.update({k: getattr(self, k) for k in _CORE_NUMERIC})
        out["isp_sl_s"] = self.isp_sl_s
        out["cd"] = self.cd
        out["max_gimbal_deg"] = self.max_gimbal_deg
        if not math.isclose(self.ref_area_m2, _derive_ref_area(self.diameter_m), rel_tol=1e-9):
            out["ref_area_m2"] = self.ref_area_m2
        default_i = _derive_inertia(self.wet_mass_kg, self.length_m, self.diameter_m)
        if not all(math.isclose(a, b, rel_tol=1e-9)
                   for a, b in zip(self.inertia_diag_kgm2, default_i)):
            out["inertia_diag_kgm2"] = list(self.inertia_diag_kgm2)
        if self.visual_style != "triangle":
            out["visual_style"] = self.visual_style
            out["hull_theme"] = self.hull_theme
        for pk in ("nose_part", "tank_part", "engine_part", "booster_part", "fins_part"):
            val = getattr(self, pk)
            if val is not None:
                out[pk] = val
        return out

    def to_json(self, path) -> Path:
        """Write a reusable JSON spec."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self._export_dict(), indent=2) + "\n", encoding="utf-8")
        return p

    def to_toml(self, path) -> Path:
        """Write a reusable TOML spec."""
        out = self._export_dict()
        lines: List[str] = []
        for k, v in out.items():
            if isinstance(v, str):
                escaped = v.replace("\\", "\\\\").replace('"', '\\"')
                lines.append(f'{k} = "{escaped}"')
            elif isinstance(v, list):
                items = ", ".join(repr(float(x)) for x in v)
                lines.append(f"{k} = [{items}]")
            else:
                lines.append(f"{k} = {float(v)!r}")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p


def spec_from_parts(
    nose_part: str = "Payload Fairing",
    tank_part: str = "Medium Orbital Tank",
    engine_part: str = "Medium Kerolox Lifter",
    booster_part: str = "None",
    fins_part: str = "None",
    *,
    name: str = "Custom Rocket",
    visual_style: str = "spacex",
) -> RocketSpec:
    """Module-level convenience helper wrapping RocketSpec.from_parts."""
    return RocketSpec.from_parts(
        nose_part=nose_part,
        tank_part=tank_part,
        engine_part=engine_part,
        booster_part=booster_part,
        fins_part=fins_part,
        name=name,
        visual_style=visual_style,
    )


# Pre-filled values (as strings) for the manual-entry form.
CUSTOM_DEFAULTS: Dict[str, str] = {
    "name": "Custom Rocket",
    "dry_mass_kg": "25400.0",
    "propellant_mass_kg": "360000.0",
    "length_m": "57.5",
    "diameter_m": "5.2",
    "max_thrust_n": "7600000.0",
    "isp_s": "312.0",
}

# Wet mass / thrust / Isp match the v2.0.0 presets exactly.
# Dry/propellant split, length and diameter are placeholders.
PRESETS: Dict[str, RocketSpec] = {
    "lunar": RocketSpec("Lunar", 90_000.0, 360_000.0, 60.0, 5.0,
                        3500e3, 380.0, isp_sl_s=310.0),
    "inner": RocketSpec("Inner", 150_000.0, 750_000.0, 80.0, 8.0,
                        9500e3, 320.0, isp_sl_s=290.0),
    "outer": RocketSpec("Outer", 300_000.0, 1_700_000.0, 110.0, 10.0,
                        1800.0, 10000.0, isp_sl_s=8000.0),
}