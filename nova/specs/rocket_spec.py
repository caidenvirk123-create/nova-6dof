"""
Rocket specification: part catalog, live spec derivation, validation & file I/O.

Core inputs are required and must be finite and >= 0 (or > 0 for structural
dimensions/dry mass/Isp). Derived quantities (reference area, cylinder inertia,
launch TWR, Tsiolkovsky delta-v) are computed automatically unless overridden.

v3.0.0 (aeroelastic Stage 1) adds an optional structural layer: per-segment
cross-section / material properties, modal damping and the x_IMU / x_nozzle
station markers. Axial coordinate x runs aft -> fore: x = 0 is the nozzle
plane, x = L (= length_m) is the nose tip. Everything structural is optional;
a v2.1.0 spec file loads, behaves and re-exports exactly as before.
"""
from __future__ import annotations

import bisect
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
_STRUCTURAL_KEYS = (
    "wall_thickness_m",
    "youngs_modulus_pa",
    "material_density_kg_m3",
    "modal_damping_ratio",
    "x_imu_norm",
    "x_nozzle_norm",
)
_SEGMENT_KEYS = (
    "name",
    "length_m",
    "outer_radius_m",
    "wall_thickness_m",
    "youngs_modulus_pa",
    "material_density_kg_m3",
    "dry_mass_kg",
    "propellant_mass_kg",
)
_ALL_KEYS = {"name", "inertia_diag_kgm2", *_CORE_NUMERIC, *_OPTIONAL_NUMERIC, *_VISUAL_STR_KEYS,
             *_STRUCTURAL_KEYS, "structure_segments"}

VALID_VISUAL_STYLES: Tuple[str, ...] = ("triangle", "spacex", "nasa")
VISUAL_STYLE_LABELS: Dict[str, str] = {
    "triangle": "Default White Triangle",
    "spacex": "SpaceX / Falcon Style",
    "nasa": "NASA / SLS Style",
}

DEFAULT_SL_ISP_FRACTION = 0.85   # sea-level Isp as a fraction of vacuum Isp
DEFAULT_CD = 0.3
DEFAULT_MAX_GIMBAL_DEG = 5.0

# Structural defaults (v3.0.0): generic aerospace aluminium alloy
# (Al-Li 2195 is ~76 GPa / 2710 kg/m^3; 70 GPa / 2700 is the conservative round number).
DEFAULT_YOUNGS_MODULUS_PA = 70.0e9
DEFAULT_MATERIAL_DENSITY_KG_M3 = 2700.0
DEFAULT_MODAL_DAMPING_RATIO = 0.015     # structural damping, typical launch-vehicle 0.01-0.02
DEFAULT_X_IMU_NORM = 0.8                # avionics bay, forward of the tank section
DEFAULT_X_NOZZLE_NORM = 0.0             # gimbal / nozzle plane at the aft end
DEFAULT_SHELL_MASS_FRACTION = 0.6       # load-bearing shell share of a segment's dry mass
_STRUCT_RTOL = 1e-6                     # length / mass reconciliation tolerance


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


# ---------------------------------------------------------------------------
# Structural cross-section helpers (v3.0.0)
# ---------------------------------------------------------------------------

def annulus_area(outer_radius_m: float, wall_thickness_m: float) -> float:
    """Exact tube area A = pi (R^2 - r_i^2), r_i = R - t. t >= R degenerates to a solid disc."""
    ro = outer_radius_m
    ri = max(ro - wall_thickness_m, 0.0)
    return math.pi * (ro * ro - ri * ri)


def annulus_second_moment(outer_radius_m: float, wall_thickness_m: float) -> float:
    """Exact bending second moment I = (pi/4)(R^4 - r_i^4) [m^4]; thin-wall limit ~ pi R^3 t."""
    ro = outer_radius_m
    ri = max(ro - wall_thickness_m, 0.0)
    return 0.25 * math.pi * (ro ** 4 - ri ** 4)


def default_wall_thickness(outer_radius_m: float, length_m: float, dry_mass_kg: float,
                           density_kg_m3: float,
                           shell_fraction: float = DEFAULT_SHELL_MASS_FRACTION) -> float:
    """
    Wall thickness whose shell mass is `shell_fraction` of the segment dry mass.

    Solves rho * pi * (R^2 - r_i^2) * l = f * m_dry for t = R - r_i (exact annulus, in the
    cancellation-free form t = a / (R + sqrt(R^2 - a)) with a = R^2 - r_i^2). Keeps stiffness
    consistent with the mass budget; saturates at a solid disc (t = R).
    """
    a = shell_fraction * dry_mass_kg / (density_kg_m3 * math.pi * length_m)
    r2 = outer_radius_m * outer_radius_m
    if a >= r2:
        return outer_radius_m
    return a / (outer_radius_m + math.sqrt(r2 - a))


@dataclass(frozen=True)
class StructuralSegment:
    """
    One axial slice of the airframe with constant cross-section and material.

    dry_mass_kg / propellant_mass_kg are the TOTAL masses carried by the slice (shell +
    equipment + any attached strap-ons), smeared uniformly along it. The load-bearing shell
    (rho * A * l) is only part of dry_mass_kg and is what sets stiffness; it must fit inside it.
    """
    name: str
    length_m: float
    outer_radius_m: float
    wall_thickness_m: float
    youngs_modulus_pa: float
    material_density_kg_m3: float
    dry_mass_kg: float
    propellant_mass_kg: float = 0.0

    def __post_init__(self) -> None:
        tag = f"segment {self.name!r}"
        for k in ("length_m", "outer_radius_m", "wall_thickness_m", "youngs_modulus_pa",
                  "material_density_kg_m3", "dry_mass_kg"):
            object.__setattr__(self, k, _num(f"{tag}.{k}", getattr(self, k)))
        object.__setattr__(self, "propellant_mass_kg",
                           _num(f"{tag}.propellant_mass_kg", self.propellant_mass_kg, allow_zero=True))
        # solid / degenerate: the wall cannot be thicker than the radius
        object.__setattr__(self, "wall_thickness_m", min(self.wall_thickness_m, self.outer_radius_m))
        if self.shell_mass_kg > self.dry_mass_kg * (1.0 + 1e-9):
            raise RocketSpecError(
                f"{tag}: shell mass {self.shell_mass_kg:g} kg exceeds the segment dry mass "
                f"{self.dry_mass_kg:g} kg (reduce wall_thickness_m / radius or raise dry mass)")

    @property
    def inner_radius_m(self) -> float:
        return self.outer_radius_m - self.wall_thickness_m

    @property
    def area_m2(self) -> float:
        return annulus_area(self.outer_radius_m, self.wall_thickness_m)

    @property
    def second_moment_m4(self) -> float:
        return annulus_second_moment(self.outer_radius_m, self.wall_thickness_m)

    @property
    def ei_n_m2(self) -> float:
        """Bending stiffness E I [N m^2]."""
        return self.youngs_modulus_pa * self.second_moment_m4

    @property
    def shell_mu_kg_m(self) -> float:
        """Structural-shell linear mass rho A [kg/m] (NOT the dynamic mass: see mu_dry/mu_prop)."""
        return self.material_density_kg_m3 * self.area_m2

    @property
    def shell_mass_kg(self) -> float:
        return self.shell_mu_kg_m * self.length_m

    @property
    def mu_dry_kg_m(self) -> float:
        return self.dry_mass_kg / self.length_m

    @property
    def mu_prop_kg_m(self) -> float:
        return self.propellant_mass_kg / self.length_m

    def as_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in _SEGMENT_KEYS}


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
    # Structural / aeroelastic layer (v3.0.0). x_*_norm are fractions of length_m measured
    # from the aft end; None -> defaults filled in __post_init__.
    wall_thickness_m: Optional[float] = None       # None -> derived per segment from mass budget
    youngs_modulus_pa: float = DEFAULT_YOUNGS_MODULUS_PA
    material_density_kg_m3: float = DEFAULT_MATERIAL_DENSITY_KG_M3
    modal_damping_ratio: float = DEFAULT_MODAL_DAMPING_RATIO
    x_imu_norm: Optional[float] = None
    x_nozzle_norm: Optional[float] = None
    # Explicit aft->fore layout (list of dicts or StructuralSegment); None -> derived
    structure_segments: Optional[Tuple[StructuralSegment, ...]] = None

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

        # Structural layer (v3.0.0)
        if self.wall_thickness_m is not None:
            self.wall_thickness_m = _num("wall_thickness_m", self.wall_thickness_m)
        self.youngs_modulus_pa = _num("youngs_modulus_pa", self.youngs_modulus_pa)
        self.material_density_kg_m3 = _num("material_density_kg_m3", self.material_density_kg_m3)
        self.modal_damping_ratio = _num("modal_damping_ratio", self.modal_damping_ratio,
                                        allow_zero=True)
        if self.modal_damping_ratio >= 1.0:
            raise RocketSpecError(
                f"modal_damping_ratio: must be in [0, 1) (got {self.modal_damping_ratio:g})")
        self.x_imu_norm = self._station("x_imu_norm", self.x_imu_norm, DEFAULT_X_IMU_NORM)
        self.x_nozzle_norm = self._station("x_nozzle_norm", self.x_nozzle_norm,
                                           DEFAULT_X_NOZZLE_NORM)
        self._coerce_structure_segments()
        self.axial_segments()          # fail at construction, not at first beam build

    @staticmethod
    def _station(key: str, value: Optional[float], default: float) -> float:
        if value is None:
            return default
        x = _num(key, value, allow_zero=True)
        if x > 1.0:
            raise RocketSpecError(f"{key}: normalised station must be in [0, 1] (got {x:g})")
        return x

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

    # ---- structural layer (v3.0.0) ---------------------------------------
    def _make_segment(self, name: str, length_m: float, outer_radius_m: float,
                      dry_mass_kg: float, propellant_mass_kg: float = 0.0, *,
                      wall_thickness_m: Optional[float] = None,
                      youngs_modulus_pa: Optional[float] = None,
                      material_density_kg_m3: Optional[float] = None,
                      core_dry_mass_kg: Optional[float] = None) -> StructuralSegment:
        """Resolve spec-level defaults into a concrete segment (core_dry_mass_kg sizes the wall)."""
        tag = f"segment {name!r}"
        length_m = _num(f"{tag}.length_m", length_m)
        outer_radius_m = _num(f"{tag}.outer_radius_m", outer_radius_m)
        dry_mass_kg = _num(f"{tag}.dry_mass_kg", dry_mass_kg)
        e_pa = self.youngs_modulus_pa if youngs_modulus_pa is None else youngs_modulus_pa
        rho = self.material_density_kg_m3 if material_density_kg_m3 is None else material_density_kg_m3
        rho = _num(f"{tag}.material_density_kg_m3", rho)
        t = self.wall_thickness_m if wall_thickness_m is None else wall_thickness_m
        if t is None:
            basis = dry_mass_kg if core_dry_mass_kg is None else core_dry_mass_kg
            t = default_wall_thickness(outer_radius_m, length_m, basis, rho)
        return StructuralSegment(name, length_m, outer_radius_m, t, e_pa, rho,
                                 dry_mass_kg, propellant_mass_kg)

    def _coerce_structure_segments(self) -> None:
        """Turn user-supplied dicts into StructuralSegments and reconcile with the spec totals."""
        segs = self.structure_segments
        if segs is None:
            return
        if isinstance(segs, (str, bytes, dict)) or not hasattr(segs, "__iter__"):
            raise RocketSpecError("structure_segments: expected a list of segment tables")
        out: List[StructuralSegment] = []
        for i, s in enumerate(segs):
            if isinstance(s, StructuralSegment):
                out.append(s)
                continue
            if not isinstance(s, dict):
                raise RocketSpecError(f"structure_segments[{i}]: expected a table, got {type(s).__name__}")
            unknown = set(s) - set(_SEGMENT_KEYS)
            if unknown:
                raise RocketSpecError(
                    f"structure_segments[{i}]: unknown field(s): {', '.join(sorted(unknown))}")
            missing = [k for k in ("length_m", "outer_radius_m", "dry_mass_kg") if k not in s]
            if missing:
                raise RocketSpecError(
                    f"structure_segments[{i}]: missing required field(s): {', '.join(missing)}")
            try:
                out.append(self._make_segment(
                    str(s.get("name", f"segment_{i}")), s["length_m"], s["outer_radius_m"],
                    s["dry_mass_kg"], s.get("propellant_mass_kg", 0.0),
                    wall_thickness_m=s.get("wall_thickness_m"),
                    youngs_modulus_pa=s.get("youngs_modulus_pa"),
                    material_density_kg_m3=s.get("material_density_kg_m3")))
            except RocketSpecError as e:
                raise RocketSpecError(f"structure_segments[{i}]: {e}") from None
        if not out:
            raise RocketSpecError("structure_segments: must contain at least one segment")
        for what, got, want in (
                ("length", sum(g.length_m for g in out), self.length_m),
                ("dry mass", sum(g.dry_mass_kg for g in out), self.dry_mass_kg),
                ("propellant mass", sum(g.propellant_mass_kg for g in out), self.propellant_mass_kg)):
            if not math.isclose(got, want, rel_tol=_STRUCT_RTOL, abs_tol=0.0):
                raise RocketSpecError(
                    f"structure_segments: total {what} {got:g} does not match the spec ({want:g})")
        self.structure_segments = tuple(out)

    def _segments_from_parts(self) -> Optional[Tuple[StructuralSegment, ...]]:
        """
        Catalog-derived stack (engine | tank | nose, aft -> fore), or None when the part names are
        missing/unknown or the catalog totals no longer match this spec's length / masses.

        Fins mass is lumped into the aft (engine) segment. Strap-on boosters add their mass,
        smeared over [0, min(booster length, L)], but NO bending stiffness (they are attached at
        a few points, so ignoring their EI is the conservative choice); cores are split at the
        booster top so every segment keeps uniform properties.
        """
        if self.nose_part is None or self.tank_part is None or self.engine_part is None:
            return None
        try:
            nose = get_part("nose", self.nose_part)
            tank = get_part("tank", self.tank_part)
            engine = get_part("engine", self.engine_part)
            booster = get_part("booster", self.booster_part or "None")
            fins = get_part("fins", self.fins_part or "None")
        except RocketSpecError:
            return None
        totals = (
            (nose.dry_mass_kg + tank.dry_mass_kg + engine.dry_mass_kg + booster.dry_mass_kg
             + fins.dry_mass_kg, self.dry_mass_kg),
            (tank.propellant_mass_kg + booster.propellant_mass_kg, self.propellant_mass_kg),
            (nose.length_m + tank.length_m + engine.length_m, self.length_m),
        )
        if not all(math.isclose(a, b, rel_tol=_STRUCT_RTOL, abs_tol=0.0) for a, b in totals):
            return None

        core: List[Tuple[RocketPart, float, float, float, float]] = []   # part, x0, x1, dry, prop
        x = 0.0
        for part, dry in ((engine, engine.dry_mass_kg + fins.dry_mass_kg),
                          (tank, tank.dry_mass_kg), (nose, nose.dry_mass_kg)):
            core.append((part, x, x + part.length_m, dry, part.propellant_mass_kg))
            x += part.length_m
        x_top = x
        has_boost = booster.dry_mass_kg > 0.0 or booster.propellant_mass_kg > 0.0
        x_b = min(booster.length_m, x_top) if has_boost else 0.0
        if has_boost and x_b <= 0.0:
            return None

        cuts = sorted([0.0, *(c[2] for c in core), *([x_b] if has_boost else [])])
        edges = [cuts[0]]
        for c in cuts[1:]:
            if c - edges[-1] > 1e-9 * x_top:
                edges.append(c)
        edges[-1] = x_top

        segs: List[StructuralSegment] = []
        for a, b in zip(edges[:-1], edges[1:]):
            mid = 0.5 * (a + b)
            part, x0, x1, dry_kg, prop_kg = next(c for c in core if c[1] <= mid < c[2])
            share = (b - a) / (x1 - x0)
            core_dry, dry, prop = dry_kg * share, dry_kg * share, prop_kg * share
            if has_boost and mid < x_b:
                dry += booster.dry_mass_kg * (b - a) / x_b
                prop += booster.propellant_mass_kg * (b - a) / x_b
            segs.append(self._make_segment(part.name, b - a, 0.5 * part.diameter_m, dry, prop,
                                           core_dry_mass_kg=core_dry))
        return tuple(segs)

    def axial_segments(self) -> Tuple[StructuralSegment, ...]:
        """
        Airframe layout, aft -> fore, with sum(length) == length_m and sum(masses) equal to the
        spec's dry / propellant mass. Priority: explicit `structure_segments`, then the part
        catalog stack (if it reproduces this spec), then one uniform tube of diameter_m.
        """
        if self.structure_segments is not None:
            return self.structure_segments
        segs = self._segments_from_parts()
        if segs is not None:
            return segs
        return (self._make_segment("airframe", self.length_m, 0.5 * self.diameter_m,
                                   self.dry_mass_kg, self.propellant_mass_kg),)

    def segment_edges_m(self) -> Tuple[float, ...]:
        """Segment boundaries [0, x_1, ..., L] measured from the nozzle plane [m]."""
        edges = [0.0]
        for s in self.axial_segments():
            edges.append(edges[-1] + s.length_m)
        edges[-1] = self.length_m        # remove accumulated round-off at the nose tip
        return tuple(edges)

    def segment_at(self, x_m: float) -> StructuralSegment:
        """Segment containing station x (right-continuous at interior boundaries)."""
        x = _num("x_m", x_m, allow_zero=True)
        if x > self.length_m * (1.0 + 1e-12):
            raise RocketSpecError(f"x_m: {x:g} is beyond the vehicle length {self.length_m:g}")
        segs = self.axial_segments()
        i = bisect.bisect_right(self.segment_edges_m()[1:-1], x)
        return segs[min(i, len(segs) - 1)]

    def ei_at(self, x_m: float) -> float:
        """Bending stiffness E I (x) [N m^2]."""
        return self.segment_at(x_m).ei_n_m2

    def mu_at(self, x_m: float, prop_fraction: float = 1.0) -> float:
        """Dynamic linear mass mu(x) = mu_dry + f * mu_prop [kg/m] (shell + equipment + propellant)."""
        s = self.segment_at(x_m)
        return s.mu_dry_kg_m + prop_fraction * s.mu_prop_kg_m

    @property
    def x_imu_m(self) -> float:
        return self.x_imu_norm * self.length_m

    @property
    def x_nozzle_m(self) -> float:
        return self.x_nozzle_norm * self.length_m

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
        structural: Optional[Dict[str, Any]] = None,
    ) -> "RocketSpec":
        """Assemble a validated RocketSpec from modular catalog parts.

        `structural` optionally forwards v3.0.0 structural fields (wall_thickness_m,
        youngs_modulus_pa, material_density_kg_m3, modal_damping_ratio, x_imu_norm,
        x_nozzle_norm, structure_segments).
        """
        extra = dict(structural or {})
        bad = set(extra) - set(_STRUCTURAL_KEYS) - {"structure_segments"}
        if bad:
            raise RocketSpecError(f"unknown structural field(s): {', '.join(sorted(bad))}")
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
            **extra,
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
        # Structural layer: emitted only when it differs from the defaults, so a v2.1.0
        # spec round-trips to a byte-identical v2.1.0 file.
        if self.wall_thickness_m is not None:
            out["wall_thickness_m"] = self.wall_thickness_m
        if self.youngs_modulus_pa != DEFAULT_YOUNGS_MODULUS_PA:
            out["youngs_modulus_pa"] = self.youngs_modulus_pa
        if self.material_density_kg_m3 != DEFAULT_MATERIAL_DENSITY_KG_M3:
            out["material_density_kg_m3"] = self.material_density_kg_m3
        if self.modal_damping_ratio != DEFAULT_MODAL_DAMPING_RATIO:
            out["modal_damping_ratio"] = self.modal_damping_ratio
        if self.x_imu_norm != DEFAULT_X_IMU_NORM:
            out["x_imu_norm"] = self.x_imu_norm
        if self.x_nozzle_norm != DEFAULT_X_NOZZLE_NORM:
            out["x_nozzle_norm"] = self.x_nozzle_norm
        if self.structure_segments is not None:
            out["structure_segments"] = [s.as_dict() for s in self.structure_segments]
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
        tables = out.pop("structure_segments", [])

        def _toml_line(k: str, v: Any) -> str:
            if isinstance(v, str):
                escaped = v.replace("\\", "\\\\").replace('"', '\\"')
                return f'{k} = "{escaped}"'
            if isinstance(v, list):
                items = ", ".join(repr(float(x)) for x in v)
                return f"{k} = [{items}]"
            return f"{k} = {float(v)!r}"

        lines: List[str] = [_toml_line(k, v) for k, v in out.items()]
        for seg in tables:                      # arrays of tables must follow all scalar keys
            lines.append("")
            lines.append("[[structure_segments]]")
            lines.extend(_toml_line(k, v) for k, v in seg.items())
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
    structural: Optional[Dict[str, Any]] = None,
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
        structural=structural,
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