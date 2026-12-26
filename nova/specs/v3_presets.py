"""
nova.specs.v3_presets
=====================
v3.0.0 flexible-airframe launch scenarios (Stage 4).

Every number marked PLACEHOLDER / UNTUNED is a starting value, not a calibrated result:

* ``CN_ALPHA_AREA_M2`` / ``X_CP_FRAC``  - normal-force slope and CP of the distributed load. They are
  an INDEPENDENT model from ``compute_aero`` (see aeroelastic.py): calibrate both to the same vehicle.
* SAS gains / TVC gain - hand-estimated, never closed-loop tuned against these beams. The
  notch-vs-bypass contrast (HUD key N, regression test 2) depends on them.

Scenario geometry
-----------------
main.py currently starts the vehicle at 150 km on a circular-orbit velocity. A Max-Q ascent needs
the atmosphere, so a ``FlexScenario`` supplies its own mid-ascent initial condition (altitude,
speed, small gust tilt, remaining propellant). ``ascent_initial_vectors`` assumes the identity
attitude quaternion: body +X = ECI +x (local vertical at the launch point), body +Z = ECI +z. A
tilt of the velocity toward +z is therefore a PITCH-plane angle of attack, which is the only
plane the v3 beam model bends in. NOTE the launch-point thrust-to-weight of this start is ~4, so
the vehicle accelerates hard: "Max-Q" here means "q is near its peak within the first seconds",
not a calibrated trajectory.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import numpy as np

from nova.guidance.notch_filter import NotchFilterConfig
from nova.guidance.sas import (
    SASAxisConfig, SASConfig, SASTVCConfig, StabilityAugmentationSystem,
)
from nova.specs.rocket_spec import RocketSpec
from nova.structural.aeroelastic import (
    AeroLoadModel, AeroelasticConfig, FlexCoupler, FlexModeTable,
    StructuralLimits, StructuralSections, DEFAULT_SAFETY_FACTOR, DEFAULT_YIELD_STRESS_PA,
)
from nova.structural.beam_model import FreeFreeBeam

__all__ = [
    "FlexScenario", "FlexRuntime", "V3_SCENARIOS", "build_flex_spec", "build_flex_config",
    "build_flex_sas", "build_flex_runtime", "ascent_initial_vectors",
]

CN_ALPHA_AREA_M2 = 60.0      # PLACEHOLDER  C_Nalpha*S_ref  (~2.8 /rad on a 21 m^2 base)
X_CP_FRAC = 0.55             # PLACEHOLDER  x_CP / L from the nozzle; must lie in [1/3, 2/3]
N_ELEMENTS = 60


def build_flex_spec(name: str = "NOVA Flex Max-Q") -> RocketSpec:
    """
    Catalog stack (Payload Fairing / Medium Orbital Tank / Medium Kerolox Lifter): L = 57.5 m,
    25.4 t dry, 360 t propellant, 7.6 MN (launch TWR ~2.0). The beam's wall thickness comes from
    the spec's mass-budget default, so first-bending frequency is a few Hz at lift-off and rises as
    propellant burns (~1/sqrt(m)).
    """
    return RocketSpec.from_parts(
        "Payload Fairing", "Medium Orbital Tank", "Medium Kerolox Lifter", "None", "None",
        name=name, visual_style="spacex")


def _aero_load(spec: RocketSpec, cn_alpha_area_m2: float = CN_ALPHA_AREA_M2,
               x_cp_frac: float = X_CP_FRAC) -> AeroLoadModel:
    return AeroLoadModel.linear_from_totals(spec.length_m, cn_alpha_area_m2,
                                            x_cp_frac * spec.length_m)


def build_flex_config(spec: RocketSpec, *, n_modes: int = 3, n_elements: int = N_ELEMENTS,
                      cn_alpha_area_m2: float = CN_ALPHA_AREA_M2, x_cp_frac: float = X_CP_FRAC,
                      yield_stress_pa: float = DEFAULT_YIELD_STRESS_PA,
                      safety_factor: float = DEFAULT_SAFETY_FACTOR,
                      coupling_enabled: bool = True,
                      include_aero_damping: bool = True) -> AeroelasticConfig:
    beam = FreeFreeBeam.from_spec(spec, n_elements=n_elements)
    table = FlexModeTable(beam, n_modes=n_modes)
    return AeroelasticConfig(
        table=table,
        aero_load=_aero_load(spec, cn_alpha_area_m2, x_cp_frac),
        sections=StructuralSections.from_spec(spec, beam),
        limits=StructuralLimits(yield_stress_pa, safety_factor),
        coupling_enabled=coupling_enabled,
        include_aero_damping=include_aero_damping)


def build_flex_sas(f1_hz: Optional[float], *, notch_enabled: bool = True, gain_scale: float = 1.0,
                   tvc_gain_rad: float = 0.03) -> SASConfig:
    """
    Pitch PI+D rate loop routed to TVC, with a notch parked on f1 (``f1_hz=None`` -> no notch,
    used by the rigid n_modes = 0 vehicle).  HAND-ESTIMATED, UNTUNED.

    Why ki > 0: the aerodynamically unstable airframe (CP ahead of CG) cannot be held by pure
    rate feedback; the integral of the rate error is the attitude error, so ki provides the
    attitude stiffness. Order-of-magnitude check at the scenario start (q ~ 30 kPa, I_yy ~ 4e7,
    thrust arm ~25 m): aero divergence ~0.3 s^-2, TVC authority ~4.7 s^-2 per rad of gimbal, so
    ki*0.03*4.7 = 0.85 s^-2 at ki = 6 clears it, with kp = 4 giving ~0.4 damping ratio.
    """
    g = float(gain_scale)
    pitch = SASAxisConfig(kp=4.0 * g, ki=6.0 * g, kd=0.02 * g, max_authority=0.5, integrator_limit=1.0)
    axis = SASAxisConfig(kp=0.5, ki=0.0, kd=0.0, max_authority=0.3)
    notch = None if f1_hz is None else NotchFilterConfig(freq_hz=float(f1_hz), enabled=bool(notch_enabled))
    return SASConfig(
        roll=axis, pitch=pitch, yaw=axis, enabled=True, notch=notch,
        tvc=SASTVCConfig(pitch_gain_rad=tvc_gain_rad, yaw_gain_rad=tvc_gain_rad,
                         max_gimbal_rad=math.radians(5.0)))


@dataclass(frozen=True)
class FlexScenario:
    key: str
    title: str
    description: str
    spec: RocketSpec
    n_modes: int = 3                        # 0 -> rigid vehicle (no coupler, no notch)
    start_altitude_m: float = 11_000.0
    start_speed_m_s: float = 420.0          # ~ q 32 kPa at 11 km (ISA)
    gust_alpha_deg: float = 2.0
    start_prop_fraction: float = 0.45
    sas_gain_scale: float = 1.0
    notch_enabled: bool = True

    @property
    def initial_propellant_kg(self) -> float:
        return self.start_prop_fraction * self.spec.propellant_mass_kg

    @property
    def initial_mass_kg(self) -> float:
        return self.spec.dry_mass_kg + self.initial_propellant_kg


V3_SCENARIOS: Dict[str, FlexScenario] = {
    "maxq_flex": FlexScenario(
        "maxq_flex", "MAX-Q FLEXIBLE ASCENT",
        "Mid-ascent start near Max-Q with a 2 deg pitch gust: propellant-depletion frequency climb, "
        "aeroelastic bending, notch-filtered SAS. Press N to bypass the notch.",
        build_flex_spec("NOVA Flex Max-Q")),
    "maxq_flex_hot": FlexScenario(
        "maxq_flex_hot", "MAX-Q FLEX  //  HIGH SAS GAIN",
        "Same ascent with 4x pitch-loop gain: bypass the notch (N) to see the body-bending "
        "loop interaction the notch is there to suppress.",
        build_flex_spec("NOVA Flex Max-Q HotGain"), sas_gain_scale=4.0),
}


@dataclass
class FlexRuntime:
    """
    Mutable bundle shared by the flex simulation, HUD and tests.

    ``coupler`` is None for a rigid (n_modes = 0) scenario. ``beam`` and ``aero_load`` are always
    present: the flex simulation takes the rigid mass properties and the rigid strip-theory normal
    force from them, so the rigid and flexible loads come from ONE calibrated model.
    """
    scenario: FlexScenario
    coupler: Optional[FlexCoupler]
    sas: StabilityAugmentationSystem
    beam: FreeFreeBeam
    aero_load: AeroLoadModel

    def with_coupling(self, enabled: bool) -> FlexCoupler:
        """Flip ``coupling_enabled`` (AeroelasticConfig is frozen -> rebuild the coupler)."""
        if self.coupler is None:
            raise ValueError("rigid scenario has no flex coupler")
        self.coupler = FlexCoupler(replace(self.coupler.config, coupling_enabled=bool(enabled)))
        return self.coupler


def build_flex_runtime(scenario: FlexScenario, *, notch_enabled: Optional[bool] = None,
                       coupling_enabled: bool = True) -> FlexRuntime:
    notch_on = scenario.notch_enabled if notch_enabled is None else notch_enabled
    if scenario.n_modes > 0:
        cfg = build_flex_config(scenario.spec, n_modes=scenario.n_modes,
                                coupling_enabled=coupling_enabled)
        coupler: Optional[FlexCoupler] = FlexCoupler(cfg)
        beam, aero = cfg.table.beam, cfg.aero_load
        f1: Optional[float] = float(cfg.table.at(scenario.start_prop_fraction).freq_hz[0])
    else:
        coupler, f1 = None, None
        beam = FreeFreeBeam.from_spec(scenario.spec, n_elements=N_ELEMENTS)
        aero = _aero_load(scenario.spec)
    sas = StabilityAugmentationSystem(
        build_flex_sas(f1, notch_enabled=notch_on, gain_scale=scenario.sas_gain_scale))
    return FlexRuntime(scenario, coupler, sas, beam, aero)


def ascent_initial_vectors(scenario: FlexScenario, earth_position_eci,
                           earth_radius_m: float,
                           earth_velocity_eci=None) -> Tuple[np.ndarray, np.ndarray]:
    """(r_eci, v_eci): local vertical = +x, velocity tilted toward +z by the gust angle."""
    r = np.asarray(earth_position_eci, dtype=np.float64) + np.array(
        [earth_radius_m + scenario.start_altitude_m, 0.0, 0.0])
    a = math.radians(scenario.gust_alpha_deg)
    v = scenario.start_speed_m_s * np.array([math.cos(a), 0.0, math.sin(a)])
    if earth_velocity_eci is not None:
        v = v + np.asarray(earth_velocity_eci, dtype=np.float64)
    return r, v